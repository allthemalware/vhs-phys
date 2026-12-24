#![forbid(unsafe_code)]
//! Device-resident GPU vs single-thread CPU benchmark for all phase-1 kernels.

use std::f64::consts::PI;
use std::hint::black_box;
use std::sync::mpsc;
use std::time::Instant;

use vhsphys_core::dsp::{self, fir_centred, kaiser_lowpass, Biquad, Cascade};
use vhsphys_core::ntsc::consts::UM_PER_SAMPLE as NTSC_UM_PER_SAMPLE;
use vhsphys_core::ntsc::electronics::discriminate;
use vhsphys_core::ntsc::head::{render_pulses, Controls, HeadParams, STRIDE};
use vhsphys_core::ntsc::record::Transition;
use vhsphys_gpu::iir::{butter_lp, BiquadCoeffs, IirCascade, Initial};
use vhsphys_gpu::pulse::{PulseControls, PulseParams, PulseRenderer};
use vhsphys_gpu::{Discriminator, Fir, Gpu, GpuError};

/// Number of RF samples in one NTSC VHS field.
const FIELD_LEN: usize = 716_625;

/// Number of tape magnetisation transitions in the pulse benchmark.
const NUM_TRANSITIONS: usize = 131_000;

/// RF sample rate in Hz (12 * f_sc).
const FS_RF: f64 = 42.95e6;

/// Luma FIR low-pass cutoff frequency in Hz.
const LUMA_FC_HZ: f64 = 3.0e6;

/// Luma FIR transition width in Hz.
const LUMA_TRANS_HZ: f64 = 2.0e6;

/// Luma FIR stopband attenuation in dB.
const LUMA_ATTEN_DB: f64 = 55.0;

/// Butterworth low-pass order for IIR benchmark.
const BUTTER_ORDER: usize = 4;

/// Main de-emphasis time constant in seconds.
const DEEMPH_TAU_S: f64 = 1.3e-6;

/// Main de-emphasis pole-to-zero ratio.
const DEEMPH_RATIO: f64 = 5.0;

/// Swept FM carrier start frequency in Hz.
const FM_START_HZ: f64 = 3.4e6;

/// Swept FM carrier end frequency in Hz.
const FM_END_HZ: f64 = 4.4e6;

/// Schmitt comparator hysteresis threshold for discriminator benchmark.
const DISCRIM_TH: f32 = 0.03;

/// Delay-line duration in samples for discriminator benchmark.
const DISCRIM_DELAY: f64 = 3.0;

/// Warm-up iterations discarded before timing.
const WARMUP_RUNS: usize = 5;

/// Measured iterations used to compute the median runtime.
const BENCH_RUNS: usize = 50;

/// Number of timestamp slots (start and end) per GPU run.
const TIMESTAMP_COUNT: u32 = 2;

/// Size in bytes of the two resolved u64 timestamp values.
const TIMESTAMP_BYTES: u64 = (TIMESTAMP_COUNT as u64) * std::mem::size_of::<u64>() as u64;

/// Nanoseconds to milliseconds conversion factor.
const NS_TO_MS: f64 = 1.0e-6;

/// Seconds to milliseconds conversion factor.
const SEC_TO_MS: f64 = 1.0e3;

/// Maximum timebase warp amplitude in RF samples for the pulse benchmark.
const PULSE_WARP_AMP: f64 = 12.0;

/// Base extra spacing variation in micrometres for the pulse benchmark.
const PULSE_DD_BASE_UM: f64 = 0.02;

/// Minimum lateral track weight across the head scan.
const PULSE_LAT_BASE: f32 = 0.9;

/// Lateral track weight modulation amplitude.
const PULSE_LAT_AMP: f32 = 0.1;

/// Benchmark timing mechanism active on the selected GPU device.
enum TimerMode {
    GpuTimestamps {
        query_set: wgpu::QuerySet,
        resolve_buf: wgpu::Buffer,
        readback_buf: wgpu::Buffer,
        period_ns: f64,
    },
    HostWallTime,
}

impl TimerMode {
    fn new(gpu: &Gpu) -> Self {
        let needed = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        if gpu.device().features().contains(needed) {
            let query_set = gpu.device().create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("bench_timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count: TIMESTAMP_COUNT,
            });
            let resolve_buf = gpu.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("bench_ts_resolve"),
                size: TIMESTAMP_BYTES,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback_buf = gpu.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("bench_ts_readback"),
                size: TIMESTAMP_BYTES,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let period_ns = f64::from(gpu.queue().get_timestamp_period());
            Self::GpuTimestamps {
                query_set,
                resolve_buf,
                readback_buf,
                period_ns,
            }
        } else {
            Self::HostWallTime
        }
    }

    fn label(&self) -> &'static str {
        match self {
            Self::GpuTimestamps { .. } => {
                "GPU timestamp queries (TIMESTAMP_QUERY + TIMESTAMP_QUERY_INSIDE_ENCODERS)"
            }
            Self::HostWallTime => "Host wall time around submit + device.poll (timestamps unsupported)",
        }
    }
}

struct BenchResult {
    name: String,
    gpu_ms: f64,
    cpu_ms: f64,
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(f64::total_cmp);
    let mid = samples.len() / 2;
    if samples.len().is_multiple_of(2) {
        0.5 * (samples[mid - 1] + samples[mid])
    } else {
        samples[mid]
    }
}

fn read_timestamps_ms(
    gpu: &Gpu,
    readback_buf: &wgpu::Buffer,
    period_ns: f64,
) -> f64 {
    let (tx, rx) = mpsc::channel();
    readback_buf
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
    gpu.device()
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll failed during timestamp readback");
    rx.recv()
        .expect("timestamp map callback dropped")
        .expect("failed to map timestamp readback buffer");

    let ticks = {
        let view = readback_buf
            .slice(..)
            .get_mapped_range()
            .expect("failed to map timestamp readback range");
        let words: &[u64] = bytemuck::cast_slice(&view);
        words[1].wrapping_sub(words[0])
    };
    readback_buf.unmap();
    (ticks as f64) * period_ns * NS_TO_MS
}

fn bench_gpu<F, P>(
    gpu: &Gpu,
    timer: &TimerMode,
    mut pre_run: P,
    mut encode_kernel: F,
) -> Result<f64, GpuError>
where
    P: FnMut(&Gpu, Option<&mut wgpu::CommandEncoder>),
    F: FnMut(&mut wgpu::CommandEncoder) -> Result<(), GpuError>,
{
    let mut times_ms = Vec::with_capacity(BENCH_RUNS);
    let total = WARMUP_RUNS + BENCH_RUNS;

    for iter in 0..total {
        let ms = match timer {
            TimerMode::GpuTimestamps {
                query_set,
                resolve_buf,
                readback_buf,
                period_ns,
            } => {
                let mut encoder =
                    gpu.device()
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("bench_gpu_ts"),
                        });
                pre_run(gpu, Some(&mut encoder));
                encoder.write_timestamp(query_set, 0);
                encode_kernel(&mut encoder)?;
                encoder.write_timestamp(query_set, 1);
                encoder.resolve_query_set(query_set, 0..TIMESTAMP_COUNT, resolve_buf, 0);
                encoder.copy_buffer_to_buffer(resolve_buf, 0, readback_buf, 0, TIMESTAMP_BYTES);
                gpu.queue().submit(Some(encoder.finish()));
                read_timestamps_ms(gpu, readback_buf, *period_ns)
            }
            TimerMode::HostWallTime => {
                pre_run(gpu, None);
                let mut encoder =
                    gpu.device()
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("bench_gpu_wall"),
                        });
                encode_kernel(&mut encoder)?;
                let cmd = encoder.finish();
                let t0 = Instant::now();
                gpu.queue().submit(Some(cmd));
                gpu.device()
                    .poll(wgpu::PollType::wait_indefinitely())
                    .expect("device poll failed during wall benchmark");
                t0.elapsed().as_secs_f64() * SEC_TO_MS
            }
        };
        if iter >= WARMUP_RUNS {
            times_ms.push(ms);
        }
    }

    Ok(median_ms(&mut times_ms))
}

fn bench_cpu<F>(mut run: F) -> f64
where
    F: FnMut() -> f64,
{
    let mut times_ms = Vec::with_capacity(BENCH_RUNS);
    let total = WARMUP_RUNS + BENCH_RUNS;
    for iter in 0..total {
        let ms = run();
        if iter >= WARMUP_RUNS {
            times_ms.push(ms);
        }
    }
    median_ms(&mut times_ms)
}

fn swept_fm_signal(len: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    let mut phase = 0.0_f64;
    let denom = (len.saturating_sub(1)).max(1) as f64;
    for i in 0..len {
        let frac = (i as f64) / denom;
        let freq = FM_START_HZ + (FM_END_HZ - FM_START_HZ) * frac;
        phase += 2.0 * PI * freq / FS_RF;
        out.push(phase.sin() as f32);
    }
    out
}

fn synthetic_transitions(len: usize, count: usize) -> Vec<Transition> {
    let spacing = (len as f64) / (count as f64);
    let mut tr = Vec::with_capacity(count);
    for k in 0..count {
        let jitter = 0.25 * ((k as f64) * 0.37).sin();
        let t = (k as f64) * spacing + jitter;
        let sign = if k % 2 == 0 { 1i8 } else { -1i8 };
        tr.push(Transition { t, s: sign });
    }
    tr
}

fn synthetic_controls(len: usize) -> (Controls, Vec<f32>) {
    let mut ctl = Controls::new(len);
    let ctl_len = ctl.warp.len();
    let mut lateral = vec![1.0_f32; ctl_len];
    for idx in 0..ctl_len {
        let phase = 2.0 * PI * ((idx * STRIDE) as f64) / (len as f64);
        ctl.warp[idx] = (PULSE_WARP_AMP * (phase * 3.0).sin()) as f32;
        ctl.dd[idx] = (PULSE_DD_BASE_UM * (1.0 + 0.5 * (phase * 2.0).cos())) as f32;
        ctl.mag[idx] = if (idx > ctl_len / 2) && (idx < ctl_len / 2 + 20) {
            0.0
        } else {
            1.0
        };
        lateral[idx] = PULSE_LAT_BASE + PULSE_LAT_AMP * (phase.sin() as f32);
    }
    (ctl, lateral)
}

fn run_benchmarks() -> Result<(), GpuError> {
    let requested = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    let gpu = Gpu::new_with_optional_features(requested)?;
    let info = gpu.adapter_info();
    let timer = TimerMode::new(&gpu);

    println!("Adapter: {} ({:?})", info.name, info.device_type);
    println!("Backend: {:?}", info.backend);
    println!("Timing: {}", timer.label());
    println!(
        "Workload: n = {FIELD_LEN} samples, pulses = {NUM_TRANSITIONS} transitions, warmup = {WARMUP_RUNS}, runs = {BENCH_RUNS} (median)"
    );
    println!();

    let signal = swept_fm_signal(FIELD_LEN);
    let in_buf = gpu.upload_f32(&signal, "bench_input");
    let out_buf = gpu.storage_f32(FIELD_LEN, "bench_output");

    let mut results = Vec::new();

    // 1. FIR low-pass (71 taps at 42.95 MS/s).
    let taps = kaiser_lowpass(LUMA_FC_HZ, LUMA_TRANS_HZ, LUMA_ATTEN_DB, FS_RF);
    let fir = Fir::new(&gpu, &taps)?;
    let fir_gpu_ms = bench_gpu(
        &gpu,
        &timer,
        |_, _| {},
        |enc| fir.encode(&gpu, enc, &in_buf, &out_buf, FIELD_LEN),
    )?;
    let fir_cpu_ms = bench_cpu(|| {
        let t0 = Instant::now();
        let y = fir_centred(black_box(&signal), black_box(&taps));
        let dt = t0.elapsed().as_secs_f64() * SEC_TO_MS;
        black_box(y);
        dt
    });
    results.push(BenchResult {
        name: format!("Fir (luma LP, {} taps)", taps.len()),
        gpu_ms: fir_gpu_ms,
        cpu_ms: fir_cpu_ms,
    });

    // 2. IIR Butterworth 4th-order LP (2 sections).
    let gpu_lp = butter_lp(BUTTER_ORDER, LUMA_FC_HZ, FS_RF);
    let iir_lp = IirCascade::new(&gpu, &gpu_lp)?;
    let cpu_lp_base = dsp::butter_lp(BUTTER_ORDER, LUMA_FC_HZ, FS_RF);
    let mut cpu_work = vec![0.0_f32; FIELD_LEN];
    let iir_lp_gpu_ms = bench_gpu(
        &gpu,
        &timer,
        |_, _| {},
        |enc| iir_lp.encode(&gpu, enc, &in_buf, &out_buf, FIELD_LEN, Initial::Zero),
    )?;
    let iir_lp_cpu_ms = bench_cpu(|| {
        cpu_work.copy_from_slice(&signal);
        let mut cascade = cpu_lp_base.clone();
        let t0 = Instant::now();
        cascade.process(black_box(&mut cpu_work));
        let dt = t0.elapsed().as_secs_f64() * SEC_TO_MS;
        black_box(&cpu_work);
        dt
    });
    results.push(BenchResult {
        name: "IirCascade (butter_lp 4th, 2 sec)".to_string(),
        gpu_ms: iir_lp_gpu_ms,
        cpu_ms: iir_lp_cpu_ms,
    });

    // 3. IIR first-order de-emphasis (1 section).
    let wz = 1.0 / DEEMPH_TAU_S;
    let wp = DEEMPH_RATIO / DEEMPH_TAU_S;
    let gpu_de = [BiquadCoeffs::first_order_pz(wz, wp, FS_RF)];
    let iir_de = IirCascade::new(&gpu, &gpu_de)?;
    let cpu_de_base = Cascade::new(vec![Biquad::first_order_pz(wz, wp, FS_RF)]);
    let iir_de_gpu_ms = bench_gpu(
        &gpu,
        &timer,
        |_, _| {},
        |enc| iir_de.encode(&gpu, enc, &in_buf, &out_buf, FIELD_LEN, Initial::Zero),
    )?;
    let iir_de_cpu_ms = bench_cpu(|| {
        cpu_work.copy_from_slice(&signal);
        let mut cascade = cpu_de_base.clone();
        let t0 = Instant::now();
        cascade.process(black_box(&mut cpu_work));
        let dt = t0.elapsed().as_secs_f64() * SEC_TO_MS;
        black_box(&cpu_work);
        dt
    });
    results.push(BenchResult {
        name: "IirCascade (de-emph 1st, 1 sec)".to_string(),
        gpu_ms: iir_de_gpu_ms,
        cpu_ms: iir_de_cpu_ms,
    });

    // 4. PulseRenderer (131,000 transitions, Controls + lateral, clearing out outside timing).
    let tr = synthetic_transitions(FIELD_LEN, NUM_TRANSITIONS);
    let (ctl, lateral) = synthetic_controls(FIELD_LEN);
    let h0 = HeadParams::default().h0_samples();
    let pulse = PulseRenderer::new(&gpu);
    let tr_buf = PulseRenderer::upload_transitions(&gpu, &tr)?;
    let ctl_gpu = PulseControls::upload(&gpu, &ctl)?;
    let lat_buf = gpu.upload_f32(&lateral, "bench_lateral");
    let pulse_params = PulseParams {
        shift: 0.0,
        h0,
        um_per_sample: NTSC_UM_PER_SAMPLE,
    };
    let pulse_gpu_ms = bench_gpu(
        &gpu,
        &timer,
        |g, enc_opt| {
            if let Some(enc) = enc_opt {
                enc.clear_buffer(&out_buf, 0, None);
            } else {
                let mut clear_enc =
                    g.device()
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("bench_pulse_clear"),
                        });
                clear_enc.clear_buffer(&out_buf, 0, None);
                g.queue().submit(Some(clear_enc.finish()));
            }
        },
        |enc| {
            pulse.encode(
                &gpu,
                enc,
                &tr_buf,
                tr.len(),
                &ctl_gpu,
                Some((&lat_buf, lateral.len())),
                &out_buf,
                FIELD_LEN,
                pulse_params,
            )
        },
    )?;
    let pulse_cpu_ms = bench_cpu(|| {
        cpu_work.fill(0.0);
        let t0 = Instant::now();
        render_pulses(
            black_box(&tr),
            0.0,
            black_box(&ctl),
            Some(black_box(&lateral)),
            h0,
            black_box(&mut cpu_work),
        );
        let dt = t0.elapsed().as_secs_f64() * SEC_TO_MS;
        black_box(&cpu_work);
        dt
    });
    results.push(BenchResult {
        name: "PulseRenderer (131k tr, lat)".to_string(),
        gpu_ms: pulse_gpu_ms,
        cpu_ms: pulse_cpu_ms,
    });

    // 5. Discriminator (swept FM carrier, th = 0.03, delay = 3.0).
    let discrim = Discriminator::new(&gpu)?;
    let discrim_gpu_ms = bench_gpu(
        &gpu,
        &timer,
        |_, _| {},
        |enc| discrim.encode(&gpu, enc, &in_buf, &out_buf, FIELD_LEN, DISCRIM_TH, DISCRIM_DELAY),
    )?;
    let discrim_cpu_ms = bench_cpu(|| {
        let t0 = Instant::now();
        let y = discriminate(black_box(&signal), DISCRIM_TH, DISCRIM_DELAY);
        let dt = t0.elapsed().as_secs_f64() * SEC_TO_MS;
        black_box(y);
        dt
    });
    results.push(BenchResult {
        name: "Discriminator (th=0.03, d=3.0)".to_string(),
        gpu_ms: discrim_gpu_ms,
        cpu_ms: discrim_cpu_ms,
    });

    println!(
        "{:<34} | {:>11} | {:>11} | {:>8}",
        "Kernel", "GPU (ms)", "CPU (ms)", "Speedup"
    );
    println!("{:-<34}-+-{:-<11}-+-{:-<11}-+-{:-<8}", "", "", "", "");
    for row in results {
        let speedup = row.cpu_ms / row.gpu_ms;
        println!(
            "{:<34} | {:>11.3} | {:>11.3} | {:>7.2}x",
            row.name, row.gpu_ms, row.cpu_ms, speedup
        );
    }

    Ok(())
}

fn main() {
    if let Err(err) = run_benchmarks() {
        eprintln!("benchmark failed: {err}");
        std::process::exit(1);
    }
}
