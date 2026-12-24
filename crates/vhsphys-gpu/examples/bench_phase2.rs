//! Benchmarks for Phase 2 VHS RF and deck-electronics GPU kernels vs `vhsphys-core` CPU.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::f64::consts::PI;
use std::hint::black_box;
use std::sync::mpsc;
use std::time::Instant;

use vhsphys_core::dsp::{boxcar as cpu_boxcar, kaiser_lowpass};
use vhsphys_core::interference_params::{InterferenceParams, RadioMod};
use vhsphys_core::ntsc::consts::{
    self as ntsc_consts, AZIMUTH_DEG, FIELD_BB, FIELD_RF, FS_BB, FS_RF, F_SYNC_TIP, HZ_PER_IRE,
    OS, PRE_EMPH_RATIO, PRE_EMPH_TAU, RF_PER_LINE, SEGMENT_WARM_RF, SYNC_IRE, TRACK_MARGIN_RF,
    UM_PER_SAMPLE,
};
use vhsphys_core::ntsc::electronics::{
    process_segment as cpu_process_segment, supply_disturbance as cpu_supply_disturbance,
    DeckParams, SupplyParams, DEMOD_DELAY_NOMINAL,
};
use vhsphys_core::ntsc::emphasis::{
    HQ_FIGURES, SubDeemphasis as CpuSubDeemphasis, SubEmphasisParams,
};
use vhsphys_core::ntsc::format::TapeSpeed;
use vhsphys_core::ntsc::head::{
    azimuth_smooth, head_front_end, nominal_fm_amplitude, render_pulses, Controls, HeadParams,
    NOMINAL_CARRIER_HZ, STRIDE,
};
use vhsphys_core::ntsc::interference::rf_pickup_add as cpu_rf_pickup_add;
use vhsphys_core::ntsc::mech::{Mech, MechParams};
use vhsphys_core::ntsc::record::{record_track, RecordParams, Transition, VideoSource};
use vhsphys_core::ntsc::tape::{Tape, TapeParams};
use vhsphys_core::ntsc::tracking::{lateral_weights, TrackingParams};
use vhsphys_core::pal;
use vhsphys_core::rng::Rng;
use vhsphys_gpu::{
    agc_doc::{AgcKernel, AgcParams, AgcWorkspace, DocKernel, DocParams, DocWorkspace},
    azimuth_window,
    boxcar::{Boxcar, BoxcarWorkspace},
    context::{Gpu, GpuError},
    deck_ops::{
        contour_delay_samples, contour_fade_len, contour_is_active, storage_u32 as deck_storage_u32,
        DeckOps, HeadNoiseParams, NoiseKey, ProdToIreParams, ReduceOp, SupplyDisturbanceParams,
    },
    discriminator::Discriminator,
    fir::Fir,
    iir::{butter_hp, butter_lp, BiquadCoeffs, IirCascade, IirWorkspace, Initial},
    interference::RfPickupKernel,
    playback::{
        convert_ntsc_transitions, PlaybackConfig, TrackData, TrackSource, VramPlaybackEngine,
    },
    pulse::{GpuTransition, PulseControls, PulseParams, PulseRenderer},
    sub_deemphasis::{SubDeemphasisGpu, SubDeemphasisParams},
};

const WARMUP_RUNS: usize = 5;
const BENCH_RUNS: usize = 50;

const N_SEG: usize = FIELD_RF + 2 * SEGMENT_WARM_RF;
const N_TRK: usize = FIELD_RF + 2 * TRACK_MARGIN_RF;
const N_BB: usize = N_SEG / OS;
const ACTIVE_BB_START: usize = SEGMENT_WARM_RF / OS;

const BOXCAR_W: usize = 91;
const AZIMUTH_WIDTH_UM: f64 = 58.0;
const AZIMUTH_THETA_DEG: f64 = 2.0 * AZIMUTH_DEG;

const CONTOUR_ORDER: usize = 2;
const CONTOUR_CORNER_HZ: f64 = 1.2e6;
const AM_LPF_HZ: f64 = 0.5e6;
const KAISER_ATTEN_DB: f64 = 55.0;
const LATERAL_ACTIVE_THRESHOLD: f32 = 0.003;
const STREAM_HEAD: u64 = 1;

const STAT_BUF_LEN: usize = 16;
const STAT_RMS_RF: usize = 0;
const STAT_Y0: usize = 1;
const STAT_MID: usize = 2;
const STAT_DOC_FRAC: usize = 3;

const BENCH_SEED: u64 = 0x4245_4E43_485F_5032;
const BENCH_TRACK_N: i64 = 1;
const QUERY_PAIR_BYTES: u64 = 2 * std::mem::size_of::<u64>() as u64;

const EQ_PEAKS: &[(f64, f64, f64)] = &[(2.5e6, 1.4, 2.5), (4.2e6, 2.0, -1.5)];
const CUNDER_CYCLES_PER_LINE: f64 = 40.0;
const SYNTH_FM_AMP: f32 = 0.85;
const SYNTH_CU_AMP: f32 = 0.14;

const LINE_SYNC_END_BB: usize = 67;
const LINE_BURST_START_BB: usize = 76;
const LINE_BURST_END_BB: usize = 115;
const LINE_BLACK_START_BB: usize = 155;
const LINE_CHROMA_START_BB: usize = 330;
const LINE_WHITE_START_BB: usize = 580;
const LINE_WHITE_END_BB: usize = 870;

enum TimerMode {
    TimestampQuery {
        query_set: wgpu::QuerySet,
        resolve_buf: wgpu::Buffer,
        readback_buf: wgpu::Buffer,
        period_ns: f64,
    },
    WallClock,
}

impl TimerMode {
    fn new(gpu: &Gpu) -> Self {
        let required =
            wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
        if gpu.device().features().contains(required) {
            let query_set = gpu.device().create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("bench_phase2_ts"),
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            });
            let resolve_buf = gpu.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("bench_phase2_ts_resolve"),
                size: QUERY_PAIR_BYTES,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback_buf = gpu.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("bench_phase2_ts_readback"),
                size: QUERY_PAIR_BYTES,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let period_ns = f64::from(gpu.queue().get_timestamp_period());
            Self::TimestampQuery {
                query_set,
                resolve_buf,
                readback_buf,
                period_ns,
            }
        } else {
            Self::WallClock
        }
    }

    fn label(&self) -> &'static str {
        match self {
            Self::TimestampQuery { .. } => "GPU timestamp queries (inside encoders)",
            Self::WallClock => "Wall-clock fallback (timestamp queries unsupported)",
        }
    }
}

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    let mid = samples.len() / 2;
    if samples.len() % 2 == 1 {
        samples[mid]
    } else {
        0.5 * (samples[mid - 1] + samples[mid])
    }
}

fn read_timestamps_ms(gpu: &Gpu, readback_buf: &wgpu::Buffer, period_ns: f64) -> f64 {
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
        .expect("timestamp callback dropped")
        .expect("failed to map timestamp buffer");

    let ms = {
        let view = readback_buf
            .slice(..)
            .get_mapped_range()
            .expect("map timestamp range");
        let ts: &[u64] = bytemuck::cast_slice(&view);
        (ts[1].wrapping_sub(ts[0]) as f64) * period_ns / 1.0e6
    };
    readback_buf.unmap();
    ms
}

fn bench_gpu<P, F>(gpu: &Gpu, timer: &TimerMode, mut pre_run: P, mut encode: F) -> f64
where
    P: FnMut(&mut wgpu::CommandEncoder),
    F: FnMut(&mut wgpu::CommandEncoder),
{
    let mut times_ms = Vec::with_capacity(BENCH_RUNS);
    for iter in 0..(WARMUP_RUNS + BENCH_RUNS) {
        let mut enc = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench_phase2_gpu"),
            });
        pre_run(&mut enc);
        let elapsed_ms = match timer {
            TimerMode::TimestampQuery {
                query_set,
                resolve_buf,
                readback_buf,
                period_ns,
            } => {
                enc.write_timestamp(query_set, 0);
                encode(&mut enc);
                enc.write_timestamp(query_set, 1);
                enc.resolve_query_set(query_set, 0..2, resolve_buf, 0);
                enc.copy_buffer_to_buffer(resolve_buf, 0, readback_buf, 0, QUERY_PAIR_BYTES);
                gpu.queue().submit(Some(enc.finish()));
                read_timestamps_ms(gpu, readback_buf, *period_ns)
            }
            TimerMode::WallClock => {
                encode(&mut enc);
                let t0 = Instant::now();
                gpu.queue().submit(Some(enc.finish()));
                gpu.device()
                    .poll(wgpu::PollType::wait_indefinitely())
                    .expect("device poll failed during wall-clock benchmark");
                t0.elapsed().as_secs_f64() * 1.0e3
            }
        };
        if iter >= WARMUP_RUNS {
            times_ms.push(elapsed_ms);
        }
    }
    median_ms(times_ms)
}

fn bench_cpu_state<S, P, F>(state: &mut S, mut pre_run: P, mut work: F) -> f64
where
    P: FnMut(&mut S),
    F: FnMut(&mut S),
{
    let mut times_ms = Vec::with_capacity(BENCH_RUNS);
    for iter in 0..(WARMUP_RUNS + BENCH_RUNS) {
        pre_run(state);
        let t0 = Instant::now();
        work(state);
        let ms = t0.elapsed().as_secs_f64() * 1.0e3;
        if iter >= WARMUP_RUNS {
            times_ms.push(ms);
        }
    }
    median_ms(times_ms)
}

fn bench_cpu<F>(mut work: F) -> f64
where
    F: FnMut(),
{
    let mut unit = ();
    bench_cpu_state(&mut unit, |_| {}, |_| work())
}

fn build_rf_signal(len: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; len];
    let mut phi = 0.0f64;
    for (i, dst) in out.iter_mut().enumerate() {
        let in_line = i % RF_PER_LINE;
        let ire = if in_line < 200 {
            f64::from(SYNC_IRE)
        } else if in_line < 450 {
            0.0
        } else {
            let u = (in_line - 450) as f64 / (RF_PER_LINE - 450) as f64;
            10.0 + 80.0 * (0.5 + 0.5 * (2.0 * PI * 3.0 * u).sin())
        };
        let hz = F_SYNC_TIP + (ire - f64::from(SYNC_IRE)) * HZ_PER_IRE;
        phi += 2.0 * PI * hz / FS_RF;
        let phi_cu = 2.0 * PI * CUNDER_CYCLES_PER_LINE * (i as f64 / RF_PER_LINE as f64);
        *dst = SYNTH_FM_AMP * phi.sin() as f32 + SYNTH_CU_AMP * phi_cu.cos() as f32;
    }
    out
}

struct BenchBarsSource;

impl VideoSource for BenchBarsSource {
    fn fill(&self, s: i64, y: &mut [f32], cu: &mut [f32], cv: &mut [f32]) {
        let bb_per_line = (RF_PER_LINE / OS) as i64;
        for k in 0..y.len() {
            let col = (s + k as i64).rem_euclid(bb_per_line) as usize;
            if col < LINE_SYNC_END_BB {
                y[k] = SYNC_IRE;
                cu[k] = 0.0;
                cv[k] = 0.0;
            } else if col < LINE_BURST_START_BB {
                y[k] = 0.0;
                cu[k] = 0.0;
                cv[k] = 0.0;
            } else if col < LINE_BURST_END_BB {
                y[k] = 0.0;
                cu[k] = -20.0;
                cv[k] = 0.0;
            } else if col < LINE_BLACK_START_BB {
                y[k] = 0.0;
                cu[k] = 0.0;
                cv[k] = 0.0;
            } else if col < LINE_CHROMA_START_BB {
                y[k] = 7.5;
                cu[k] = 0.0;
                cv[k] = 0.0;
            } else if col < LINE_WHITE_START_BB {
                y[k] = 60.0;
                cu[k] = 24.0;
                cv[k] = -14.0;
            } else if col < LINE_WHITE_END_BB {
                y[k] = 95.0;
                cu[k] = 0.0;
                cv[k] = 0.0;
            } else {
                y[k] = 0.0;
                cu[k] = 0.0;
                cv[k] = 0.0;
            }
        }
    }
}

struct TrackAssets {
    tr_cpu: Vec<Transition>,
    ctl_cpu: Controls,
    lat_cpu: [Vec<f32>; 5],
    lat_max: [f32; 5],
    lat_mean_main: f64,
    tr_gpu: wgpu::Buffer,
    ctl_gpu: PulseControls,
    lat_gpu: Vec<Option<wgpu::Buffer>>,
}

struct FullFieldGpuChain {
    pulse: PulseRenderer,
    boxcar: Boxcar,
    boxcar_ws_trk: BoxcarWorkspace,
    contour_lp: IirCascade,
    am_lpf: IirCascade,
    res_iir: IirCascade,
    iir_ws_trk: IirWorkspace,
    eq: IirCascade,
    agc: AgcKernel,
    doc: DocKernel,
    chroma_lpf: IirCascade,
    fm_hpf: IirCascade,
    discrim: Discriminator,
    demod_lpf: IirCascade,
    deemph: IirCascade,
    coupling_hpf: IirCascade,
    luma_fir: Fir,
    sharp: IirCascade,
    ops: DeckOps,
    iir_ws_seg: IirWorkspace,
    iir_ws_bb: IirWorkspace,
    agc_ws: AgcWorkspace,
    doc_ws: DocWorkspace,
    rf_ring: [wgpu::Buffer; 3],
    rf_tmp: wgpu::Buffer,
    rf_tmp2: wgpu::Buffer,
    const_one_mag: wgpu::Buffer,
    seg_a: wgpu::Buffer,
    seg_b: wgpu::Buffer,
    doc_mask_rf: wgpu::Buffer,
    bb_cunder_tmp: wgpu::Buffer,
    bb_cunder: wgpu::Buffer,
    bb_dropout: wgpu::Buffer,
    bb_a: wgpu::Buffer,
    bb_b: wgpu::Buffer,
    stats_buf: wgpu::Buffer,
    staging: wgpu::Buffer,
    hp: HeadParams,
    head_noise: HeadNoiseParams,
    deck: DeckParams,
    r_sync0: f64,
    prod_to_ire: ProdToIreParams,
    supply: SupplyDisturbanceParams,
}

impl FullFieldGpuChain {
    fn new(
        gpu: &Gpu,
        hp: &HeadParams,
        deck: &DeckParams,
        g0_seg: i64,
        mag_ctl_len: usize,
    ) -> Self {
        let eq_secs: Vec<BiquadCoeffs> = deck
            .eq_peaks
            .iter()
            .map(|&(f, q, g)| BiquadCoeffs::peaking(f, q, g, FS_RF))
            .collect();
        let f_blank = F_SYNC_TIP - f64::from(SYNC_IRE) * HZ_PER_IRE;
        let r_sync0 = ((1.0 - 4.0 * f_blank * DEMOD_DELAY_NOMINAL / FS_RF) as f32) as f64;
        let de_tau = PRE_EMPH_TAU * deck.deemph_tau_scale;
        let de_ratio = PRE_EMPH_RATIO * deck.deemph_ratio_scale;
        let luma_taps = kaiser_lowpass(
            deck.luma_lpf_hz,
            deck.luma_lpf_transition_hz,
            KAISER_ATTEN_DB,
            FS_BB,
        );
        let sharp_secs = if deck.sharp_db != 0.0 {
            vec![BiquadCoeffs::peaking(
                deck.sharp_freq,
                deck.sharp_q,
                deck.sharp_db,
                FS_BB,
            )]
        } else {
            Vec::new()
        };

        let staging_bytes = ((3 * FIELD_BB + STAT_BUF_LEN) * std::mem::size_of::<f32>()) as u64;

        Self {
            pulse: PulseRenderer::new(gpu),
            boxcar: Boxcar::new(gpu).expect("Boxcar"),
            boxcar_ws_trk: BoxcarWorkspace::new(gpu, N_TRK).expect("BoxcarWorkspace"),
            contour_lp: IirCascade::new(gpu, &butter_lp(CONTOUR_ORDER, CONTOUR_CORNER_HZ, FS_RF))
                .expect("contour LP"),
            am_lpf: IirCascade::new(gpu, &[BiquadCoeffs::one_pole_lp(AM_LPF_HZ, FS_RF)])
                .expect("AM LPF"),
            res_iir: IirCascade::new(
                gpu,
                &[BiquadCoeffs::peaking(
                    hp.q_freq_hz,
                    hp.q_q,
                    hp.q_gain_db,
                    FS_RF,
                )],
            )
            .expect("head resonance"),
            iir_ws_trk: IirWorkspace::new(gpu, N_TRK, false).expect("IIR ws trk"),
            eq: IirCascade::new(gpu, &eq_secs).expect("EQ IIR"),
            agc: AgcKernel::new(gpu, AgcParams::from_deck(deck, FS_RF)).expect("AGC kernel"),
            doc: DocKernel::new(gpu, DocParams::from_deck(deck, FS_RF, RF_PER_LINE))
                .expect("DOC kernel"),
            chroma_lpf: IirCascade::new(gpu, &butter_lp(4, deck.chroma_lpf_hz, FS_BB))
                .expect("chroma LPF"),
            fm_hpf: IirCascade::new(gpu, &butter_hp(4, deck.fm_hpf_hz, FS_RF)).expect("FM HPF"),
            discrim: Discriminator::new(gpu).expect("Discriminator"),
            demod_lpf: IirCascade::new(
                gpu,
                &butter_lp(deck.demod_lpf_order, deck.demod_lpf_hz, FS_RF),
            )
            .expect("demod LPF"),
            deemph: IirCascade::new(
                gpu,
                &[BiquadCoeffs::first_order_pz(
                    de_ratio / de_tau,
                    1.0 / de_tau,
                    FS_RF,
                )],
            )
            .expect("deemph"),
            coupling_hpf: IirCascade::new(
                gpu,
                &[BiquadCoeffs::one_pole_hp(deck.coupling_hpf_hz, FS_RF)],
            )
            .expect("coupling HPF"),
            luma_fir: Fir::new(gpu, &luma_taps).expect("luma FIR"),
            sharp: IirCascade::new(gpu, &sharp_secs).expect("sharp IIR"),
            ops: DeckOps::new(gpu).expect("DeckOps"),
            iir_ws_seg: IirWorkspace::new(gpu, N_SEG, true).expect("IIR ws seg"),
            iir_ws_bb: IirWorkspace::new(gpu, N_BB, false).expect("IIR ws bb"),
            agc_ws: AgcWorkspace::new(gpu, N_SEG).expect("AGC ws"),
            doc_ws: DocWorkspace::new(gpu, N_SEG).expect("DOC ws"),
            rf_ring: [
                gpu.storage_f32(N_TRK, "bench_rf_0"),
                gpu.storage_f32(N_TRK, "bench_rf_1"),
                gpu.storage_f32(N_TRK, "bench_rf_2"),
            ],
            rf_tmp: gpu.storage_f32(N_TRK, "bench_rf_tmp"),
            rf_tmp2: gpu.storage_f32(N_TRK, "bench_rf_tmp2"),
            const_one_mag: gpu.upload_f32(&vec![1.0f32; mag_ctl_len], "bench_const_one_mag"),
            seg_a: gpu.storage_f32(N_SEG, "bench_seg_a"),
            seg_b: gpu.storage_f32(N_SEG, "bench_seg_b"),
            doc_mask_rf: deck_storage_u32(gpu, N_SEG),
            bb_cunder_tmp: gpu.storage_f32(N_BB, "bench_bb_cu_tmp"),
            bb_cunder: gpu.storage_f32(N_BB, "bench_bb_cu"),
            bb_dropout: deck_storage_u32(gpu, N_BB),
            bb_a: gpu.storage_f32(N_BB, "bench_bb_a"),
            bb_b: gpu.storage_f32(N_BB, "bench_bb_b"),
            stats_buf: gpu.storage_f32(STAT_BUF_LEN, "bench_stats"),
            staging: gpu.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("bench_field_staging"),
                size: staging_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            hp: hp.clone(),
            head_noise: HeadNoiseParams::from_ntsc_head(hp).expect("head noise params"),
            deck: deck.clone(),
            r_sync0,
            prod_to_ire: ProdToIreParams::ntsc(),
            supply: SupplyDisturbanceParams::from_ntsc_supply(
                &deck.supply,
                deck.dc_error_ire,
                g0_seg,
            )
            .expect("supply params"),
        }
    }

    fn encode_render_rf(
        &self,
        gpu: &Gpu,
        enc: &mut wgpu::CommandEncoder,
        track_n: i64,
        assets: &HashMap<i64, TrackAssets>,
    ) {
        let slot = track_n.rem_euclid(3) as usize;
        let rf_dst = &self.rf_ring[slot];
        let main = &assets[&track_n];
        let h0 = self.hp.h0_samples();

        enc.clear_buffer(rf_dst, 0, None);
        self.pulse
            .encode(
                gpu,
                enc,
                &main.tr_gpu,
                main.tr_cpu.len(),
                &main.ctl_gpu,
                main.lat_gpu[2].as_ref().map(|b| (b, main.lat_cpu[2].len())),
                rf_dst,
                N_TRK,
                PulseParams {
                    shift: 0.0,
                    h0,
                    um_per_sample: UM_PER_SAMPLE,
                },
            )
            .expect("primary pulse encode");

        let eff_main_width = self.hp.width_um * main.lat_mean_main;
        if self.hp.azimuth_error_deg > 0.0
            && azimuth_window(eff_main_width, self.hp.azimuth_error_deg, UM_PER_SAMPLE) >= 2
        {
            self.boxcar
                .encode_azimuth_with_workspace(
                    gpu,
                    enc,
                    &self.boxcar_ws_trk,
                    rf_dst,
                    rf_dst,
                    N_TRK,
                    eff_main_width,
                    self.hp.azimuth_error_deg,
                    UM_PER_SAMPLE,
                )
                .expect("main azimuth");
        }

        let adj_off = TapeSpeed::Sp.adjacent_track_offset_rf();
        for j in [-2i64, -1i64, 1i64, 2i64] {
            let idx = (j + 2) as usize;
            let wmax = main.lat_max[idx];
            if wmax < LATERAL_ACTIVE_THRESHOLD {
                continue;
            }
            let Some(nbr) = assets.get(&(track_n + j)) else {
                continue;
            };
            let Some(lat_buf) = main.lat_gpu[idx].as_ref() else {
                continue;
            };
            let nbr_ctl = PulseControls::from_buffers(
                main.ctl_gpu.warp.clone(),
                main.ctl_gpu.warp_len,
                main.ctl_gpu.dd.clone(),
                main.ctl_gpu.dd_len,
                self.const_one_mag.clone(),
                main.ctl_gpu.mag_len,
                main.ctl_gpu.max_abs_warp,
            )
            .expect("neighbor controls");
            let shift = -(j as f64) * adj_off;

            if j.abs() % 2 == 1 {
                enc.clear_buffer(&self.rf_tmp, 0, None);
                self.pulse
                    .encode(
                        gpu,
                        enc,
                        &nbr.tr_gpu,
                        nbr.tr_cpu.len(),
                        &nbr_ctl,
                        Some((lat_buf, main.lat_cpu[idx].len())),
                        &self.rf_tmp,
                        N_TRK,
                        PulseParams {
                            shift,
                            h0,
                            um_per_sample: UM_PER_SAMPLE,
                        },
                    )
                    .expect("neighbor pulse encode");
                self.boxcar
                    .encode_azimuth_add_with_workspace(
                        gpu,
                        enc,
                        &self.boxcar_ws_trk,
                        &self.rf_tmp,
                        rf_dst,
                        N_TRK,
                        self.hp.width_um * f64::from(wmax),
                        AZIMUTH_THETA_DEG,
                        UM_PER_SAMPLE,
                    )
                    .expect("neighbor azimuth add");
            } else {
                self.pulse
                    .encode(
                        gpu,
                        enc,
                        &nbr.tr_gpu,
                        nbr.tr_cpu.len(),
                        &nbr_ctl,
                        Some((lat_buf, main.lat_cpu[idx].len())),
                        rf_dst,
                        N_TRK,
                        PulseParams {
                            shift,
                            h0,
                            um_per_sample: UM_PER_SAMPLE,
                        },
                    )
                    .expect("same-azimuth neighbor pulse encode");
            }
        }

        let d_contour = contour_delay_samples(self.hp.pole_length_um, UM_PER_SAMPLE);
        if contour_is_active(self.hp.contour_amp, d_contour, N_TRK) {
            let fade = contour_fade_len(N_TRK);
            let half_amp = (0.5 * self.hp.contour_amp) as f32;
            self.ops
                .encode_reverse_f32(gpu, enc, rf_dst, &self.rf_tmp, N_TRK)
                .expect("contour rev 1");
            self.contour_lp
                .encode_with_workspace(
                    gpu,
                    enc,
                    &self.rf_tmp,
                    &self.rf_tmp2,
                    N_TRK,
                    Initial::Zero,
                    &self.iir_ws_trk,
                )
                .expect("contour lp 1");
            self.ops
                .encode_reverse_f32(gpu, enc, &self.rf_tmp2, &self.rf_tmp, N_TRK)
                .expect("contour rev 2");
            self.contour_lp
                .encode_with_workspace(
                    gpu,
                    enc,
                    &self.rf_tmp,
                    &self.rf_tmp2,
                    N_TRK,
                    Initial::Zero,
                    &self.iir_ws_trk,
                )
                .expect("contour lp 2");
            self.ops
                .encode_contour_fade_add(
                    gpu,
                    enc,
                    &self.rf_tmp2,
                    rf_dst,
                    d_contour,
                    half_amp,
                    fade,
                    N_TRK,
                )
                .expect("contour fade add");
        }

        let key = NoiseKey::new(BENCH_SEED, STREAM_HEAD, track_n);
        self.ops
            .encode_am_noise(gpu, enc, &self.rf_tmp, &key, self.head_noise.am_gain, N_TRK)
            .expect("am_noise");
        self.am_lpf
            .encode_with_workspace(
                gpu,
                enc,
                &self.rf_tmp,
                &self.rf_tmp2,
                N_TRK,
                Initial::Zero,
                &self.iir_ws_trk,
            )
            .expect("am LPF");
        self.ops
            .encode_head_mix(
                gpu,
                enc,
                rf_dst,
                &self.rf_tmp2,
                &key,
                self.head_noise,
                N_TRK,
            )
            .expect("head_mix");
        self.res_iir
            .encode_with_workspace(
                gpu,
                enc,
                rf_dst,
                &self.rf_tmp,
                N_TRK,
                Initial::Zero,
                &self.iir_ws_trk,
            )
            .expect("head resonance");
        enc.copy_buffer_to_buffer(
            &self.rf_tmp,
            0,
            rf_dst,
            0,
            (N_TRK * std::mem::size_of::<f32>()) as u64,
        );
    }

    fn encode_segment_assembly(&self, enc: &mut wgpu::CommandEncoder, track_n: i64) {
        let f32_bytes = std::mem::size_of::<f32>() as u64;
        let slot_prev = (track_n - 1).rem_euclid(3) as usize;
        let slot_curr = track_n.rem_euclid(3) as usize;
        let slot_next = (track_n + 1).rem_euclid(3) as usize;

        let pre_src = (FIELD_RF + TRACK_MARGIN_RF - SEGMENT_WARM_RF) as u64 * f32_bytes;
        let warm_bytes = SEGMENT_WARM_RF as u64 * f32_bytes;
        let margin_bytes = TRACK_MARGIN_RF as u64 * f32_bytes;
        let field_bytes = FIELD_RF as u64 * f32_bytes;

        enc.copy_buffer_to_buffer(&self.rf_ring[slot_prev], pre_src, &self.seg_a, 0, warm_bytes);
        enc.copy_buffer_to_buffer(
            &self.rf_ring[slot_curr],
            margin_bytes,
            &self.seg_a,
            warm_bytes,
            field_bytes,
        );
        enc.copy_buffer_to_buffer(
            &self.rf_ring[slot_next],
            margin_bytes,
            &self.seg_a,
            warm_bytes + field_bytes,
            warm_bytes,
        );
    }

    fn encode_process_segment(&self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder) {
        self.ops
            .encode_reduce_stats(
                gpu,
                enc,
                &self.seg_a,
                &self.stats_buf,
                ReduceOp::RmsF32,
                SEGMENT_WARM_RF,
                FIELD_RF,
                STAT_RMS_RF,
            )
            .expect("rms");
        self.eq
            .encode_with_workspace(
                gpu,
                enc,
                &self.seg_a,
                &self.seg_b,
                N_SEG,
                Initial::Zero,
                &self.iir_ws_seg,
            )
            .expect("eq");
        self.agc
            .encode_with_workspace(gpu, enc, &self.agc_ws, &self.seg_b, &self.seg_a, N_SEG)
            .expect("agc");
        self.doc
            .encode_with_workspace(gpu, enc, &self.doc_ws, &self.seg_a, &self.doc_mask_rf, N_SEG)
            .expect("doc");

        self.ops
            .encode_chroma_extract_box3(gpu, enc, &self.seg_a, &self.bb_cunder_tmp, N_SEG)
            .expect("chroma extract");
        self.chroma_lpf
            .encode_with_workspace(
                gpu,
                enc,
                &self.bb_cunder_tmp,
                &self.bb_cunder,
                N_BB,
                Initial::Zero,
                &self.iir_ws_bb,
            )
            .expect("chroma LPF");
        self.ops
            .encode_chroma_kill_dropout(
                gpu,
                enc,
                &self.doc_mask_rf,
                &self.bb_cunder,
                &self.bb_dropout,
                N_SEG,
            )
            .expect("chroma kill dropout");
        self.ops
            .encode_reduce_stats(
                gpu,
                enc,
                &self.bb_dropout,
                &self.stats_buf,
                ReduceOp::MeanU32Mask,
                ACTIVE_BB_START,
                FIELD_BB,
                STAT_DOC_FRAC,
            )
            .expect("doc_fraction");

        self.fm_hpf
            .encode_with_workspace(
                gpu,
                enc,
                &self.seg_a,
                &self.seg_b,
                N_SEG,
                Initial::Zero,
                &self.iir_ws_seg,
            )
            .expect("fm_hpf");
        self.discrim
            .encode(
                gpu,
                enc,
                &self.seg_b,
                &self.seg_a,
                N_SEG,
                self.deck.limiter_threshold as f32,
                self.deck.demod_delay,
            )
            .expect("discrim");
        self.demod_lpf
            .encode_with_workspace(
                gpu,
                enc,
                &self.seg_a,
                &self.seg_b,
                N_SEG,
                Initial::Settled(self.r_sync0),
                &self.iir_ws_seg,
            )
            .expect("demod LPF");
        self.ops
            .encode_prod_to_ire(gpu, enc, &self.seg_b, &self.seg_a, self.prod_to_ire, N_SEG)
            .expect("prod_to_ire");

        self.ops
            .encode_reduce_stats(
                gpu,
                enc,
                &self.seg_a,
                &self.stats_buf,
                ReduceOp::FirstScalar,
                0,
                1,
                STAT_Y0,
            )
            .expect("first y0");
        self.deemph
            .encode_settled_from_with_workspace(
                gpu,
                enc,
                &self.seg_a,
                &self.seg_b,
                N_SEG,
                &self.stats_buf,
                STAT_Y0 as u32,
                &self.iir_ws_seg,
            )
            .expect("deemph");

        self.ops
            .encode_reduce_stats(
                gpu,
                enc,
                &self.seg_b,
                &self.stats_buf,
                ReduceOp::MeanF32,
                0,
                N_SEG.min(RF_PER_LINE),
                STAT_MID,
            )
            .expect("line0 mean");
        self.coupling_hpf
            .encode_settled_from_with_workspace(
                gpu,
                enc,
                &self.seg_b,
                &self.seg_a,
                N_SEG,
                &self.stats_buf,
                STAT_MID as u32,
                &self.iir_ws_seg,
            )
            .expect("coupling HPF");

        self.ops
            .encode_add_scalar_and_decimate3(
                gpu,
                enc,
                &self.seg_a,
                &self.stats_buf,
                &self.bb_a,
                STAT_MID,
                N_SEG,
            )
            .expect("add scalar decimate3");
        self.luma_fir
            .encode(gpu, enc, &self.bb_a, &self.bb_b, N_BB)
            .expect("luma FIR");
        self.sharp
            .encode_settled_from_with_workspace(
                gpu,
                enc,
                &self.bb_b,
                &self.bb_a,
                N_BB,
                &self.stats_buf,
                STAT_MID as u32,
                &self.iir_ws_bb,
            )
            .expect("sharp");
        self.ops
            .encode_supply_disturbance(gpu, enc, &self.bb_a, &self.supply, N_BB)
            .expect("supply disturbance");
    }

    fn encode_stage_outputs(&self, enc: &mut wgpu::CommandEncoder) {
        let src_off = (ACTIVE_BB_START * std::mem::size_of::<f32>()) as u64;
        let bb_bytes = (FIELD_BB * std::mem::size_of::<f32>()) as u64;
        let stats_bytes = (STAT_BUF_LEN * std::mem::size_of::<f32>()) as u64;
        enc.copy_buffer_to_buffer(&self.bb_a, src_off, &self.staging, 0, bb_bytes);
        enc.copy_buffer_to_buffer(&self.bb_cunder, src_off, &self.staging, bb_bytes, bb_bytes);
        enc.copy_buffer_to_buffer(
            &self.bb_dropout,
            src_off,
            &self.staging,
            2 * bb_bytes,
            bb_bytes,
        );
        enc.copy_buffer_to_buffer(
            &self.stats_buf,
            0,
            &self.staging,
            3 * bb_bytes,
            stats_bytes,
        );
    }

    fn map_and_read_staging(&self, gpu: &Gpu) -> usize {
        let (tx, rx) = mpsc::channel();
        self.staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        gpu.device()
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll failed during field readback");
        rx.recv()
            .expect("staging callback dropped")
            .expect("failed to map staging buffer");

        let len = {
            let bytes = self
                .staging
                .slice(..)
                .get_mapped_range()
                .expect("map staging range");
            black_box(bytes[0]) as usize + bytes.len()
        };
        self.staging.unmap();
        len
    }
}

fn cpu_agc_pass(buf: &mut [f32], p: &DeckParams) {
    let gain = p.fm_gain as f32;
    for v in buf.iter_mut() {
        *v *= gain;
    }
    if p.agc_enabled {
        let alpha = (1.0 - (-1.0 / (p.agc_ms * 1.0e-3 * FS_RF)).exp()) as f32;
        let target = p.agc_target as f32;
        let k = buf.len().min(4000);
        let mut avg = buf[..k].iter().map(|v| v.abs()).sum::<f32>() / k as f32;
        let (gmin, gmax) = (0.25f32, p.agc_max_gain as f32);
        for v in buf.iter_mut() {
            let a = v.abs();
            let g = (target / (avg * std::f32::consts::FRAC_PI_2).max(1.0e-6)).clamp(gmin, gmax);
            avg += alpha * (a - avg);
            *v *= g;
        }
    }
}

fn cpu_doc_pass(buf: &mut [f32], mask: &mut [u8], p: &DeckParams) {
    if !p.doc_enabled {
        return;
    }
    let decay = (-1.0 / (0.35e-6 * FS_RF)).exp() as f32;
    let reference = if p.agc_enabled {
        p.agc_target as f32
    } else {
        1.0
    };
    let trip = (p.doc_trip * f64::from(reference)) as f32;
    let release = (p.doc_release * f64::from(reference)) as f32;
    let recirc = p.doc_recirculation as f32;
    let mut env = reference;
    let mut active = false;
    let mut hold = 0usize;
    for i in 0..buf.len() {
        env = buf[i].abs().max(env * decay);
        if !active && env < trip {
            active = true;
        } else if active && env > release {
            if hold == 0 {
                hold = 6;
            }
            hold -= 1;
            if hold == 0 {
                active = false;
            }
        } else if active {
            hold = 0;
        }
        if active && i >= RF_PER_LINE {
            buf[i] = buf[i - RF_PER_LINE] * recirc;
            mask[i] = 1;
        }
    }
}

fn cpu_render_track_rf(
    track_n: i64,
    hp: &HeadParams,
    assets: &HashMap<i64, TrackAssets>,
) -> Vec<f32> {
    let main = &assets[&track_n];
    let h0 = hp.h0_samples();
    let mut buf = vec![0.0f32; N_TRK];
    render_pulses(&main.tr_cpu, 0.0, &main.ctl_cpu, Some(&main.lat_cpu[2]), h0, &mut buf);

    let eff_main_width = hp.width_um * main.lat_mean_main;
    if hp.azimuth_error_deg > 0.0
        && azimuth_window(eff_main_width, hp.azimuth_error_deg, UM_PER_SAMPLE) >= 2
    {
        azimuth_smooth(&mut buf, eff_main_width, hp.azimuth_error_deg);
    }

    let adj_off = TapeSpeed::Sp.adjacent_track_offset_rf();
    let mut nb = vec![0.0f32; N_TRK];
    for j in [-2i64, -1i64, 1i64, 2i64] {
        let idx = (j + 2) as usize;
        let wmax = main.lat_max[idx];
        if wmax < LATERAL_ACTIVE_THRESHOLD {
            continue;
        }
        let Some(nbr) = assets.get(&(track_n + j)) else {
            continue;
        };
        let nctl = Controls {
            warp: main.ctl_cpu.warp.clone(),
            dd: main.ctl_cpu.dd.clone(),
            mag: vec![1.0f32; main.ctl_cpu.mag.len()],
        };
        nb.fill(0.0);
        render_pulses(
            &nbr.tr_cpu,
            -(j as f64) * adj_off,
            &nctl,
            Some(&main.lat_cpu[idx]),
            h0,
            &mut nb,
        );
        if j.abs() % 2 == 1 {
            azimuth_smooth(&mut nb, hp.width_um * f64::from(wmax), AZIMUTH_THETA_DEG);
        }
        for (a, &b) in buf.iter_mut().zip(nb.iter()) {
            *a += b;
        }
    }

    let mut rng = Rng::new(BENCH_SEED, STREAM_HEAD, track_n);
    head_front_end(&mut buf, hp, &mut rng);
    buf
}

fn print_row(name: &str, len: usize, gpu_ms: f64, cpu_ms: f64) {
    let speedup = cpu_ms / gpu_ms;
    println!(
        "{name:<32} {len:>9} {gpu_ms:>11.3} {cpu_ms:>11.3} {speedup:>9.2}x"
    );
}

fn main() {
    let features =
        wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    let gpu = Gpu::new_with_optional_features(features).expect("failed to initialize GPU adapter");
    let timer = TimerMode::new(&gpu);

    let info = gpu.adapter_info();
    println!(
        "GPU: {} ({:?}, {:?}) | Timing: {}",
        info.name,
        info.backend,
        info.device_type,
        timer.label()
    );
    println!("Warmup: {WARMUP_RUNS} runs, Median: {BENCH_RUNS} runs\n");
    println!(
        "{:<32} {:>9} {:>11} {:>11} {:>10}",
        "Benchmark", "N", "GPU (ms)", "CPU (ms)", "Speedup"
    );
    println!("{}", "-".repeat(78));

    let seg_rf = build_rf_signal(N_SEG);
    let trk_rf = build_rf_signal(N_TRK);
    let deck = DeckParams {
        eq_peaks: EQ_PEAKS.to_vec(),
        sharp_db: 2.5,
        dc_error_ire: -2.0,
        supply: SupplyParams {
            hum_ire: 1.8,
            mains_hz: 60.0,
            ripple_peakiness: 0.4,
            smps_hz: 28_500.0,
            smps_ire: 0.9,
            phase: 0.1,
            lanes: None,
        },
        ..DeckParams::default()
    };

    // 1. Boxcar (N_seg = 727,545, w = 91).
    {
        let boxcar = Boxcar::new(&gpu).expect("Boxcar");
        let ws = BoxcarWorkspace::new(&gpu, N_SEG).expect("BoxcarWorkspace");
        let src = gpu.upload_f32(&seg_rf, "boxcar_src");
        let dst = gpu.storage_f32(N_SEG, "boxcar_dst");
        let gpu_ms = bench_gpu(
            &gpu,
            &timer,
            |_| {},
            |enc| {
                boxcar
                    .encode_boxcar_with_workspace(&gpu, enc, &ws, &src, &dst, N_SEG, BOXCAR_W)
                    .expect("boxcar");
            },
        );
        let cpu_ms = bench_cpu(|| {
            let y = cpu_boxcar(&seg_rf, BOXCAR_W);
            black_box(&y);
        });
        print_row("Boxcar (w=91)", N_SEG, gpu_ms, cpu_ms);
    }

    // 2. AzimuthAdd (N_trk = 738,465, 58 um, 12 deg).
    {
        let boxcar = Boxcar::new(&gpu).expect("Boxcar");
        let ws = BoxcarWorkspace::new(&gpu, N_TRK).expect("BoxcarWorkspace");
        let src = gpu.upload_f32(&trk_rf, "az_src");
        let clean_dst = gpu.upload_f32(&trk_rf, "az_clean_dst");
        let dst = gpu.storage_f32(N_TRK, "az_dst");
        let bytes = (N_TRK * std::mem::size_of::<f32>()) as u64;

        let gpu_ms = bench_gpu(
            &gpu,
            &timer,
            |enc| enc.copy_buffer_to_buffer(&clean_dst, 0, &dst, 0, bytes),
            |enc| {
                boxcar
                    .encode_azimuth_add_with_workspace(
                        &gpu,
                        enc,
                        &ws,
                        &src,
                        &dst,
                        N_TRK,
                        AZIMUTH_WIDTH_UM,
                        AZIMUTH_THETA_DEG,
                        UM_PER_SAMPLE,
                    )
                    .expect("azimuth add");
            },
        );
        let mut az_state = (trk_rf.clone(), trk_rf.clone());
        let cpu_ms = bench_cpu_state(
            &mut az_state,
            |(cpu_dst, cpu_tmp)| {
                cpu_tmp.copy_from_slice(&trk_rf);
                cpu_dst.copy_from_slice(&trk_rf);
            },
            |(cpu_dst, cpu_tmp)| {
                azimuth_smooth(cpu_tmp, AZIMUTH_WIDTH_UM, AZIMUTH_THETA_DEG);
                for (d, &s) in cpu_dst.iter_mut().zip(cpu_tmp.iter()) {
                    *d += s;
                }
                black_box(&*cpu_dst);
            },
        );
        print_row("AzimuthAdd (58um, 12deg)", N_TRK, gpu_ms, cpu_ms);
    }

    // 3. AgcKernel (N_seg = 727,545).
    {
        let agc = AgcKernel::new(&gpu, AgcParams::from_deck(&deck, FS_RF)).expect("AGC");
        let ws = AgcWorkspace::new(&gpu, N_SEG).expect("AgcWorkspace");
        let src = gpu.upload_f32(&seg_rf, "agc_src");
        let dst = gpu.storage_f32(N_SEG, "agc_dst");

        let gpu_ms = bench_gpu(
            &gpu,
            &timer,
            |_| {},
            |enc| {
                agc.encode_with_workspace(&gpu, enc, &ws, &src, &dst, N_SEG)
                    .expect("agc");
            },
        );
        let mut cpu_buf = seg_rf.clone();
        let cpu_ms = bench_cpu_state(
            &mut cpu_buf,
            |buf| buf.copy_from_slice(&seg_rf),
            |buf| {
                cpu_agc_pass(buf, &deck);
                black_box(&*buf);
            },
        );
        print_row("AgcKernel", N_SEG, gpu_ms, cpu_ms);
    }

    // 4. DocKernel (N_seg = 727,545).
    {
        let doc = DocKernel::new(&gpu, DocParams::from_deck(&deck, FS_RF, RF_PER_LINE)).expect("DOC");
        let ws = DocWorkspace::new(&gpu, N_SEG).expect("DocWorkspace");
        let clean = gpu.upload_f32(&seg_rf, "doc_clean");
        let buf = gpu.storage_f32(N_SEG, "doc_buf");
        let mask = deck_storage_u32(&gpu, N_SEG);
        let bytes = (N_SEG * std::mem::size_of::<f32>()) as u64;

        let gpu_ms = bench_gpu(
            &gpu,
            &timer,
            |enc| enc.copy_buffer_to_buffer(&clean, 0, &buf, 0, bytes),
            |enc| {
                doc.encode_with_workspace(&gpu, enc, &ws, &buf, &mask, N_SEG)
                    .expect("doc");
            },
        );
        let mut doc_state = (seg_rf.clone(), vec![0u8; N_SEG]);
        let cpu_ms = bench_cpu_state(
            &mut doc_state,
            |(cpu_buf, cpu_mask)| {
                cpu_buf.copy_from_slice(&seg_rf);
                cpu_mask.fill(0);
            },
            |(cpu_buf, cpu_mask)| {
                cpu_doc_pass(cpu_buf, cpu_mask, &deck);
                black_box(&*cpu_mask);
                black_box(&*cpu_buf);
            },
        );
        print_row("DocKernel", N_SEG, gpu_ms, cpu_ms);
    }

    // 5. DeckOps microbenchmarks.
    let ops = DeckOps::new(&gpu).expect("DeckOps");
    let hp = HeadParams {
        azimuth_error_deg: 0.4,
        contour_amp: 0.08,
        ..HeadParams::default()
    };
    let head_noise = HeadNoiseParams::from_ntsc_head(&hp).expect("HeadNoiseParams");
    {
        let clean_rf = gpu.upload_f32(&trk_rf, "hm_clean");
        let rf_buf = gpu.storage_f32(N_TRK, "hm_rf");
        let am_env = gpu.upload_f32(&vec![0.01f32; N_TRK], "hm_am");
        let key = NoiseKey::new(BENCH_SEED, STREAM_HEAD, BENCH_TRACK_N);
        let bytes = (N_TRK * std::mem::size_of::<f32>()) as u64;

        let gpu_ms = bench_gpu(
            &gpu,
            &timer,
            |enc| enc.copy_buffer_to_buffer(&clean_rf, 0, &rf_buf, 0, bytes),
            |enc| {
                ops.encode_head_mix(&gpu, enc, &rf_buf, &am_env, &key, head_noise, N_TRK)
                    .expect("head_mix");
            },
        );
        let am_cpu = vec![0.01f32; N_TRK];
        let mut cpu_buf = trk_rf.clone();
        let cpu_ms = bench_cpu_state(
            &mut cpu_buf,
            |buf| buf.copy_from_slice(&trk_rf),
            |buf| {
                let mut rng = Rng::new(BENCH_SEED, STREAM_HEAD, BENCH_TRACK_N);
                for (dst, &am) in buf.iter_mut().zip(am_cpu.iter()) {
                    *dst =
                        *dst * (1.0 + am) * head_noise.gain_total + rng.gauss() * head_noise.sigma;
                }
                black_box(&*buf);
            },
        );
        print_row("DeckOps::head_mix", N_TRK, gpu_ms, cpu_ms);
    }

    {
        let rf_src = gpu.upload_f32(&seg_rf, "cu_rf_src");
        let cu_dst = gpu.storage_f32(N_BB, "cu_dst");
        let gpu_ms = bench_gpu(
            &gpu,
            &timer,
            |_| {},
            |enc| {
                ops.encode_chroma_extract_box3(&gpu, enc, &rf_src, &cu_dst, N_SEG)
                    .expect("chroma_extract_box3");
            },
        );
        let mut cu_cpu = vec![0.0f32; N_BB];
        let cpu_ms = bench_cpu(|| {
            for (k, out) in cu_cpu.iter_mut().enumerate() {
                let s = OS * k;
                *out = (seg_rf[s] + seg_rf[s + 1] + seg_rf[s + 2]) * (1.0 / 3.0);
            }
            black_box(&cu_cpu);
        });
        print_row("DeckOps::chroma_extract_box3", N_SEG, gpu_ms, cpu_ms);
    }

    {
        let y_src = gpu.upload_f32(&seg_rf, "dec_y_src");
        let stats = gpu.upload_f32(&[5.0f32; STAT_BUF_LEN], "dec_stats");
        let lb_dst = gpu.storage_f32(N_BB, "dec_lb_dst");
        let gpu_ms = bench_gpu(
            &gpu,
            &timer,
            |_| {},
            |enc| {
                ops.encode_add_scalar_and_decimate3(
                    &gpu,
                    enc,
                    &y_src,
                    &stats,
                    &lb_dst,
                    STAT_MID,
                    N_SEG,
                )
                .expect("add_scalar_and_decimate3");
            },
        );
        let mut lb_cpu = vec![0.0f32; N_BB];
        let mid = 5.0f32;
        let cpu_ms = bench_cpu(|| {
            for (k, out) in lb_cpu.iter_mut().enumerate() {
                *out = seg_rf[OS * k] + mid;
            }
            black_box(&lb_cpu);
        });
        print_row("DeckOps::add_scalar_decimate3", N_SEG, gpu_ms, cpu_ms);
    }

    {
        let g0_seg = ntsc_consts::switch_time(BENCH_TRACK_N) - SEGMENT_WARM_RF as i64;
        let sup_params =
            SupplyDisturbanceParams::from_ntsc_supply(&deck.supply, deck.dc_error_ire, g0_seg)
                .expect("supply");
        let clean_bb = gpu.upload_f32(&seg_rf[..N_BB], "sup_clean");
        let luma_buf = gpu.storage_f32(N_BB, "sup_luma");
        let bytes = (N_BB * std::mem::size_of::<f32>()) as u64;

        let gpu_ms = bench_gpu(
            &gpu,
            &timer,
            |enc| enc.copy_buffer_to_buffer(&clean_bb, 0, &luma_buf, 0, bytes),
            |enc| {
                ops.encode_supply_disturbance(&gpu, enc, &luma_buf, &sup_params, N_BB)
                    .expect("supply_disturbance");
            },
        );
        let dc_err = deck.dc_error_ire as f32;
        let mut luma_cpu = seg_rf[..N_BB].to_vec();
        let cpu_ms = bench_cpu_state(
            &mut luma_cpu,
            |luma| luma.copy_from_slice(&seg_rf[..N_BB]),
            |luma| {
                for (k, v) in luma.iter_mut().enumerate() {
                    let (off, gm) =
                        cpu_supply_disturbance(&deck.supply, g0_seg + (k * OS) as i64);
                    *v = *v * gm + off + dc_err;
                }
                black_box(&*luma);
            },
        );
        print_row("DeckOps::supply_disturbance", N_BB, gpu_ms, cpu_ms);
    }

    // 6. Full NTSC SP field (`render_rf + segment + process_segment`).
    println!();
    let rec_params = RecordParams::default();
    let tracking = TrackingParams {
        offset_um: 0.0,
        slope_um: 10.0,
        bow_um: 3.0,
        wander_um: 0.0,
    };
    let mech = Mech::new(MechParams::default(), BENCH_SEED ^ 0x11);
    let tape = Tape::new(TapeParams::default(), BENCH_SEED ^ 0x22);
    let src = BenchBarsSource;

    let mut assets: HashMap<i64, TrackAssets> = HashMap::new();
    for m in (BENCH_TRACK_N - 2)..=(BENCH_TRACK_N + 2) {
        let g0_m = ntsc_consts::switch_time(m) - TRACK_MARGIN_RF as i64;
        let tr_cpu = record_track(&src, &rec_params, m.rem_euclid(2) as usize, g0_m, N_TRK);
        let mut ctl_cpu = Controls::new(N_TRK);
        mech.fill_warp(m, g0_m, &mut ctl_cpu);
        tape.paint(m, g0_m, hp.width_um, &mut ctl_cpu);

        if m == BENCH_TRACK_N {
            let v0 = (TRACK_MARGIN_RF + 110 * RF_PER_LINE + 450) / STRIDE;
            let v1 = (v0 + 700 / STRIDE + 1).min(ctl_cpu.mag.len());
            for v in &mut ctl_cpu.mag[v0..v1] {
                *v = 0.0;
            }
        }
        let lat_cpu = lateral_weights(
            &tracking,
            TapeSpeed::Sp,
            hp.width_um,
            BENCH_SEED ^ 0x33,
            m,
            N_TRK,
            g0_m,
        );
        let lat_max = [
            lat_cpu[0].iter().copied().fold(0.0f32, f32::max),
            lat_cpu[1].iter().copied().fold(0.0f32, f32::max),
            lat_cpu[2].iter().copied().fold(0.0f32, f32::max),
            lat_cpu[3].iter().copied().fold(0.0f32, f32::max),
            lat_cpu[4].iter().copied().fold(0.0f32, f32::max),
        ];
        let lat_mean_main =
            lat_cpu[2].iter().map(|&v| f64::from(v)).sum::<f64>() / lat_cpu[2].len() as f64;

        let tr_gpu = PulseRenderer::upload_transitions(&gpu, &tr_cpu).expect("tr upload");
        let ctl_gpu = PulseControls::upload(&gpu, &ctl_cpu).expect("ctl upload");
        let mut lat_gpu = Vec::with_capacity(5);
        for (idx, wv) in lat_cpu.iter().enumerate() {
            if lat_max[idx] >= LATERAL_ACTIVE_THRESHOLD || idx == 2 {
                lat_gpu.push(Some(gpu.upload_f32(wv, "bench_lat")));
            } else {
                lat_gpu.push(None);
            }
        }
        assets.insert(
            m,
            TrackAssets {
                tr_cpu,
                ctl_cpu,
                lat_cpu,
                lat_max,
                lat_mean_main,
                tr_gpu,
                ctl_gpu,
                lat_gpu,
            },
        );
    }

    let g0_seg = ntsc_consts::switch_time(BENCH_TRACK_N) - SEGMENT_WARM_RF as i64;
    let mag_len = assets[&BENCH_TRACK_N].ctl_gpu.mag_len;
    let chain = FullFieldGpuChain::new(&gpu, &hp, &deck, g0_seg, mag_len);

    // Pre-populate neighboring `rf_ring` slots (`n-1`, `n+1`) on GPU and CPU once before timing
    // steady-state 1-field playback (`1x render_rf(n) + segment assembly + process_segment(n)`).
    {
        let mut init_enc = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bench_populate_neighbors"),
            });
        chain.encode_render_rf(&gpu, &mut init_enc, BENCH_TRACK_N - 1, &assets);
        chain.encode_render_rf(&gpu, &mut init_enc, BENCH_TRACK_N + 1, &assets);
        gpu.queue().submit(Some(init_enc.finish()));
        gpu.device()
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("neighbor setup poll");
    }

    let cpu_rf_prev = cpu_render_track_rf(BENCH_TRACK_N - 1, &hp, &assets);
    let cpu_rf_next = cpu_render_track_rf(BENCH_TRACK_N + 1, &hp, &assets);

    let render_gpu_ms = bench_gpu(
        &gpu,
        &timer,
        |_| {},
        |enc| {
            chain.encode_render_rf(&gpu, enc, BENCH_TRACK_N, &assets);
        },
    );
    let render_cpu_ms = bench_cpu(|| {
        let rf = cpu_render_track_rf(BENCH_TRACK_N, &hp, &assets);
        black_box(&rf);
    });
    print_row("NTSC SP render_rf(n)", N_TRK, render_gpu_ms, render_cpu_ms);

    let clean_seg_rf = gpu.upload_f32(&seg_rf, "bench_clean_seg_rf");
    let seg_bytes = (N_SEG * std::mem::size_of::<f32>()) as u64;
    let proc_gpu_ms = bench_gpu(
        &gpu,
        &timer,
        |enc| enc.copy_buffer_to_buffer(&clean_seg_rf, 0, &chain.seg_a, 0, seg_bytes),
        |enc| {
            chain.encode_process_segment(&gpu, enc);
        },
    );
    let proc_cpu_ms = bench_cpu(|| {
        let out = cpu_process_segment(&seg_rf, &deck, g0_seg);
        black_box(&out);
    });
    print_row("NTSC SP process_segment", N_SEG, proc_gpu_ms, proc_cpu_ms);

    let full_ts_gpu_ms = bench_gpu(
        &gpu,
        &timer,
        |_| {},
        |enc| {
            chain.encode_render_rf(&gpu, enc, BENCH_TRACK_N, &assets);
            chain.encode_segment_assembly(enc, BENCH_TRACK_N);
            chain.encode_process_segment(&gpu, enc);
        },
    );

    let full_e2e_gpu_ms = {
        let mut times = Vec::with_capacity(BENCH_RUNS);
        for iter in 0..(WARMUP_RUNS + BENCH_RUNS) {
            let t0 = Instant::now();
            let mut enc = gpu
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("bench_full_field_e2e"),
                });
            chain.encode_render_rf(&gpu, &mut enc, BENCH_TRACK_N, &assets);
            chain.encode_segment_assembly(&mut enc, BENCH_TRACK_N);
            chain.encode_process_segment(&gpu, &mut enc);
            chain.encode_stage_outputs(&mut enc);
            gpu.queue().submit(Some(enc.finish()));
            let read_len = chain.map_and_read_staging(&gpu);
            black_box(read_len);
            let ms = t0.elapsed().as_secs_f64() * 1.0e3;
            if iter >= WARMUP_RUNS {
                times.push(ms);
            }
        }
        median_ms(times)
    };

    let full_cpu_ms = bench_cpu(|| {
        let rf_curr = cpu_render_track_rf(BENCH_TRACK_N, &hp, &assets);
        let mut cpu_seg = Vec::with_capacity(N_SEG);
        let pre_start = FIELD_RF + TRACK_MARGIN_RF - SEGMENT_WARM_RF;
        cpu_seg.extend_from_slice(&cpu_rf_prev[pre_start..pre_start + SEGMENT_WARM_RF]);
        cpu_seg.extend_from_slice(&rf_curr[TRACK_MARGIN_RF..TRACK_MARGIN_RF + FIELD_RF]);
        cpu_seg.extend_from_slice(&cpu_rf_next[TRACK_MARGIN_RF..TRACK_MARGIN_RF + SEGMENT_WARM_RF]);
        let seg_out = cpu_process_segment(&cpu_seg, &deck, g0_seg);
        let bb_end = ACTIVE_BB_START + FIELD_BB;
        black_box(&seg_out.luma[ACTIVE_BB_START..bb_end]);
        black_box(&seg_out.cunder[ACTIVE_BB_START..bb_end]);
        black_box(&seg_out.dropout[ACTIVE_BB_START..bb_end]);
    });

    print_row("Full SP field (1-enc GPU TS)", N_SEG, full_ts_gpu_ms, full_cpu_ms);
    print_row("Full SP field (e2e+readback)", N_SEG, full_e2e_gpu_ms, full_cpu_ms);

    // 7. Nonlinear sub-deemphasis (LP / EP / HQ) GPU vs CPU on N_SEG.
    println!();
    {
        let mut ire_seg = vec![0.0f32; N_SEG];
        for (i, dst) in ire_seg.iter_mut().enumerate() {
            let phase = (i % RF_PER_LINE) as f64 / RF_PER_LINE as f64;
            *dst = 25.0 + 45.0 * (2.0 * PI * 3.0 * phase).sin() as f32;
        }
        let src_gpu = gpu.upload_f32(&ire_seg, "bench_subde_src");
        let dst_gpu = gpu.storage_f32(N_SEG, "bench_subde_dst");
        let scalar_buf = gpu.upload_f32(&[ire_seg[0], 0.0, 0.0, 0.0], "bench_subde_y0");
        let mut cpu_work = vec![0.0f32; N_SEG];

        let lp_figs = SubEmphasisParams::for_speed(TapeSpeed::Lp).expect("LP figures");
        let ep_figs = SubEmphasisParams::for_speed(TapeSpeed::Ep).expect("EP figures");
        for (label, figs) in [
            ("SubDeemphasis::LP", lp_figs),
            ("SubDeemphasis::EP", ep_figs),
            ("SubDeemphasis::HQ", HQ_FIGURES),
        ] {
            let params = SubDeemphasisParams::from_ntsc(&figs, FS_RF);
            let sub_gpu = SubDeemphasisGpu::new(&gpu, params).expect("SubDeemphasisGpu");
            let gpu_ms = bench_gpu(
                &gpu,
                &timer,
                |_| {},
                |enc| {
                    sub_gpu
                        .encode_settled_from(&gpu, enc, &src_gpu, &dst_gpu, N_SEG, &scalar_buf, 0)
                        .expect("sub_deemphasis encode");
                },
            );
            let x0 = f64::from(ire_seg[0]);
            let mut sub_state = (&mut cpu_work, CpuSubDeemphasis::new(&figs, FS_RF));
            let cpu_ms = bench_cpu_state(
                &mut sub_state,
                |(b, sub_cpu)| {
                    b.copy_from_slice(&ire_seg);
                    sub_cpu.settle(x0);
                },
                |(b, sub_cpu)| {
                    sub_cpu.process(b);
                    black_box(&**b);
                },
            );
            print_row(label, N_SEG, gpu_ms, cpu_ms);
        }
    }

    // 8. External RF interference pickup (`RfPickupKernel`) GPU vs CPU on N_TRK.
    println!();
    {
        let clean_rf = gpu.upload_f32(&trk_rf, "bench_itf_clean");
        let work_rf = gpu.storage_f32(N_TRK, "bench_itf_work");
        let work_bytes = (N_TRK * std::mem::size_of::<f32>()) as u64;
        let rf_pickup = RfPickupKernel::new(&gpu).expect("RfPickupKernel");
        let a_nom = nominal_fm_amplitude(NOMINAL_CARRIER_HZ, hp.h0_samples());
        let g0_trk = ntsc_consts::switch_time(BENCH_TRACK_N) - TRACK_MARGIN_RF as i64;
        let mut cpu_work = trk_rf.clone();

        let cases = [
            (
                "RfPickup::Am",
                {
                    let mut p = InterferenceParams { seed: BENCH_SEED, ..Default::default() };
                    p.radio.modulation = RadioMod::Am;
                    p.radio.freq_hz = 2.85e6;
                    p.radio.field_vpm = 4.0;
                    p.radio.depth = 0.65;
                    p
                },
            ),
            (
                "RfPickup::Ssb",
                {
                    let mut p = InterferenceParams { seed: BENCH_SEED, ..Default::default() };
                    p.radio.modulation = RadioMod::Ssb;
                    p.radio.freq_hz = 2.85e6;
                    p.radio.field_vpm = 4.0;
                    p
                },
            ),
            (
                "RfPickup::Dimmer",
                {
                    let mut p = InterferenceParams { seed: BENCH_SEED, ..Default::default() };
                    p.mains.dimmer_angle_deg = 70.0;
                    p.coupling.dimmer_rf_ratio = 0.08;
                    p.coupling.dimmer_rf_hz = 1.6e6;
                    p.coupling.dimmer_rf_tau_s = 2.5e-6;
                    p
                },
            ),
            (
                "RfPickup::Am+Dimmer",
                {
                    let mut p = InterferenceParams { seed: BENCH_SEED, ..Default::default() };
                    p.radio.modulation = RadioMod::Am;
                    p.radio.freq_hz = 2.85e6;
                    p.radio.field_vpm = 4.0;
                    p.radio.depth = 0.65;
                    p.mains.dimmer_angle_deg = 70.0;
                    p.coupling.dimmer_rf_ratio = 0.08;
                    p.coupling.dimmer_rf_hz = 1.6e6;
                    p.coupling.dimmer_rf_tau_s = 2.5e-6;
                    p
                },
            ),
        ];

        for (label, itf) in cases {
            let gpu_ms = bench_gpu(
                &gpu,
                &timer,
                |enc| enc.copy_buffer_to_buffer(&clean_rf, 0, &work_rf, 0, work_bytes),
                |enc| {
                    rf_pickup
                        .encode_rf_pickup_add(&gpu, enc, &work_rf, &itf, FS_RF, g0_trk, N_TRK, a_nom)
                        .expect("rf_pickup_add");
                },
            );
            let cpu_ms = bench_cpu_state(
                &mut cpu_work,
                |b| b.copy_from_slice(&trk_rf),
                |b| {
                    cpu_rf_pickup_add(&itf, g0_trk, b, a_nom);
                    black_box(&*b);
                },
            );
            print_row(label, N_TRK, gpu_ms, cpu_ms);
        }
    }

    // 9. Steady-state `VramPlaybackEngine` streaming (3-slot rf_ring + staging[0..2]).
    println!();
    {
        let params = vhsphys_core::ntsc::pipeline::Params {
            deck: deck.clone(),
            ..Default::default()
        };
        let total_fields = (WARMUP_RUNS + BENCH_RUNS) as i64;
        let base_a = &assets[&0];
        let base_b = &assets[&1];
        let make_td = |track_n: i64| -> TrackData {
            let parity = track_n.rem_euclid(2) as usize;
            let a = if parity == 0 { base_a } else { base_b };
            let tr = convert_ntsc_transitions(&a.tr_cpu).expect("convert_ntsc");
            TrackData::new(
                vhsphys_gpu::VideoStandard::Ntsc,
                track_n,
                tr,
                a.ctl_cpu.warp.clone(),
                a.ctl_cpu.dd.clone(),
                a.ctl_cpu.mag.clone(),
                a.lat_cpu.clone(),
            )
            .expect("TrackData")
        };
        let mut ntsc_tracks: HashMap<i64, TrackData> = HashMap::new();
        let mut ntsc_nbrs: HashMap<i64, Vec<GpuTransition>> = HashMap::new();
        for m in -3..=(total_fields + 3) {
            let parity = m.rem_euclid(2) as usize;
            let a = if parity == 0 { base_a } else { base_b };
            ntsc_nbrs.insert(m, convert_ntsc_transitions(&a.tr_cpu).expect("nbr convert"));
            if (-1..=total_fields + 1).contains(&m) {
                ntsc_tracks.insert(m, make_td(m));
            }
        }
        struct StreamSource {
            tracks: HashMap<i64, TrackData>,
            neighbors: HashMap<i64, Vec<GpuTransition>>,
        }
        impl TrackSource for StreamSource {
            fn track_data(&mut self, track_n: i64) -> Result<Option<&TrackData>, GpuError> {
                Ok(self.tracks.get(&track_n))
            }
            fn neighbor_transitions(
                &mut self,
                track_n: i64,
            ) -> Result<Option<&[GpuTransition]>, GpuError> {
                Ok(self.neighbors.get(&track_n).map(|v| v.as_slice()))
            }
        }
        let mut source = StreamSource {
            tracks: ntsc_tracks,
            neighbors: ntsc_nbrs,
        };

        let mut engine =
            VramPlaybackEngine::new(&gpu, PlaybackConfig::from_ntsc(&params)).expect("NTSC engine");
        let usage = engine.vram_usage();
        println!(
            "VramPlaybackEngine NTSC VRAM: total={:.2} MiB (ring+pipe+ws={:.2} MiB, staging={:.2} MiB, upload_cache={:.2} MiB)",
            usage.total_bytes as f64 / (1024.0 * 1024.0),
            (usage.ring_and_pipeline_bytes + usage.workspace_bytes) as f64 / (1024.0 * 1024.0),
            usage.staging_bytes as f64 / (1024.0 * 1024.0),
            usage.upload_cache_bytes as f64 / (1024.0 * 1024.0),
        );

        // Prime tracks -1..=0 once so the timed loop strictly exercises steady-state 1-track updates.
        let mut step_field: i64 = 0;
        let stream_ts_ms = bench_gpu(
            &gpu,
            &timer,
            |_| {},
            |enc| {
                engine
                    .ensure_field_tracks(&gpu, enc, step_field, &mut source)
                    .expect("ensure_field_tracks");
                engine
                    .encode_assemble_segment(enc, step_field)
                    .expect("assemble");
                engine
                    .encode_process_segment(&gpu, enc, step_field)
                    .expect("process_segment");
                step_field += 1;
            },
        );
        print_row("VramPlayback NTSC (1-enc TS)", N_SEG, stream_ts_ms, full_cpu_ms);

        // Sync single-field e2e+readback streaming latency (1 track render + process + download).
        engine.invalidate_ring();
        let sync_stream_ms = {
            let mut times = Vec::with_capacity(BENCH_RUNS);
            for f in 0..(WARMUP_RUNS + BENCH_RUNS) {
                let t0 = Instant::now();
                let out = engine
                    .process_field_sync(&gpu, f as i64, &mut source)
                    .expect("sync field");
                black_box(out.luma.len());
                let ms = t0.elapsed().as_secs_f64() * 1.0e3;
                if f >= WARMUP_RUNS {
                    times.push(ms);
                }
            }
            median_ms(times)
        };
        print_row("VramPlayback NTSC (sync e2e)", N_SEG, sync_stream_ms, full_cpu_ms);

        // Double-buffered pipelined throughput (staging[0..2] overlapped queue + readback).
        engine.invalidate_ring();
        for wf in 0..WARMUP_RUNS {
            let out = engine
                .process_field_sync(&gpu, wf as i64, &mut source)
                .expect("warmup");
            black_box(out.luma.len());
        }
        let base_f = WARMUP_RUNS as i64;
        let t_pipe = Instant::now();
        let mut slots = [
            engine.submit_field(&gpu, base_f, &mut source).expect("pipe0"),
            engine
                .submit_field(&gpu, base_f + 1, &mut source)
                .expect("pipe1"),
        ];
        for i in 2..BENCH_RUNS {
            let oldest = i % 2;
            let done = engine.collect_field(&gpu, slots[oldest]).expect("collect");
            black_box(done.luma.len());
            slots[oldest] = engine
                .submit_field(&gpu, base_f + i as i64, &mut source)
                .expect("submit");
        }
        while let Some(done) = engine.collect_oldest(&gpu).expect("drain") {
            black_box(done.luma.len());
        }
        let pipe_ms = (t_pipe.elapsed().as_secs_f64() * 1.0e3) / BENCH_RUNS as f64;
        print_row("VramPlayback NTSC (pipe e2e)", N_SEG, pipe_ms, full_cpu_ms);

        // PAL SP VRAM usage + steady-state streaming vs CPU.
        let pal_params = pal::pipeline::Params {
            deck: pal::electronics::DeckParams {
                eq_peaks: EQ_PEAKS.to_vec(),
                ..Default::default()
            },
            ..Default::default()
        };
        let pal_n_trk = pal::consts::FIELD_RF + 2 * pal::consts::TRACK_MARGIN_RF;
        let pal_n_seg = pal::consts::FIELD_RF + 2 * pal::consts::SEGMENT_WARM_RF;
        let pal_rec = pal::record::RecordParams::default();
        let pal_mech = pal::mech::Mech::new(pal::mech::MechParams::default(), BENCH_SEED ^ 0x44);
        let pal_tape = pal::tape::Tape::new(pal::tape::TapeParams::default(), BENCH_SEED ^ 0x55);
        let pal_src = {
            struct PalBarsSource;
            impl pal::record::VideoSource for PalBarsSource {
                fn fill(&self, s: i64, y: &mut [f32], cu: &mut [f32], cv: &mut [f32]) {
                    let bb_per_line = (pal::consts::RF_PER_LINE / pal::consts::OS) as i64;
                    for k in 0..y.len() {
                        let col = (s + k as i64).rem_euclid(bb_per_line) as usize;
                        y[k] = if col < LINE_SYNC_END_BB {
                            pal::consts::SYNC_IRE
                        } else if (LINE_WHITE_START_BB..LINE_WHITE_END_BB).contains(&col) {
                            95.0
                        } else {
                            7.5
                        };
                        cu[k] = 0.0;
                        cv[k] = 0.0;
                    }
                }
            }
            PalBarsSource
        };
        let mut pal_templates = Vec::with_capacity(2);
        let mut pal_cpu_tracks = Vec::with_capacity(3);
        let mut pal_cpu_trans = Vec::with_capacity(2);
        let mut pal_cpu_ctls = Vec::with_capacity(2);
        let mut pal_cpu_lats = Vec::with_capacity(2);
        for m in 0..2i64 {
            let g0_m = pal::consts::switch_time(m) - pal::consts::TRACK_MARGIN_RF as i64;
            let tr = pal::record::record_track(&pal_src, &pal_rec, m as usize, g0_m, pal_n_trk);
            let mut ctl = pal::head::Controls::new(pal_n_trk);
            pal_mech.fill_warp(m, g0_m, &mut ctl);
            pal_tape.paint(m, g0_m, pal_params.heads[m as usize].width_um, &mut ctl);
            let lat = pal::tracking::lateral_weights(
                &pal_params.tracking,
                pal::format::TapeSpeed::Sp,
                pal_params.heads[m as usize].width_um,
                BENCH_SEED ^ 0x66,
                m,
                pal_n_trk,
                g0_m,
            );
            pal_templates.push(
                TrackData::new(
                    vhsphys_gpu::VideoStandard::Pal,
                    m,
                    vhsphys_gpu::playback::convert_pal_transitions(&tr).expect("pal tr"),
                    ctl.warp.clone(),
                    ctl.dd.clone(),
                    ctl.mag.clone(),
                    lat.clone(),
                )
                .expect("pal td"),
            );
            pal_cpu_trans.push(tr);
            pal_cpu_ctls.push(ctl);
            pal_cpu_lats.push(lat);
        }
        for k in 0..3 {
            let p_idx = k % 2;
            let mut buf = vec![0.0f32; pal_n_trk];
            pal::head::render_pulses(
                &pal_cpu_trans[p_idx],
                0.0,
                &pal_cpu_ctls[p_idx],
                Some(&pal_cpu_lats[p_idx][2]),
                pal_params.heads[p_idx].h0_samples(),
                &mut buf,
            );
            let mut rng = Rng::new(BENCH_SEED, STREAM_HEAD, k as i64);
            pal::head::head_front_end(&mut buf, &pal_params.heads[p_idx], &mut rng);
            pal_cpu_tracks.push(buf);
        }

        let mut pal_tracks: HashMap<i64, TrackData> = HashMap::new();
        let mut pal_nbrs: HashMap<i64, Vec<GpuTransition>> = HashMap::new();
        for m in -3..=(total_fields + 3) {
            let p_idx = m.rem_euclid(2) as usize;
            pal_nbrs.insert(m, pal_templates[p_idx].transitions.clone());
            if m >= -1 && m <= total_fields + 1 {
                let mut td = pal_templates[p_idx].clone();
                td.track_n = m;
                pal_tracks.insert(m, td);
            }
        }
        let mut pal_source = StreamSource {
            tracks: pal_tracks,
            neighbors: pal_nbrs,
        };
        let mut pal_engine =
            VramPlaybackEngine::new(&gpu, PlaybackConfig::from_pal(&pal_params)).expect("PAL engine");
        let pal_usage = pal_engine.vram_usage();
        println!(
            "VramPlaybackEngine PAL  VRAM: total={:.2} MiB (ring+pipe+ws={:.2} MiB, staging={:.2} MiB, upload_cache={:.2} MiB)",
            pal_usage.total_bytes as f64 / (1024.0 * 1024.0),
            (pal_usage.ring_and_pipeline_bytes + pal_usage.workspace_bytes) as f64 / (1024.0 * 1024.0),
            pal_usage.staging_bytes as f64 / (1024.0 * 1024.0),
            pal_usage.upload_cache_bytes as f64 / (1024.0 * 1024.0),
        );

        let pal_g0_seg = pal::consts::switch_time(1) - pal::consts::SEGMENT_WARM_RF as i64;
        let pal_cpu_ms = {
            let mut times = Vec::with_capacity(BENCH_RUNS.min(10));
            for iter in 0..(1 + BENCH_RUNS.min(10)) {
                let t0 = Instant::now();
                let mut rf_curr = vec![0.0f32; pal_n_trk];
                pal::head::render_pulses(
                    &pal_cpu_trans[1],
                    0.0,
                    &pal_cpu_ctls[1],
                    Some(&pal_cpu_lats[1][2]),
                    pal_params.heads[1].h0_samples(),
                    &mut rf_curr,
                );
                let mut rng = Rng::new(BENCH_SEED, STREAM_HEAD, 1);
                pal::head::head_front_end(&mut rf_curr, &pal_params.heads[1], &mut rng);
                let mut seg = Vec::with_capacity(pal_n_seg);
                let pre_start =
                    pal::consts::FIELD_RF + pal::consts::TRACK_MARGIN_RF - pal::consts::SEGMENT_WARM_RF;
                seg.extend_from_slice(&pal_cpu_tracks[0][pre_start..pre_start + pal::consts::SEGMENT_WARM_RF]);
                seg.extend_from_slice(
                    &rf_curr[pal::consts::TRACK_MARGIN_RF..pal::consts::TRACK_MARGIN_RF + pal::consts::FIELD_RF],
                );
                seg.extend_from_slice(
                    &pal_cpu_tracks[2]
                        [pal::consts::TRACK_MARGIN_RF..pal::consts::TRACK_MARGIN_RF + pal::consts::SEGMENT_WARM_RF],
                );
                let out = pal::electronics::process_segment(&seg, &pal_params.deck, pal_g0_seg);
                black_box(&out.luma);
                if iter >= 1 {
                    times.push(t0.elapsed().as_secs_f64() * 1.0e3);
                }
            }
            median_ms(times)
        };

        let mut pal_step: i64 = 0;
        let pal_ts_ms = bench_gpu(
            &gpu,
            &timer,
            |_| {},
            |enc| {
                pal_engine
                    .ensure_field_tracks(&gpu, enc, pal_step, &mut pal_source)
                    .expect("pal ensure");
                pal_engine
                    .encode_assemble_segment(enc, pal_step)
                    .expect("pal assemble");
                pal_engine
                    .encode_process_segment(&gpu, enc, pal_step)
                    .expect("pal process");
                pal_step += 1;
            },
        );
        print_row("VramPlayback PAL (1-enc TS)", pal_n_seg, pal_ts_ms, pal_cpu_ms);

        pal_engine.invalidate_ring();
        for wf in 0..WARMUP_RUNS {
            let out = pal_engine
                .process_field_sync(&gpu, wf as i64, &mut pal_source)
                .expect("pal warmup");
            black_box(out.luma.len());
        }
        let pal_base_f = WARMUP_RUNS as i64;
        let t_pal_pipe = Instant::now();
        let mut pal_slots = [
            pal_engine
                .submit_field(&gpu, pal_base_f, &mut pal_source)
                .expect("pal pipe0"),
            pal_engine
                .submit_field(&gpu, pal_base_f + 1, &mut pal_source)
                .expect("pal pipe1"),
        ];
        for i in 2..BENCH_RUNS {
            let oldest = i % 2;
            let done = pal_engine
                .collect_field(&gpu, pal_slots[oldest])
                .expect("pal collect");
            black_box(done.luma.len());
            pal_slots[oldest] = pal_engine
                .submit_field(&gpu, pal_base_f + i as i64, &mut pal_source)
                .expect("pal submit");
        }
        while let Some(done) = pal_engine.collect_oldest(&gpu).expect("pal drain") {
            black_box(done.luma.len());
        }
        let pal_pipe_ms = (t_pal_pipe.elapsed().as_secs_f64() * 1.0e3) / BENCH_RUNS as f64;
        print_row("VramPlayback PAL (pipe e2e)", pal_n_seg, pal_pipe_ms, pal_cpu_ms);
    }
}
