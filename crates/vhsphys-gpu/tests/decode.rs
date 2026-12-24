//! Parity and edge-case tests for GPU continuous-baseband decoding and composite separation.

mod common;

use std::sync::OnceLock;

use vhsphys_core::interference_params::{
    InterferenceParams, MainsParams, PhoneMode, PhoneParams, RadioMod, RadioParams,
};
use vhsphys_core::standard::ColourTv;
use vhsphys_core::{ntsc, pal};
use vhsphys_gpu::decode::{CompositeDecoder, DecodeConfig, DecodeKernel, DecodeWorkspace};
use vhsphys_gpu::{Gpu, GpuError, VideoStandard};

/// Maximum permitted pointwise deviation in IRE against `vhsphys_core`.
const MAX_ABS_IRE: f32 = 5.0e-4;

struct NtscFixture {
    decode: ntsc::decode::DecodeParams,
    segments: Vec<ntsc::pipeline::DebugField>,
}

struct PalFixture {
    decode: pal::decode::DecodeParams,
    segments: Vec<pal::pipeline::DebugField>,
}

fn synthetic_ntsc_frame() -> ntsc::video::Frame {
    let w = ntsc::consts::ACTIVE_W;
    let h = ntsc::consts::ACTIVE_H;
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            let bar = (x * 7) / w;
            let ramp = ((x * 255) / w) as u8;
            let stripe = if (x / 16 + y / 16) % 2 == 0 { 220u8 } else { 30u8 };
            let (r, g, b) = match bar {
                0 => (235, 235, 235),
                1 => (220, 200, 30),
                2 => (30, 210, 210),
                3 => (40, 210, 40),
                4 => (210, 40, 210),
                5 => (220, 40, 40),
                _ => (ramp, stripe, 255 - ramp),
            };
            rgb[idx] = r;
            rgb[idx + 1] = g;
            rgb[idx + 2] = b;
        }
    }
    ntsc::video::Frame { w, h, rgb }
}

fn synthetic_pal_frame() -> pal::video::Frame {
    let w = pal::consts::ACTIVE_W;
    let h = pal::consts::ACTIVE_H;
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let idx = (y * w + x) * 3;
            let bar = (x * 6) / w;
            let ramp = ((x * 255) / w) as u8;
            let modv = (((y * 13 + x * 5) & 0xff) / 3) as u8;
            let (r, g, b) = match bar {
                0 => (230, 230, 230),
                1 => (220, 210, 20),
                2 => (20, 210, 210),
                3 => (210, 30, 210),
                4 => (220, 35, 35),
                _ => (ramp, modv, 255 - ramp),
            };
            rgb[idx] = r;
            rgb[idx + 1] = g;
            rgb[idx + 2] = b;
        }
    }
    pal::video::Frame { w, h, rgb }
}

fn ntsc_fixture() -> &'static NtscFixture {
    static FIX: OnceLock<NtscFixture> = OnceLock::new();
    FIX.get_or_init(|| {
        let params = ntsc::pipeline::Params::default();
        let mut session = ntsc::pipeline::Session::with_start(params, 0);
        let f = synthetic_ntsc_frame();
        for _ in 0..4 {
            session.push(&f);
        }
        session.finish();
        let decode = session.params.decode.clone();
        let segments = (0..=4).map(|n| session.debug_field(n)).collect();
        NtscFixture { decode, segments }
    })
}

fn pal_fixture() -> &'static PalFixture {
    static FIX: OnceLock<PalFixture> = OnceLock::new();
    FIX.get_or_init(|| {
        let params = pal::pipeline::Params::default();
        let mut session = pal::pipeline::Session::with_start(params, 0);
        let f = synthetic_pal_frame();
        for _ in 0..4 {
            session.push(&f);
        }
        session.finish();
        let decode = session.params.decode.clone();
        let segments = (0..=4).map(|n| session.debug_field(n)).collect();
        PalFixture { decode, segments }
    })
}

fn ntsc_frame_buffers(frame_k: i64) -> (i64, Vec<f32>, Vec<f32>) {
    let fix = ntsc_fixture();
    let base = (2 * frame_k) as usize;
    let parts = [
        &fix.segments[base],
        &fix.segments[base + 1],
        &fix.segments[base + 2],
    ];
    let luma: Vec<f32> = parts.iter().flat_map(|s| s.luma.iter().copied()).collect();
    let cunder: Vec<f32> = parts.iter().flat_map(|s| s.cunder.iter().copied()).collect();
    (parts[0].bb_start, luma, cunder)
}

fn pal_frame_buffers(frame_k: i64) -> (i64, Vec<f32>, Vec<f32>) {
    let fix = pal_fixture();
    let base = (2 * frame_k) as usize;
    let parts = [
        &fix.segments[base],
        &fix.segments[base + 1],
        &fix.segments[base + 2],
    ];
    let luma: Vec<f32> = parts.iter().flat_map(|s| s.luma.iter().copied()).collect();
    let cunder: Vec<f32> = parts.iter().flat_map(|s| s.cunder.iter().copied()).collect();
    (parts[0].bb_start, luma, cunder)
}

fn to_ntsc_composite_decoder(d: CompositeDecoder) -> ntsc::composite::CompositeDecoder {
    match d {
        CompositeDecoder::Notch => ntsc::composite::CompositeDecoder::Notch,
        CompositeDecoder::Comb1h => ntsc::composite::CompositeDecoder::Comb1h,
        CompositeDecoder::Comb2h => ntsc::composite::CompositeDecoder::Comb2h,
    }
}

fn to_pal_composite_decoder(d: CompositeDecoder) -> pal::composite::CompositeDecoder {
    match d {
        CompositeDecoder::Notch => pal::composite::CompositeDecoder::Notch,
        CompositeDecoder::Comb1h => pal::composite::CompositeDecoder::Comb1h,
        CompositeDecoder::Comb2h => pal::composite::CompositeDecoder::Comb2h,
    }
}

fn assert_ntsc_parity(
    gpu: &Gpu,
    label: &str,
    frame_k: i64,
    view: &ntsc::decode::StreamView<'_>,
    p: &ntsc::decode::DecodeParams,
    comp: &ntsc::composite::CompositeParams,
    itf: &InterferenceParams,
) {
    let cpu = ntsc::decode::decode_baseband(frame_k, view, p, comp, itf);
    let cfg = DecodeConfig::from_ntsc(p, comp, itf);
    let kernel = DecodeKernel::new(gpu, cfg).expect("build NTSC DecodeKernel");
    let gpu_bb = kernel
        .run_ntsc(gpu, frame_k, view)
        .expect("run NTSC DecodeKernel");

    let ey = common::max_abs_error(&gpu_bb.y, &cpu.y);
    let ecu = common::max_abs_error(&gpu_bb.cu, &cpu.cu);
    let ecv = common::max_abs_error(&gpu_bb.cv, &cpu.cv);
    println!("{label}: max abs err y={ey:.3e}, cu={ecu:.3e}, cv={ecv:.3e} IRE");
    assert!(
        ey <= MAX_ABS_IRE && ecu <= MAX_ABS_IRE && ecv <= MAX_ABS_IRE,
        "{label}: error exceeded {MAX_ABS_IRE} IRE (y={ey:.3e}, cu={ecu:.3e}, cv={ecv:.3e})"
    );
}

fn assert_pal_parity(
    gpu: &Gpu,
    label: &str,
    frame_k: i64,
    view: &pal::decode::StreamView<'_>,
    p: &pal::decode::DecodeParams,
    comp: &pal::composite::CompositeParams,
    itf: &InterferenceParams,
) {
    let cpu = pal::decode::decode_baseband(frame_k, view, p, comp, itf);
    let cfg = DecodeConfig::from_pal(p, comp, itf);
    let kernel = DecodeKernel::new(gpu, cfg).expect("build PAL DecodeKernel");
    let gpu_bb = kernel
        .run_pal(gpu, frame_k, view)
        .expect("run PAL DecodeKernel");

    let ey = common::max_abs_error(&gpu_bb.y, &cpu.y);
    let ecu = common::max_abs_error(&gpu_bb.cu, &cpu.cu);
    let ecv = common::max_abs_error(&gpu_bb.cv, &cpu.cv);
    println!("{label}: max abs err y={ey:.3e}, cu={ecu:.3e}, cv={ecv:.3e} IRE");
    assert!(
        ey <= MAX_ABS_IRE && ecu <= MAX_ABS_IRE && ecv <= MAX_ABS_IRE,
        "{label}: error exceeded {MAX_ABS_IRE} IRE (y={ey:.3e}, cu={ecu:.3e}, cv={ecv:.3e})"
    );
}

#[test]
fn clean_ntsc_and_pal_parity() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let ntsc_p = &ntsc_fixture().decode;
    let ntsc_comp = ntsc::composite::CompositeParams::default();
    let itf = InterferenceParams::default();
    for frame_k in [0i64, 1i64] {
        let (bb0, luma, cunder) = ntsc_frame_buffers(frame_k);
        let view = ntsc::decode::StreamView {
            bb0,
            luma: &luma,
            cunder: &cunder,
        };
        assert_ntsc_parity(
            &gpu,
            &format!("clean_ntsc_frame_{frame_k}"),
            frame_k,
            &view,
            ntsc_p,
            &ntsc_comp,
            &itf,
        );
    }

    // Exercise large frame index (k = 1000, divisible by 8 to keep carrier rotation aligned).
    let (bb0, luma, cunder) = ntsc_frame_buffers(0);
    let shift_k = 1000i64;
    let shift_bb0 = bb0 + shift_k * ntsc::consts::FRAME_BB as i64;
    let ntsc_shift_view = ntsc::decode::StreamView {
        bb0: shift_bb0,
        luma: &luma,
        cunder: &cunder,
    };
    assert_ntsc_parity(
        &gpu,
        "clean_ntsc_frame_1000",
        shift_k,
        &ntsc_shift_view,
        ntsc_p,
        &ntsc_comp,
        &itf,
    );

    let pal_p = &pal_fixture().decode;
    let pal_comp = pal::composite::CompositeParams::default();
    for frame_k in [0i64, 1i64] {
        let (bb0, luma, cunder) = pal_frame_buffers(frame_k);
        let view = pal::decode::StreamView {
            bb0,
            luma: &luma,
            cunder: &cunder,
        };
        assert_pal_parity(
            &gpu,
            &format!("clean_pal_frame_{frame_k}"),
            frame_k,
            &view,
            pal_p,
            &pal_comp,
            &itf,
        );
    }

    let (bb0, luma, cunder) = pal_frame_buffers(0);
    let shift_bb0 = bb0 + shift_k * pal::consts::FRAME_BB as i64;
    let pal_shift_view = pal::decode::StreamView {
        bb0: shift_bb0,
        luma: &luma,
        cunder: &cunder,
    };
    assert_pal_parity(
        &gpu,
        "clean_pal_frame_1000",
        shift_k,
        &pal_shift_view,
        pal_p,
        &pal_comp,
        &itf,
    );
}

#[test]
fn chroma_lock_modes_tv_phase_and_simple_pal() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let itf = InterferenceParams::default();

    // NTSC: first-order APC + second-order PLL + non-zero TV phase + clamp toggle
    let (bb0, luma, cunder) = ntsc_frame_buffers(0);
    let ntsc_view = ntsc::decode::StreamView {
        bb0,
        luma: &luma,
        cunder: &cunder,
    };
    let ntsc_comp = ntsc::composite::CompositeParams::default();
    for &chroma_pll in &[false, true] {
        for &clamp in &[true, false] {
            let mut p = ntsc_fixture().decode.clone();
            p.chroma_pll = chroma_pll;
            p.pll_omega_n = 0.08;
            p.pll_zeta = 0.707;
            p.tv_phase_deg = if chroma_pll { -23.5 } else { 27.5 };
            p.clamp = clamp;
            assert_ntsc_parity(
                &gpu,
                &format!("ntsc_lock_pll_{chroma_pll}_clamp_{clamp}"),
                0,
                &ntsc_view,
                &p,
                &ntsc_comp,
                &itf,
            );
        }
    }

    // PAL: APC vs PLL, simple PAL (delay_line=false) vs delay line, and non-zero TV phase
    let (bb0, luma, cunder) = pal_frame_buffers(0);
    let pal_view = pal::decode::StreamView {
        bb0,
        luma: &luma,
        cunder: &cunder,
    };
    let pal_comp = pal::composite::CompositeParams::default();
    for &chroma_pll in &[false, true] {
        for &delay_line in &[true, false] {
            let mut p = pal_fixture().decode.clone();
            p.chroma_pll = chroma_pll;
            p.delay_line = delay_line;
            p.tv_phase_deg = -19.0;
            assert_pal_parity(
                &gpu,
                &format!("pal_lock_pll_{chroma_pll}_delay_{delay_line}"),
                0,
                &pal_view,
                &p,
                &pal_comp,
                &itf,
            );
        }
    }
}

#[test]
fn weak_burst_triggers_color_killer() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let itf = InterferenceParams::default();

    // NTSC weak burst (both APC and freewheeling PLL)
    let (bb0, luma, cunder) = ntsc_frame_buffers(0);
    let weak_cunder: Vec<f32> = cunder.iter().map(|&v| v * 0.05).collect();
    let weak_view = ntsc::decode::StreamView {
        bb0,
        luma: &luma,
        cunder: &weak_cunder,
    };
    let ntsc_comp = ntsc::composite::CompositeParams::default();
    for &chroma_pll in &[false, true] {
        let mut p = ntsc_fixture().decode.clone();
        p.chroma_pll = chroma_pll;
        assert_ntsc_parity(
            &gpu,
            &format!("ntsc_killer_pll_{chroma_pll}"),
            0,
            &weak_view,
            &p,
            &ntsc_comp,
            &itf,
        );

        let kernel =
            DecodeKernel::new(&gpu, DecodeConfig::from_ntsc(&p, &ntsc_comp, &itf)).unwrap();
        let out = kernel.run_ntsc(&gpu, 0, &weak_view).unwrap();
        for &line_base_first in &ntsc::consts::FIELD_FIRST_LINE {
            for j in 0..ntsc::consts::FIELD_ACTIVE_LINES {
                let row = (line_base_first + j) * ntsc::consts::BB_PER_LINE
                    + ntsc::consts::ACTIVE_START;
                for x in 0..ntsc::consts::ACTIVE_W {
                    assert_eq!(out.cu[row + x], 0.0, "active cu must be killed");
                    assert_eq!(out.cv[row + x], 0.0, "active cv must be killed");
                }
            }
        }
    }

    // PAL weak burst + threshold-raising killer test
    let (bb0, luma, cunder) = pal_frame_buffers(0);
    let weak_pal_cunder: Vec<f32> = cunder.iter().map(|&v| v * 0.05).collect();
    let weak_pal_view = pal::decode::StreamView {
        bb0,
        luma: &luma,
        cunder: &weak_pal_cunder,
    };
    let pal_view = pal::decode::StreamView {
        bb0,
        luma: &luma,
        cunder: &cunder,
    };
    let pal_comp = pal::composite::CompositeParams::default();
    let p = &pal_fixture().decode;
    assert_pal_parity(
        &gpu,
        "pal_killer",
        0,
        &weak_pal_view,
        p,
        &pal_comp,
        &itf,
    );

    let mut high_thresh_p = p.clone();
    high_thresh_p.kill_threshold = 2.0;
    assert_pal_parity(
        &gpu,
        "pal_high_kill_threshold",
        0,
        &pal_view,
        &high_thresh_p,
        &pal_comp,
        &itf,
    );
}

#[test]
fn comb_and_pal60_modes() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let itf = InterferenceParams::default();

    // NTSC deck comb on/off + PAL-60 (525-line tape decoded into a PAL television)
    let (bb0, luma, cunder) = ntsc_frame_buffers(0);
    let ntsc_view = ntsc::decode::StreamView {
        bb0,
        luma: &luma,
        cunder: &cunder,
    };
    let ntsc_comp = ntsc::composite::CompositeParams::default();
    for &comb in &[false, true] {
        let mut p_ntsc = ntsc_fixture().decode.clone();
        p_ntsc.comb = comb;
        assert_ntsc_parity(
            &gpu,
            &format!("ntsc_comb_{comb}"),
            0,
            &ntsc_view,
            &p_ntsc,
            &ntsc_comp,
            &itf,
        );

        for &delay_line in &[true, false] {
            let mut p_pal60 = p_ntsc.clone();
            p_pal60.tv = ColourTv::Pal;
            p_pal60.delay_line = delay_line;
            p_pal60.tv_phase_deg = 15.0;
            assert_ntsc_parity(
                &gpu,
                &format!("pal60_comb_{comb}_delay_{delay_line}"),
                0,
                &ntsc_view,
                &p_pal60,
                &ntsc_comp,
                &itf,
            );
        }
    }

    // PAL deck comb on/off
    let (bb0, luma, cunder) = pal_frame_buffers(0);
    let pal_view = pal::decode::StreamView {
        bb0,
        luma: &luma,
        cunder: &cunder,
    };
    let pal_comp = pal::composite::CompositeParams::default();
    for &comb in &[false, true] {
        let mut p = pal_fixture().decode.clone();
        p.comb = comb;
        assert_pal_parity(
            &gpu,
            &format!("pal_comb_{comb}"),
            0,
            &pal_view,
            &p,
            &pal_comp,
            &itf,
        );
    }
}

#[test]
fn composite_roundtrip_all_decoders() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };
    let itf = InterferenceParams::default();
    let decoders = [
        CompositeDecoder::Notch,
        CompositeDecoder::Comb1h,
        CompositeDecoder::Comb2h,
    ];

    let (ntsc_bb0, ntsc_luma, ntsc_cunder) = ntsc_frame_buffers(1);
    let ntsc_view = ntsc::decode::StreamView {
        bb0: ntsc_bb0,
        luma: &ntsc_luma,
        cunder: &ntsc_cunder,
    };
    let (pal_bb0, pal_luma, pal_cunder) = pal_frame_buffers(1);
    let pal_view = pal::decode::StreamView {
        bb0: pal_bb0,
        luma: &pal_luma,
        cunder: &pal_cunder,
    };

    for decoder in decoders {
        // NTSC composite
        let comp_ntsc = ntsc::composite::CompositeParams {
            enabled: true,
            decoder: to_ntsc_composite_decoder(decoder),
        };
        assert_ntsc_parity(
            &gpu,
            &format!("ntsc_composite_{decoder:?}"),
            1,
            &ntsc_view,
            &ntsc_fixture().decode,
            &comp_ntsc,
            &itf,
        );

        // PAL-60 composite
        let mut p_pal60 = ntsc_fixture().decode.clone();
        p_pal60.tv = ColourTv::Pal;
        assert_ntsc_parity(
            &gpu,
            &format!("pal60_composite_{decoder:?}"),
            1,
            &ntsc_view,
            &p_pal60,
            &comp_ntsc,
            &itf,
        );

        // PAL composite
        let comp_pal = pal::composite::CompositeParams {
            enabled: true,
            decoder: to_pal_composite_decoder(decoder),
        };
        assert_pal_parity(
            &gpu,
            &format!("pal_composite_{decoder:?}"),
            1,
            &pal_view,
            &pal_fixture().decode,
            &comp_pal,
            &itf,
        );
    }
}

#[test]
fn video_stage_interference_parity() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let (ntsc_bb0, ntsc_luma, ntsc_cunder) = ntsc_frame_buffers(0);
    let ntsc_view = ntsc::decode::StreamView {
        bb0: ntsc_bb0,
        luma: &ntsc_luma,
        cunder: &ntsc_cunder,
    };
    let (pal_bb0, pal_luma, pal_cunder) = pal_frame_buffers(0);
    let pal_view = pal::decode::StreamView {
        bb0: pal_bb0,
        luma: &pal_luma,
        cunder: &pal_cunder,
    };
    let ntsc_comp = ntsc::composite::CompositeParams::default();
    let pal_comp = pal::composite::CompositeParams::default();

    for mode in [PhoneMode::Gsm, PhoneMode::Gprs, PhoneMode::Lte] {
        let itf = InterferenceParams {
            seed: 42,
            approach_s: if mode == PhoneMode::Gsm { 2.0 } else { 0.0 },
            phone: PhoneParams {
                mode,
                distance_m: 0.25,
                peak_power_w: 2.0,
                ..PhoneParams::default()
            },
            radio: RadioParams {
                modulation: RadioMod::Am,
                field_vpm: 3.5,
                depth: 0.8,
                ..RadioParams::default()
            },
            mains: MainsParams {
                ground_loop_mv: 150.0,
                phase: 0.9,
                dimmer_angle_deg: 70.0,
                ..MainsParams::default()
            },
            ..InterferenceParams::default()
        };
        assert!(itf.video_on(), "expected video_on() for {mode:?}");

        assert_ntsc_parity(
            &gpu,
            &format!("ntsc_interference_{mode:?}"),
            0,
            &ntsc_view,
            &ntsc_fixture().decode,
            &ntsc_comp,
            &itf,
        );

        assert_pal_parity(
            &gpu,
            &format!("pal_interference_{mode:?}"),
            0,
            &pal_view,
            &pal_fixture().decode,
            &pal_comp,
            &itf,
        );
    }

    // Verify large frame index time-anchoring under video interference.
    let itf = InterferenceParams {
        approach_s: 100.0,
        phone: PhoneParams {
            mode: PhoneMode::Gsm,
            ..PhoneParams::default()
        },
        radio: RadioParams {
            modulation: RadioMod::Am,
            field_vpm: 2.5,
            ..RadioParams::default()
        },
        mains: MainsParams {
            ground_loop_mv: 120.0,
            dimmer_angle_deg: 55.0,
            ..MainsParams::default()
        },
        ..InterferenceParams::default()
    };
    let shift_k = 1000i64;
    let shift_view = ntsc::decode::StreamView {
        bb0: ntsc_bb0 + shift_k * ntsc::consts::FRAME_BB as i64,
        luma: &ntsc_luma,
        cunder: &ntsc_cunder,
    };
    assert_ntsc_parity(
        &gpu,
        "ntsc_interference_frame_1000",
        shift_k,
        &shift_view,
        &ntsc_fixture().decode,
        &ntsc_comp,
        &itf,
    );
}

#[test]
fn workspace_reuse_and_input_validation() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    // Reuse one DecodeWorkspace across frame 0 and frame 1 using STORAGE-only output buffers.
    let comp = ntsc::composite::CompositeParams {
        enabled: true,
        decoder: ntsc::composite::CompositeDecoder::Comb2h,
    };
    let itf = InterferenceParams::default();
    let cfg = DecodeConfig::from_ntsc(&ntsc_fixture().decode, &comp, &itf);
    let kernel = DecodeKernel::new(&gpu, cfg).expect("build DecodeKernel");
    assert_eq!(kernel.config().standard, VideoStandard::Ntsc);

    let ws = DecodeWorkspace::new(&gpu, VideoStandard::Ntsc).expect("alloc DecodeWorkspace");
    assert_eq!(ws.standard(), VideoStandard::Ntsc);

    let out_bytes = (ntsc::consts::FRAME_BB * std::mem::size_of::<f32>()) as u64;
    let make_storage_out = |label: &str| {
        gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    };
    let out_y = make_storage_out("ws_out_y");
    let out_cu = make_storage_out("ws_out_cu");
    let out_cv = make_storage_out("ws_out_cv");

    for frame_k in [0i64, 1i64] {
        let (bb0, luma, cunder) = ntsc_frame_buffers(frame_k);
        let luma_buf = gpu.upload_f32(&luma, "ws_luma");
        let cunder_buf = gpu.upload_f32(&cunder, "ws_cunder");

        let mut encoder = gpu
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ws_decode"),
            });
        kernel
            .encode_with_workspace(
                &gpu,
                &mut encoder,
                &ws,
                &luma_buf,
                &cunder_buf,
                luma.len(),
                bb0,
                frame_k,
                &out_y,
                &out_cu,
                &out_cv,
            )
            .expect("encode_with_workspace");
        gpu.queue().submit(Some(encoder.finish()));

        let gy = gpu.download_f32(&out_y, ntsc::consts::FRAME_BB);
        let gcu = gpu.download_f32(&out_cu, ntsc::consts::FRAME_BB);
        let gcv = gpu.download_f32(&out_cv, ntsc::consts::FRAME_BB);

        let view = ntsc::decode::StreamView {
            bb0,
            luma: &luma,
            cunder: &cunder,
        };
        let cpu =
            ntsc::decode::decode_baseband(frame_k, &view, &ntsc_fixture().decode, &comp, &itf);
        assert!(common::max_abs_error(&gy, &cpu.y) <= MAX_ABS_IRE);
        assert!(common::max_abs_error(&gcu, &cpu.cu) <= MAX_ABS_IRE);
        assert!(common::max_abs_error(&gcv, &cpu.cv) <= MAX_ABS_IRE);
    }

    // Standard mismatch: PAL StreamView passed to NTSC kernel.
    let (pal_bb0, pal_luma, pal_cunder) = pal_frame_buffers(0);
    let pal_view = pal::decode::StreamView {
        bb0: pal_bb0,
        luma: &pal_luma,
        cunder: &pal_cunder,
    };
    assert!(matches!(
        kernel.run_pal(&gpu, 0, &pal_view),
        Err(GpuError::InvalidInput(_))
    ));

    // Stream bounds check (insufficient lead-in before cs - 2000).
    let (bb0, luma, cunder) = ntsc_frame_buffers(0);
    let cs = 20 * ntsc::consts::BB_PER_LINE as i64;
    let bad_view = ntsc::decode::StreamView {
        bb0: cs - 1999,
        luma: &luma,
        cunder: &cunder,
    };
    assert!(matches!(
        kernel.run_ntsc(&gpu, 0, &bad_view),
        Err(GpuError::InvalidInput(_))
    ));

    // Stream length mismatch.
    let mismatch_view = ntsc::decode::StreamView {
        bb0,
        luma: &luma,
        cunder: &cunder[..cunder.len() - 1],
    };
    assert!(matches!(
        kernel.run_ntsc(&gpu, 0, &mismatch_view),
        Err(GpuError::InvalidInput(_))
    ));

    // Workspace standard mismatch + aliased output buffers.
    let pal_ws = DecodeWorkspace::new(&gpu, VideoStandard::Pal).unwrap();
    let luma_buf = gpu.upload_f32(&luma, "err_luma");
    let cunder_buf = gpu.upload_f32(&cunder, "err_cunder");
    let mut encoder = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("err_enc"),
        });
    assert!(matches!(
        kernel.encode_with_workspace(
            &gpu,
            &mut encoder,
            &pal_ws,
            &luma_buf,
            &cunder_buf,
            luma.len(),
            bb0,
            0,
            &out_y,
            &out_cu,
            &out_cv,
        ),
        Err(GpuError::InvalidInput(_))
    ));
    assert!(matches!(
        kernel.encode_with_workspace(
            &gpu,
            &mut encoder,
            &ws,
            &luma_buf,
            &cunder_buf,
            luma.len(),
            bb0,
            0,
            &out_y,
            &out_y,
            &out_cv,
        ),
        Err(GpuError::InvalidInput(_))
    ));

    // Invalid config parameters.
    let bad_cfg = DecodeConfig {
        chroma_lpf_hz: 0.0,
        ..DecodeConfig::default_for(VideoStandard::Ntsc)
    };
    assert!(matches!(
        DecodeKernel::new(&gpu, bad_cfg),
        Err(GpuError::InvalidInput(_))
    ));

    let nan_cfg = DecodeConfig {
        tv_phase_deg: f64::NAN,
        ..DecodeConfig::default_for(VideoStandard::Pal)
    };
    assert!(matches!(
        DecodeKernel::new(&gpu, nan_cfg),
        Err(GpuError::InvalidInput(_))
    ));
}
