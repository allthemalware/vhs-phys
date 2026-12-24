//! End-to-end Phase 2 single-encoder GPU pipeline integration and core parity tests.

#![forbid(unsafe_code)]

mod common;

use std::collections::HashMap;
use std::f64::consts::{PI, SQRT_2};
use std::sync::mpsc;

use vhsphys_core::dsp::kaiser_lowpass;
use vhsphys_core::ntsc::consts::{
    self as ntsc_consts, AZIMUTH_DEG as NTSC_AZIMUTH_DEG, FIELD_BB as NTSC_FIELD_BB,
    FIELD_RF as NTSC_FIELD_RF, FS_BB as NTSC_FS_BB, FS_RF as NTSC_FS_RF,
    F_SYNC_TIP as NTSC_F_SYNC_TIP, HZ_PER_IRE as NTSC_HZ_PER_IRE, OS as NTSC_OS,
    PRE_EMPH_RATIO as NTSC_PRE_EMPH_RATIO, PRE_EMPH_TAU as NTSC_PRE_EMPH_TAU,
    RF_PER_LINE as NTSC_RF_PER_LINE, SEGMENT_WARM_RF as NTSC_SEGMENT_WARM_RF,
    SYNC_IRE as NTSC_SYNC_IRE, TRACK_MARGIN_RF as NTSC_TRACK_MARGIN_RF,
    UM_PER_SAMPLE as NTSC_UM_PER_SAMPLE,
};
use vhsphys_core::ntsc::electronics::{
    process_segment as ntsc_process_segment, DeckParams as NtcsDeckParams,
    SupplyParams as NtcsSupplyParams, DEMOD_DELAY_NOMINAL as NTSC_DEMOD_DELAY_NOMINAL,
};
use vhsphys_core::ntsc::format::TapeSpeed;
use vhsphys_core::ntsc::head::{Controls, HeadParams as NtcsHeadParams, STRIDE};
use vhsphys_core::ntsc::mech::{Mech, MechParams};
use vhsphys_core::ntsc::record::{record_track, RecordParams, Transition, VideoSource};
use vhsphys_core::ntsc::tape::{Tape, TapeParams};
use vhsphys_core::ntsc::tracking::{lateral_weights, TrackingParams};
use vhsphys_core::pal::consts::{
    FIELD_BB as PAL_FIELD_BB, FIELD_RF as PAL_FIELD_RF, FS_BB as PAL_FS_BB, FS_RF as PAL_FS_RF,
    F_SYNC_TIP as PAL_F_SYNC_TIP, HZ_PER_IRE as PAL_HZ_PER_IRE, OS as PAL_OS,
    PRE_EMPH_RATIO as PAL_PRE_EMPH_RATIO, PRE_EMPH_TAU as PAL_PRE_EMPH_TAU,
    RF_PER_LINE as PAL_RF_PER_LINE, SEGMENT_WARM_RF as PAL_SEGMENT_WARM_RF,
    SYNC_IRE as PAL_SYNC_IRE,
};
use vhsphys_core::pal::electronics::{
    process_segment as pal_process_segment, DeckParams as PalDeckParams,
    SupplyParams as PalSupplyParams, DEMOD_DELAY_NOMINAL as PAL_DEMOD_DELAY_NOMINAL,
};
use vhsphys_gpu::{
    agc_doc::{AgcKernel, AgcParams, AgcWorkspace, DocKernel, DocParams, DocWorkspace},
    azimuth_window,
    boxcar::{Boxcar, BoxcarWorkspace},
    context::Gpu,
    deck_ops::{
        contour_delay_samples, contour_fade_len, contour_is_active, storage_u32 as deck_storage_u32,
        DeckOps, HeadNoiseParams, NoiseKey, ProdToIreParams, ReduceOp, SupplyDisturbanceParams,
    },
    discriminator::Discriminator,
    fir::Fir,
    iir::{butter_hp, butter_lp, BiquadCoeffs, IirCascade, IirWorkspace, Initial},
    pulse::{PulseControls, PulseParams, PulseRenderer},
};

/// Minimum AGC gain matching `vhsphys_core::electronics`.
const AGC_MIN_GAIN: f64 = 0.25;
/// Kaiser stopband attenuation used for the baseband luma low-pass filter, dB.
const LUMA_KAISER_ATTEN_DB: f64 = 55.0;
/// Number of 32-bit slots allocated in `DeckOps` shared scalar statistics buffer.
const STAT_BUF_LEN: usize = 16;
const STAT_RMS_RF: usize = 0;
const STAT_Y0: usize = 1;
const STAT_MID: usize = 2;
const STAT_DOC_FRAC: usize = 3;

/// Low-band pole-face contour filter configuration matching `vhsphys_core::head`.
const CONTOUR_ORDER: usize = 2;
const CONTOUR_CORNER_HZ: f64 = 1.2e6;
/// Media AM envelope noise low-pass cutoff, Hz.
const AM_LPF_HZ: f64 = 0.5e6;
/// Lateral weight threshold below which neighbor tracks are skipped.
const LATERAL_ACTIVE_THRESHOLD: f32 = 0.003;
/// RNG stream selector matching `vhsphys_core::pipeline::STREAM_HEAD`.
const STREAM_HEAD: u64 = 1;

/// Non-default EQ peaks exercised in NTSC and PAL parity tests.
const NTSC_EQ_PEAKS: &[(f64, f64, f64)] = &[(2.5e6, 1.4, 2.5), (4.2e6, 2.0, -1.5)];
const PAL_EQ_PEAKS: &[(f64, f64, f64)] = &[(2.8e6, 1.5, 2.2), (4.6e6, 2.1, -1.8)];

/// Non-zero global RF sample offsets and DC offsets for supply disturbance coverage.
const NTSC_TEST_TRACK: i64 = 3;
const PAL_TEST_G0: i64 = 2_570_295;
const NTSC_DC_ERROR_IRE: f64 = -3.75;
const PAL_DC_ERROR_IRE: f64 = 4.25;

/// Synthetic RF test-carrier synthesis parameters (modulated sync + bars + colour-under + void).
const SYNTH_FM_AMP: f32 = 0.85;
const SYNTH_CU_AMP: f32 = 0.14;
const CUNDER_CYCLES_PER_LINE: f64 = 40.0;
const DROPOUT_LINE: usize = 120;
const DROPOUT_START_IN_LINE: usize = 700;
const DROPOUT_FLAT_RF: usize = 380;
const DROPOUT_RAMP_RF: usize = 36;
const DROPOUT_FLOOR_GAIN: f32 = 0.02;

/// End-to-end NTSC SP test geometry (tracks 0, 1, 2 -> segment 1).
const E2E_TRACK_N: i64 = 1;
const E2E_RF_SEED: u64 = 0x5648_535F_5048_3233;
const E2E_VOID_LINE: usize = 110;
const E2E_VOID_START_IN_LINE: usize = 450;
const E2E_VOID_LEN_RF: usize = 700;
const E2E_LUMA_SYNC_IRE: f32 = -40.0;
const E2E_LUMA_BLACK_IRE: f32 = 7.5;
const E2E_LUMA_WHITE_IRE: f32 = 95.0;
const E2E_CHROMA_BAR_Y_IRE: f32 = 65.0;
const E2E_CHROMA_BAR_U_IRE: f32 = 25.0;
const E2E_CHROMA_BAR_V_IRE: f32 = -15.0;
const E2E_BURST_U_IRE: f32 = -20.0;

/// Parity tolerances for `process_segment` GPU vs CPU.
const SCALAR_ABS_TOL: f32 = 1.0e-5;
const DOC_FRAC_TOL: f32 = 1.0e-6;
const CUNDER_REL_TOL: f32 = 1.0e-4;
const LUMA_REL_TOL: f32 = 5.0e-5;
const LUMA_STEADY_IRE_TOL: f32 = 5.0e-3;
const MIN_E2E_CARRIER_LEVEL: f32 = 0.15;
const MIN_E2E_CUNDER_RMS: f32 = 0.005;
const MIN_E2E_CUNDER_TONE_RATIO: f32 = 3.0;
const SYNC_WHITE_TOL_IRE: f32 = 8.0;

/// Format-agnostic description of the `process_segment` electronics stage.
struct SegmentSpec {
    os: usize,
    rf_per_line: usize,
    field_rf: usize,
    field_bb: usize,
    warm_rf: usize,
    n_seg: usize,
    fs_rf: f64,
    fs_bb: f64,
    fm_gain: f64,
    r_sync0: f64,
    limiter_threshold: f32,
    demod_delay: f64,
    eq_peaks: Vec<(f64, f64, f64)>,
    agc: AgcParams,
    doc: DocParams,
    chroma_lpf_hz: f64,
    fm_hpf_hz: f64,
    demod_lpf_order: usize,
    demod_lpf_hz: f64,
    deemph_tau: f64,
    deemph_ratio: f64,
    coupling_hpf_hz: f64,
    luma_lpf_hz: f64,
    luma_lpf_transition_hz: f64,
    sharp_freq: f64,
    sharp_q: f64,
    sharp_db: f64,
    prod_to_ire: ProdToIreParams,
    supply: SupplyDisturbanceParams,
}

impl SegmentSpec {
    fn from_ntsc(p: &NtcsDeckParams, g0: i64) -> Self {
        let warm_rf = NTSC_SEGMENT_WARM_RF;
        let n_seg = NTSC_FIELD_RF + 2 * warm_rf;
        let f_blank = NTSC_F_SYNC_TIP - f64::from(NTSC_SYNC_IRE) * NTSC_HZ_PER_IRE;
        let r_sync0 =
            ((1.0 - 4.0 * f_blank * NTSC_DEMOD_DELAY_NOMINAL / NTSC_FS_RF) as f32) as f64;
        Self {
            os: NTSC_OS,
            rf_per_line: NTSC_RF_PER_LINE,
            field_rf: NTSC_FIELD_RF,
            field_bb: NTSC_FIELD_BB,
            warm_rf,
            n_seg,
            fs_rf: NTSC_FS_RF,
            fs_bb: NTSC_FS_BB,
            fm_gain: p.fm_gain,
            r_sync0,
            limiter_threshold: p.limiter_threshold as f32,
            demod_delay: p.demod_delay,
            eq_peaks: p.eq_peaks.clone(),
            agc: AgcParams::from_deck(p, NTSC_FS_RF),
            doc: DocParams::from_deck(p, NTSC_FS_RF, NTSC_RF_PER_LINE),
            chroma_lpf_hz: p.chroma_lpf_hz,
            fm_hpf_hz: p.fm_hpf_hz,
            demod_lpf_order: p.demod_lpf_order,
            demod_lpf_hz: p.demod_lpf_hz,
            deemph_tau: NTSC_PRE_EMPH_TAU * p.deemph_tau_scale,
            deemph_ratio: NTSC_PRE_EMPH_RATIO * p.deemph_ratio_scale,
            coupling_hpf_hz: p.coupling_hpf_hz,
            luma_lpf_hz: p.luma_lpf_hz,
            luma_lpf_transition_hz: p.luma_lpf_transition_hz,
            sharp_freq: p.sharp_freq,
            sharp_q: p.sharp_q,
            sharp_db: p.sharp_db,
            prod_to_ire: ProdToIreParams::ntsc(),
            supply: SupplyDisturbanceParams::from_ntsc_supply(&p.supply, p.dc_error_ire, g0)
                .expect("NTSC supply params"),
        }
    }

    fn from_pal(p: &PalDeckParams, g0: i64) -> Self {
        let warm_rf = PAL_SEGMENT_WARM_RF;
        let n_seg = PAL_FIELD_RF + 2 * warm_rf;
        let f_blank = PAL_F_SYNC_TIP - f64::from(PAL_SYNC_IRE) * PAL_HZ_PER_IRE;
        let r_sync0 = ((1.0 - 4.0 * f_blank * PAL_DEMOD_DELAY_NOMINAL / PAL_FS_RF) as f32) as f64;
        let reference = if p.agc_enabled { p.agc_target } else { 1.0 };
        Self {
            os: PAL_OS,
            rf_per_line: PAL_RF_PER_LINE,
            field_rf: PAL_FIELD_RF,
            field_bb: PAL_FIELD_BB,
            warm_rf,
            n_seg,
            fs_rf: PAL_FS_RF,
            fs_bb: PAL_FS_BB,
            fm_gain: p.fm_gain,
            r_sync0,
            limiter_threshold: p.limiter_threshold as f32,
            demod_delay: p.demod_delay,
            eq_peaks: p.eq_peaks.clone(),
            agc: AgcParams {
                fm_gain: p.fm_gain,
                agc_ms: p.agc_ms,
                reference,
                max_gain: p.agc_max_gain,
                min_gain: AGC_MIN_GAIN,
                fs_rf: PAL_FS_RF,
                enabled: p.agc_enabled,
            },
            doc: DocParams {
                reference,
                trip: p.doc_trip,
                release: p.doc_release,
                recirculation: p.doc_recirculation,
                fs_rf: PAL_FS_RF,
                line_len: PAL_RF_PER_LINE,
                enabled: p.doc_enabled,
            },
            chroma_lpf_hz: p.chroma_lpf_hz,
            fm_hpf_hz: p.fm_hpf_hz,
            demod_lpf_order: p.demod_lpf_order,
            demod_lpf_hz: p.demod_lpf_hz,
            deemph_tau: PAL_PRE_EMPH_TAU * p.deemph_tau_scale,
            deemph_ratio: PAL_PRE_EMPH_RATIO * p.deemph_ratio_scale,
            coupling_hpf_hz: p.coupling_hpf_hz,
            luma_lpf_hz: p.luma_lpf_hz,
            luma_lpf_transition_hz: p.luma_lpf_transition_hz,
            sharp_freq: p.sharp_freq,
            sharp_q: p.sharp_q,
            sharp_db: p.sharp_db,
            prod_to_ire: ProdToIreParams::pal(),
            supply: SupplyDisturbanceParams::from_pal_supply(&p.supply, p.dc_error_ire, g0)
                .expect("PAL supply params"),
        }
    }

    fn n_bb(&self) -> usize {
        self.n_seg / self.os
    }

    fn active_bb_start(&self) -> usize {
        self.warm_rf / self.os
    }
}

/// Precompiled GPU pipelines and device-resident scratch buffers for `process_segment`.
struct SegmentGpu {
    spec: SegmentSpec,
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
    cu_rf_lpf: IirCascade,
    ops: DeckOps,
    iir_ws_rf: IirWorkspace,
    iir_ws_bb: IirWorkspace,
    agc_ws: AgcWorkspace,
    doc_ws: DocWorkspace,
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
}

struct GpuSegmentResult {
    bb_luma: Vec<f32>,
    bb_cunder: Vec<f32>,
    bb_dropout: Vec<u32>,
    carrier_level: f32,
    doc_fraction: f32,
}

impl SegmentGpu {
    fn new(gpu: &Gpu, spec: SegmentSpec) -> Self {
        let eq_secs: Vec<BiquadCoeffs> = spec
            .eq_peaks
            .iter()
            .map(|&(fc, q, g)| BiquadCoeffs::peaking(fc, q, g, spec.fs_rf))
            .collect();
        let eq = IirCascade::new(gpu, &eq_secs).expect("eq IIR");
        let agc = AgcKernel::new(gpu, spec.agc).expect("AGC kernel");
        let doc = DocKernel::new(gpu, spec.doc).expect("DOC kernel");
        let chroma_lpf = IirCascade::new(gpu, &butter_lp(4, spec.chroma_lpf_hz, spec.fs_bb))
            .expect("chroma LPF");
        let cu_rf_lpf = IirCascade::new(gpu, &butter_lp(4, spec.chroma_lpf_hz, spec.fs_rf))
            .expect("colour-under RF LPF");
        let fm_hpf =
            IirCascade::new(gpu, &butter_hp(4, spec.fm_hpf_hz, spec.fs_rf)).expect("FM HPF");
        let discrim = Discriminator::new(gpu).expect("discriminator");
        let demod_lpf = IirCascade::new(
            gpu,
            &butter_lp(spec.demod_lpf_order, spec.demod_lpf_hz, spec.fs_rf),
        )
        .expect("demod LPF");
        let deemph = IirCascade::new(
            gpu,
            &[BiquadCoeffs::first_order_pz(
                spec.deemph_ratio / spec.deemph_tau,
                1.0 / spec.deemph_tau,
                spec.fs_rf,
            )],
        )
        .expect("deemph");
        let coupling_hpf =
            IirCascade::new(gpu, &[BiquadCoeffs::one_pole_hp(spec.coupling_hpf_hz, spec.fs_rf)])
                .expect("coupling HPF");
        let luma_taps = kaiser_lowpass(
            spec.luma_lpf_hz,
            spec.luma_lpf_transition_hz,
            LUMA_KAISER_ATTEN_DB,
            spec.fs_bb,
        );
        let luma_fir = Fir::new(gpu, &luma_taps).expect("luma FIR");
        let sharp_secs = if spec.sharp_db != 0.0 {
            vec![BiquadCoeffs::peaking(
                spec.sharp_freq,
                spec.sharp_q,
                spec.sharp_db,
                spec.fs_bb,
            )]
        } else {
            Vec::new()
        };
        let sharp = IirCascade::new(gpu, &sharp_secs).expect("sharp peaking IIR");
        let ops = DeckOps::new(gpu).expect("DeckOps");

        let n_seg = spec.n_seg;
        let n_bb = spec.n_bb();
        // `demod_lpf` has order >= 6 (> 2 biquad sections), so RF workspace needs scratch.
        let iir_ws_rf = IirWorkspace::new(gpu, n_seg, true).expect("RF IIR workspace");
        let iir_ws_bb = IirWorkspace::new(gpu, n_bb, false).expect("BB IIR workspace");
        let agc_ws = AgcWorkspace::new(gpu, n_seg).expect("AGC workspace");
        let doc_ws = DocWorkspace::new(gpu, n_seg).expect("DOC workspace");

        let seg_a = gpu.storage_f32(n_seg, "seg_a");
        let seg_b = gpu.storage_f32(n_seg, "seg_b");
        let doc_mask_rf = deck_storage_u32(gpu, n_seg);
        let bb_cunder_tmp = gpu.storage_f32(n_bb, "bb_cunder_tmp");
        let bb_cunder = gpu.storage_f32(n_bb, "bb_cunder");
        let bb_dropout = deck_storage_u32(gpu, n_bb);
        let bb_a = gpu.storage_f32(n_bb, "bb_a");
        let bb_b = gpu.storage_f32(n_bb, "bb_b");
        let stats_buf = gpu.storage_f32(STAT_BUF_LEN, "stats_buf");

        let staging_bytes =
            ((3 * spec.field_bb + STAT_BUF_LEN) * std::mem::size_of::<f32>()) as u64;
        let staging = gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("chain_final_staging"),
            size: staging_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            spec,
            eq,
            agc,
            doc,
            chroma_lpf,
            fm_hpf,
            discrim,
            demod_lpf,
            deemph,
            coupling_hpf,
            luma_fir,
            sharp,
            ops,
            iir_ws_rf,
            iir_ws_bb,
            cu_rf_lpf,
            agc_ws,
            doc_ws,
            seg_a,
            seg_b,
            doc_mask_rf,
            bb_cunder_tmp,
            bb_cunder,
            bb_dropout,
            bb_a,
            bb_b,
            stats_buf,
            staging,
        }
    }

    /// Encode the complete `process_segment` chain reading `self.seg_a` and staging
    /// active `[a..b)` baseband outputs plus `stats_buf` into `self.staging` with zero
    /// intermediate CPU synchronization.
    fn encode_process_and_stage(&self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder) {
        let s = &self.spec;
        let n_seg = s.n_seg;
        let n_bb = s.n_bb();
        let a = s.active_bb_start();
        let field_bb = s.field_bb;

        // Pre-EQ RMS on active field RF matches `pipeline::segment`'s `carrier_level`.
        self.ops
            .encode_reduce_stats(
                gpu,
                enc,
                &self.seg_a,
                &self.stats_buf,
                ReduceOp::RmsF32,
                s.warm_rf,
                s.field_rf,
                STAT_RMS_RF,
            )
            .expect("rms reduce");

        self.eq
            .encode_with_workspace(
                gpu,
                enc,
                &self.seg_a,
                &self.seg_b,
                n_seg,
                Initial::Zero,
                &self.iir_ws_rf,
            )
            .expect("eq encode");
        self.agc
            .encode_with_workspace(gpu, enc, &self.agc_ws, &self.seg_b, &self.seg_a, n_seg)
            .expect("agc encode");
        self.doc
            .encode_with_workspace(gpu, enc, &self.doc_ws, &self.seg_a, &self.doc_mask_rf, n_seg)
            .expect("doc encode");

        // Colour-under RF low-pass, extraction, LPF, DOC mask kill, and active doc_fraction reduction.
        self.cu_rf_lpf
            .encode_with_workspace(
                gpu,
                enc,
                &self.seg_a,
                &self.seg_b,
                n_seg,
                Initial::Zero,
                &self.iir_ws_rf,
            )
            .expect("colour-under RF LPF");
        self.ops
            .encode_chroma_extract_box3(gpu, enc, &self.seg_b, &self.bb_cunder_tmp, n_seg)
            .expect("chroma extract");
        self.chroma_lpf
            .encode_with_workspace(
                gpu,
                enc,
                &self.bb_cunder_tmp,
                &self.bb_cunder,
                n_bb,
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
                n_seg,
            )
            .expect("chroma kill dropout");
        self.ops
            .encode_reduce_stats(
                gpu,
                enc,
                &self.bb_dropout,
                &self.stats_buf,
                ReduceOp::MeanU32Mask,
                a,
                field_bb,
                STAT_DOC_FRAC,
            )
            .expect("doc_fraction reduce");

        // FM demodulation, IRE scaling, de-emphasis, AC coupling, decimation, luma LPF, sharp.
        self.fm_hpf
            .encode_with_workspace(
                gpu,
                enc,
                &self.seg_a,
                &self.seg_b,
                n_seg,
                Initial::Zero,
                &self.iir_ws_rf,
            )
            .expect("fm_hpf");
        self.discrim
            .encode(
                gpu,
                enc,
                &self.seg_b,
                &self.seg_a,
                n_seg,
                s.limiter_threshold,
                s.demod_delay,
            )
            .expect("discrim");
        self.demod_lpf
            .encode_with_workspace(
                gpu,
                enc,
                &self.seg_a,
                &self.seg_b,
                n_seg,
                Initial::Settled(s.r_sync0),
                &self.iir_ws_rf,
            )
            .expect("demod LPF");
        self.ops
            .encode_prod_to_ire(gpu, enc, &self.seg_b, &self.seg_a, s.prod_to_ire, n_seg)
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
            .expect("first scalar y0");
        self.deemph
            .encode_settled_from_with_workspace(
                gpu,
                enc,
                &self.seg_a,
                &self.seg_b,
                n_seg,
                &self.stats_buf,
                STAT_Y0 as u32,
                &self.iir_ws_rf,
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
                n_seg.min(s.rf_per_line),
                STAT_MID,
            )
            .expect("line0 mean");
        self.coupling_hpf
            .encode_settled_from_with_workspace(
                gpu,
                enc,
                &self.seg_b,
                &self.seg_a,
                n_seg,
                &self.stats_buf,
                STAT_MID as u32,
                &self.iir_ws_rf,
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
                n_seg,
            )
            .expect("add scalar and decimate3");
        self.luma_fir
            .encode(gpu, enc, &self.bb_a, &self.bb_b, n_bb)
            .expect("luma FIR");
        self.sharp
            .encode_settled_from_with_workspace(
                gpu,
                enc,
                &self.bb_b,
                &self.bb_a,
                n_bb,
                &self.stats_buf,
                STAT_MID as u32,
                &self.iir_ws_bb,
            )
            .expect("sharpness peaking");
        self.ops
            .encode_supply_disturbance(gpu, enc, &self.bb_a, &s.supply, n_bb)
            .expect("supply disturbance");

        // Final single-encoder readback copy of active `[a..b)` slices + stats.
        let src_off_bytes = (a * std::mem::size_of::<f32>()) as u64;
        let bb_bytes = (field_bb * std::mem::size_of::<f32>()) as u64;
        let stats_bytes = (STAT_BUF_LEN * std::mem::size_of::<f32>()) as u64;

        enc.copy_buffer_to_buffer(&self.bb_a, src_off_bytes, &self.staging, 0, bb_bytes);
        enc.copy_buffer_to_buffer(
            &self.bb_cunder,
            src_off_bytes,
            &self.staging,
            bb_bytes,
            bb_bytes,
        );
        enc.copy_buffer_to_buffer(
            &self.bb_dropout,
            src_off_bytes,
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

    /// Perform the single final synchronous readback after submitting `encoder`.
    fn readback(&self, gpu: &Gpu) -> GpuSegmentResult {
        let (tx, rx) = mpsc::channel();
        self.staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        gpu.device()
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("device poll failed during staging readback");
        rx.recv()
            .expect("staging callback dropped")
            .expect("failed to map staging buffer");

        let field_bb = self.spec.field_bb;
        let res = {
            let bytes = self
                .staging
                .slice(..)
                .get_mapped_range()
                .expect("map staging range");
            let words_f32: &[f32] = bytemuck::cast_slice(&bytes);
            let words_u32: &[u32] = bytemuck::cast_slice(&bytes);

            let bb_luma = words_f32[0..field_bb].to_vec();
            let bb_cunder = words_f32[field_bb..2 * field_bb].to_vec();
            let bb_dropout = words_u32[2 * field_bb..3 * field_bb].to_vec();
            let stats = &words_f32[3 * field_bb..3 * field_bb + STAT_BUF_LEN];
            let carrier_level =
                (f64::from(stats[STAT_RMS_RF]) * SQRT_2 * self.spec.fm_gain) as f32;
            let doc_fraction = stats[STAT_DOC_FRAC];
            GpuSegmentResult {
                bb_luma,
                bb_cunder,
                bb_dropout,
                carrier_level,
                doc_fraction,
            }
        };
        self.staging.unmap();
        res
    }
}

/// Build a synthetic full-segment RF waveform containing FM-modulated video (sync, burst,
/// active multi-tone ramp), 40*fH colour-under carrier, and a clean localized dropout dip.
fn build_synthetic_rf(
    n_seg: usize,
    warm_rf: usize,
    rf_per_line: usize,
    fs_rf: f64,
    f_sync_tip: f64,
    sync_ire: f32,
    hz_per_ire: f64,
) -> Vec<f32> {
    let mut rf = vec![0.0f32; n_seg];
    let drop_start = warm_rf + DROPOUT_LINE * rf_per_line + DROPOUT_START_IN_LINE;
    let drop_end = drop_start + 2 * DROPOUT_RAMP_RF + DROPOUT_FLAT_RF;
    let mut phi = 0.0f64;

    for (i, out) in rf.iter_mut().enumerate() {
        let in_line = i % rf_per_line;
        let line_idx = i / rf_per_line;
        // Horizontal sync -> back porch + burst -> active luma ramp/step.
        let ire = if in_line < 200 {
            f64::from(sync_ire)
        } else if in_line < 450 {
            0.0
        } else {
            let frac = (in_line - 450) as f64 / (rf_per_line - 450) as f64;
            15.0 + 75.0 * (0.5 + 0.5 * (2.0 * PI * 2.0 * frac).sin())
                + 8.0 * (line_idx as f64 * 0.13).sin()
        };
        let inst_hz = f_sync_tip + (ire - f64::from(sync_ire)) * hz_per_ire;
        phi += 2.0 * PI * inst_hz / fs_rf;

        let cu_gate = if (230..360).contains(&in_line) || in_line >= 450 {
            1.0f32
        } else {
            0.0f32
        };
        let phi_cu = 2.0 * PI * CUNDER_CYCLES_PER_LINE * (i as f64 / rf_per_line as f64);
        let raw = SYNTH_FM_AMP * phi.sin() as f32 + SYNTH_CU_AMP * cu_gate * phi_cu.cos() as f32;

        // Smooth cosine taper into a deep oxide void well clear of hysteresis boundaries.
        let env = if i < drop_start || i >= drop_end {
            1.0
        } else if i < drop_start + DROPOUT_RAMP_RF {
            let u = (i - drop_start) as f32 / DROPOUT_RAMP_RF as f32;
            let w = 0.5 * (1.0 + (std::f32::consts::PI * u).cos());
            DROPOUT_FLOOR_GAIN + (1.0 - DROPOUT_FLOOR_GAIN) * w
        } else if i < drop_start + DROPOUT_RAMP_RF + DROPOUT_FLAT_RF {
            DROPOUT_FLOOR_GAIN
        } else {
            let u = (i - (drop_start + DROPOUT_RAMP_RF + DROPOUT_FLAT_RF)) as f32
                / DROPOUT_RAMP_RF as f32;
            let w = 0.5 * (1.0 - (std::f32::consts::PI * u).cos());
            DROPOUT_FLOOR_GAIN + (1.0 - DROPOUT_FLOOR_GAIN) * w
        };
        *out = raw * env;
    }
    rf
}

fn check_segment_parity(
    label: &str,
    gpu: &Gpu,
    seg_gpu: &SegmentGpu,
    seg_rf: &[f32],
    cpu_luma: &[f32],
    cpu_cunder: &[f32],
    cpu_dropout: &[u8],
) {
    let s = &seg_gpu.spec;
    let a = s.active_bb_start();
    let b = a + s.field_bb;

    gpu.queue()
        .write_buffer(&seg_gpu.seg_a, 0, bytemuck::cast_slice(seg_rf));

    let mut enc = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some(label),
        });
    seg_gpu.encode_process_and_stage(gpu, &mut enc);
    gpu.queue().submit(Some(enc.finish()));
    let gpu_res = seg_gpu.readback(gpu);

    // Core scalar checks matching `pipeline::segment`.
    let rms = {
        let active_rf = &seg_rf[s.warm_rf..s.warm_rf + s.field_rf];
        (active_rf.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>()
            / active_rf.len() as f64)
            .sqrt()
    };
    let cpu_carrier_level = (rms * SQRT_2 * s.fm_gain) as f32;
    let cpu_drop_active = &cpu_dropout[a..b];
    let cpu_doc_frac = (cpu_drop_active.iter().filter(|&&d| d != 0).count() as f64
        / s.field_bb as f64) as f32;

    assert!(
        gpu_res.bb_luma.iter().all(|v| v.is_finite()),
        "{label}: non-finite GPU luma"
    );
    assert!(
        gpu_res.bb_cunder.iter().all(|v| v.is_finite()),
        "{label}: non-finite GPU cunder"
    );

    let cpu_drop_u32: Vec<u32> = cpu_drop_active.iter().map(|&d| u32::from(d != 0)).collect();
    let drop_mismatches = gpu_res
        .bb_dropout
        .iter()
        .zip(cpu_drop_u32.iter())
        .filter(|(g, c)| g != c)
        .count();
    let total_drops = cpu_drop_u32.iter().filter(|&&d| d != 0).count();
    assert!(
        total_drops > 50,
        "{label}: expected tripped dropout run > 50 BB samples, got {total_drops}"
    );
    assert_eq!(
        drop_mismatches, 0,
        "{label}: bb_dropout mismatches={drop_mismatches} (cpu total drops={total_drops})"
    );

    let carrier_err = (gpu_res.carrier_level - cpu_carrier_level).abs();
    let doc_frac_err = (gpu_res.doc_fraction - cpu_doc_frac).abs();
    assert!(
        carrier_err <= SCALAR_ABS_TOL,
        "{label}: carrier_level gpu={} cpu={} err={carrier_err:.3e}",
        gpu_res.carrier_level,
        cpu_carrier_level
    );
    assert!(
        doc_frac_err <= DOC_FRAC_TOL,
        "{label}: doc_fraction gpu={} cpu={} err={doc_frac_err:.3e}",
        gpu_res.doc_fraction,
        cpu_doc_frac
    );

    let cpu_luma_a = &cpu_luma[a..b];
    let cpu_cu_a = &cpu_cunder[a..b];
    let luma_peak = common::max_abs(cpu_luma_a);
    let cu_peak = common::max_abs(cpu_cu_a);
    let luma_abs = common::max_abs_error(&gpu_res.bb_luma, cpu_luma_a);
    let luma_rel = common::max_rel_error(&gpu_res.bb_luma, cpu_luma_a, luma_peak);
    let cu_abs = common::max_abs_error(&gpu_res.bb_cunder, cpu_cu_a);
    let cu_rel = common::max_rel_error(&gpu_res.bb_cunder, cpu_cu_a, cu_peak);

    // Measure error outside the dropout recovery edge where discriminator + deemph settle.
    let drop_bb_lo = (DROPOUT_LINE * s.rf_per_line) / s.os;
    let drop_bb_hi = drop_bb_lo + (2 * DROPOUT_RAMP_RF + DROPOUT_FLAT_RF) / s.os + 64;
    let steady_luma_err = gpu_res
        .bb_luma
        .iter()
        .zip(cpu_luma_a.iter())
        .enumerate()
        .filter(|&(k, _)| k + a < drop_bb_lo || k + a > drop_bb_hi)
        .map(|(_, (&g, &c))| (g - c).abs())
        .fold(0.0f32, f32::max);

    println!(
        "{label}: carrier_err={carrier_err:.3e} doc_frac={:.6} (drops={total_drops}) \
         luma_max_abs={luma_abs:.4e} (rel={luma_rel:.3e}, steady_abs={steady_luma_err:.4e}) \
         cunder_max_abs={cu_abs:.4e} (rel={cu_rel:.3e})",
        gpu_res.doc_fraction
    );

    assert!(
        luma_rel <= LUMA_REL_TOL,
        "{label}: luma rel_err={luma_rel:.3e} > {LUMA_REL_TOL:.1e}"
    );
    assert!(
        steady_luma_err <= LUMA_STEADY_IRE_TOL,
        "{label}: steady luma abs err={steady_luma_err:.3e} > {LUMA_STEADY_IRE_TOL:.2}"
    );
    assert!(
        cu_rel <= CUNDER_REL_TOL,
        "{label}: cunder rel_err={cu_rel:.3e} > {CUNDER_REL_TOL:.1e}"
    );
}

#[test]
fn phase2_process_segment_ntsc_parity() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let deck = NtcsDeckParams {
        eq_peaks: NTSC_EQ_PEAKS.to_vec(),
        sharp_db: 2.5,
        dc_error_ire: NTSC_DC_ERROR_IRE,
        supply: NtcsSupplyParams {
            hum_ire: 2.8,
            mains_hz: 60.0,
            ripple_peakiness: 0.45,
            smps_hz: 28_500.0,
            smps_ire: 1.4,
            phase: 0.15,
            lanes: None,
        },
        ..NtcsDeckParams::default()
    };
    let g0 = ntsc_consts::switch_time(NTSC_TEST_TRACK) - NTSC_SEGMENT_WARM_RF as i64;
    let spec = SegmentSpec::from_ntsc(&deck, g0);
    let seg_rf = build_synthetic_rf(
        spec.n_seg,
        spec.warm_rf,
        spec.rf_per_line,
        spec.fs_rf,
        NTSC_F_SYNC_TIP,
        NTSC_SYNC_IRE,
        NTSC_HZ_PER_IRE,
    );

    let cpu_out = ntsc_process_segment(&seg_rf, &deck, g0);
    let seg_gpu = SegmentGpu::new(&gpu, spec);
    check_segment_parity(
        "ntsc_process_segment",
        &gpu,
        &seg_gpu,
        &seg_rf,
        &cpu_out.luma,
        &cpu_out.cunder,
        &cpu_out.dropout,
    );
}

#[test]
fn phase2_process_segment_pal_parity() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let deck = PalDeckParams {
        eq_peaks: PAL_EQ_PEAKS.to_vec(),
        sharp_db: 2.75,
        dc_error_ire: PAL_DC_ERROR_IRE,
        supply: PalSupplyParams {
            hum_ire: 3.1,
            mains_hz: 50.0,
            ripple_peakiness: 0.5,
            smps_hz: 31_250.0,
            smps_ire: 1.6,
            phase: 0.2,
            lanes: None,
        },
        ..PalDeckParams::default()
    };
    let spec = SegmentSpec::from_pal(&deck, PAL_TEST_G0);
    let seg_rf = build_synthetic_rf(
        spec.n_seg,
        spec.warm_rf,
        spec.rf_per_line,
        spec.fs_rf,
        PAL_F_SYNC_TIP,
        PAL_SYNC_IRE,
        PAL_HZ_PER_IRE,
    );

    let cpu_out = pal_process_segment(&seg_rf, &deck, PAL_TEST_G0);
    let seg_gpu = SegmentGpu::new(&gpu, spec);
    check_segment_parity(
        "pal_process_segment",
        &gpu,
        &seg_gpu,
        &seg_rf,
        &cpu_out.luma,
        &cpu_out.cunder,
        &cpu_out.dropout,
    );
}

/// Deterministic continuous NTSC test signal with horizontal sync, burst, black/white/chroma bars.
struct SyntheticNtscBars;

impl VideoSource for SyntheticNtscBars {
    fn fill(&self, s: i64, y: &mut [f32], cu: &mut [f32], cv: &mut [f32]) {
        let bb_per_line = (NTSC_RF_PER_LINE / NTSC_OS) as i64;
        for k in 0..y.len() {
            let line_pos = (s + k as i64).rem_euclid(bb_per_line) as usize;
            if line_pos < 67 {
                y[k] = E2E_LUMA_SYNC_IRE;
                cu[k] = 0.0;
                cv[k] = 0.0;
            } else if line_pos < 76 {
                y[k] = 0.0;
                cu[k] = 0.0;
                cv[k] = 0.0;
            } else if line_pos < 115 {
                y[k] = 0.0;
                cu[k] = E2E_BURST_U_IRE;
                cv[k] = 0.0;
            } else if line_pos < 155 {
                y[k] = 0.0;
                cu[k] = 0.0;
                cv[k] = 0.0;
            } else if line_pos < 330 {
                y[k] = E2E_LUMA_BLACK_IRE;
                cu[k] = 0.0;
                cv[k] = 0.0;
            } else if line_pos < 580 {
                y[k] = E2E_CHROMA_BAR_Y_IRE;
                cu[k] = E2E_CHROMA_BAR_U_IRE;
                cv[k] = E2E_CHROMA_BAR_V_IRE;
            } else if line_pos < 870 {
                y[k] = E2E_LUMA_WHITE_IRE;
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

struct TrackUpload {
    tr_buf: wgpu::Buffer,
    tr_len: usize,
    ctl: PulseControls,
    lat_bufs: Vec<Option<wgpu::Buffer>>,
    lat_lens: Vec<usize>,
    lat_max: Vec<f32>,
    lat_mean_main: f64,
}

/// Encode `render_rf` for one track into `rf_dst` using zero mid-encoder readbacks.
#[allow(clippy::too_many_arguments)]
fn encode_render_track_rf(
    gpu: &Gpu,
    enc: &mut wgpu::CommandEncoder,
    track_m: i64,
    n_trk: usize,
    rf_dst: &wgpu::Buffer,
    rf_tmp: &wgpu::Buffer,
    rf_tmp2: &wgpu::Buffer,
    const_one_mag: &wgpu::Buffer,
    pulse: &PulseRenderer,
    boxcar: &Boxcar,
    boxcar_ws: &BoxcarWorkspace,
    ops: &DeckOps,
    contour_lp: &IirCascade,
    am_lpf: &IirCascade,
    res_iir: &IirCascade,
    iir_ws_trk: &IirWorkspace,
    hp: &NtcsHeadParams,
    head_noise: HeadNoiseParams,
    uploads: &HashMap<i64, TrackUpload>,
) {
    let h0 = hp.h0_samples();
    let main = &uploads[&track_m];
    enc.clear_buffer(rf_dst, 0, None);

    // Primary track (`shift = 0.0`) with main lateral footprint (`j = 0` -> index 2).
    let main_lat = main.lat_bufs[2]
        .as_ref()
        .map(|b| (b, main.lat_lens[2]));
    pulse
        .encode(
            gpu,
            enc,
            &main.tr_buf,
            main.tr_len,
            &main.ctl,
            main_lat,
            rf_dst,
            n_trk,
            PulseParams {
                shift: 0.0,
                h0,
                um_per_sample: NTSC_UM_PER_SAMPLE,
            },
        )
        .expect("primary pulse encode");

    // Optional main-track azimuth error (`width_um * mean_w`) ahead of neighbor crosstalk.
    let eff_main_width = hp.width_um * main.lat_mean_main;
    if hp.azimuth_error_deg > 0.0
        && azimuth_window(eff_main_width, hp.azimuth_error_deg, NTSC_UM_PER_SAMPLE) >= 2
    {
        boxcar
            .encode_azimuth_with_workspace(
                gpu,
                enc,
                boxcar_ws,
                rf_dst,
                rf_dst,
                n_trk,
                eff_main_width,
                hp.azimuth_error_deg,
                NTSC_UM_PER_SAMPLE,
            )
            .expect("main track azimuth");
    }

    // Opposite-azimuth (`|j| == 1`) and same-azimuth (`|j| == 2`) neighbor crosstalk.
    let adj_off = TapeSpeed::Sp.adjacent_track_offset_rf();
    for j in [-2i64, -1i64, 1i64, 2i64] {
        let idx = (j + 2) as usize;
        let wmax = main.lat_max[idx];
        if wmax < LATERAL_ACTIVE_THRESHOLD {
            continue;
        }
        let Some(nbr) = uploads.get(&(track_m + j)) else {
            continue;
        };
        let Some(lat_buf) = main.lat_bufs[idx].as_ref() else {
            continue;
        };
        let nbr_ctl = PulseControls::from_buffers(
            main.ctl.warp.clone(),
            main.ctl.warp_len,
            main.ctl.dd.clone(),
            main.ctl.dd_len,
            const_one_mag.clone(),
            main.ctl.mag_len,
            main.ctl.max_abs_warp,
        )
        .expect("neighbor PulseControls reuse");
        let shift = -(j as f64) * adj_off;

        if j.abs() % 2 == 1 {
            enc.clear_buffer(rf_tmp, 0, None);
            pulse
                .encode(
                    gpu,
                    enc,
                    &nbr.tr_buf,
                    nbr.tr_len,
                    &nbr_ctl,
                    Some((lat_buf, main.lat_lens[idx])),
                    rf_tmp,
                    n_trk,
                    PulseParams {
                        shift,
                        h0,
                        um_per_sample: NTSC_UM_PER_SAMPLE,
                    },
                )
                .expect("neighbor pulse encode");
            boxcar
                .encode_azimuth_add_with_workspace(
                    gpu,
                    enc,
                    boxcar_ws,
                    rf_tmp,
                    rf_dst,
                    n_trk,
                    hp.width_um * f64::from(wmax),
                    2.0 * NTSC_AZIMUTH_DEG,
                    NTSC_UM_PER_SAMPLE,
                )
                .expect("neighbor azimuth add");
        } else {
            pulse
                .encode(
                    gpu,
                    enc,
                    &nbr.tr_buf,
                    nbr.tr_len,
                    &nbr_ctl,
                    Some((lat_buf, main.lat_lens[idx])),
                    rf_dst,
                    n_trk,
                    PulseParams {
                        shift,
                        h0,
                        um_per_sample: NTSC_UM_PER_SAMPLE,
                    },
                )
                .expect("same-azimuth neighbor pulse encode");
        }
    }

    // Pole-face low-band contour echo (zero-phase forward + reverse IIR).
    let d_contour = contour_delay_samples(hp.pole_length_um, NTSC_UM_PER_SAMPLE);
    if contour_is_active(hp.contour_amp, d_contour, n_trk) {
        let fade = contour_fade_len(n_trk);
        let half_amp = (0.5 * hp.contour_amp) as f32;
        ops.encode_reverse_f32(gpu, enc, rf_dst, rf_tmp, n_trk)
            .expect("contour rev 1");
        contour_lp
            .encode_with_workspace(
                gpu,
                enc,
                rf_tmp,
                rf_tmp2,
                n_trk,
                Initial::Zero,
                iir_ws_trk,
            )
            .expect("contour lp 1");
        ops.encode_reverse_f32(gpu, enc, rf_tmp2, rf_tmp, n_trk)
            .expect("contour rev 2");
        contour_lp
            .encode_with_workspace(
                gpu,
                enc,
                rf_tmp,
                rf_tmp2,
                n_trk,
                Initial::Zero,
                iir_ws_trk,
            )
            .expect("contour lp 2");
        ops.encode_contour_fade_add(
            gpu,
            enc,
            rf_tmp2,
            rf_dst,
            d_contour,
            half_amp,
            fade,
            n_trk,
        )
        .expect("contour fade add");
    }

    // Philox-4x32-10 AM envelope + head noise + head resonance peaking.
    let noise_key = NoiseKey::new(E2E_RF_SEED, STREAM_HEAD, track_m);
    ops.encode_am_noise(gpu, enc, rf_tmp, &noise_key, head_noise.am_gain, n_trk)
        .expect("am_noise");
    am_lpf
        .encode_with_workspace(gpu, enc, rf_tmp, rf_tmp2, n_trk, Initial::Zero, iir_ws_trk)
        .expect("am_lpf");
    ops.encode_head_mix(gpu, enc, rf_dst, rf_tmp2, &noise_key, head_noise, n_trk)
        .expect("head_mix");

    res_iir
        .encode_with_workspace(gpu, enc, rf_dst, rf_tmp, n_trk, Initial::Zero, iir_ws_trk)
        .expect("head resonance");
    enc.copy_buffer_to_buffer(
        rf_tmp,
        0,
        rf_dst,
        0,
        (n_trk * std::mem::size_of::<f32>()) as u64,
    );
}

#[test]
fn phase2_full_render_to_baseband_zero_mid_readback() {
    let Some(gpu) = common::get_gpu() else {
        return;
    };

    let n_trk = NTSC_FIELD_RF + 2 * NTSC_TRACK_MARGIN_RF;
    let rec_params = RecordParams::default();
    let hp = NtcsHeadParams {
        azimuth_error_deg: 0.4,
        contour_amp: 0.08,
        ..NtcsHeadParams::default()
    };
    let head_noise = HeadNoiseParams::from_ntsc_head(&hp).expect("head noise params");
    let tracking = TrackingParams {
        offset_um: 0.0,
        slope_um: 10.0,
        bow_um: 3.0,
        wander_um: 0.0,
    };
    let mech = Mech::new(MechParams::default(), E2E_RF_SEED ^ 0x1111);
    let tape = Tape::new(
        TapeParams {
            defects_per_mm2: 0.0,
            creases_per_m: 0.0,
            ..TapeParams::default()
        },
        E2E_RF_SEED ^ 0x2222,
    );
    let deck = NtcsDeckParams {
        eq_peaks: NTSC_EQ_PEAKS.to_vec(),
        sharp_db: 2.5,
        dc_error_ire: -2.0,
        supply: NtcsSupplyParams {
            hum_ire: 1.8,
            mains_hz: 60.0,
            ripple_peakiness: 0.4,
            smps_hz: 28_500.0,
            smps_ire: 0.9,
            phase: 0.1,
            lanes: None,
        },
        ..NtcsDeckParams::default()
    };

    // Upload transitions and controls on tracks [-2..=4] so [0, 1, 2] see full [-2..=2] neighbors.
    let src = SyntheticNtscBars;
    let mut uploads: HashMap<i64, TrackUpload> = HashMap::new();
    let pulse = PulseRenderer::new(&gpu);

    for m in (E2E_TRACK_N - 3)..=(E2E_TRACK_N + 3) {
        let g0_m = ntsc_consts::switch_time(m) - NTSC_TRACK_MARGIN_RF as i64;
        let tr: Vec<Transition> =
            record_track(&src, &rec_params, m.rem_euclid(2) as usize, g0_m, n_trk);
        let tr_len = tr.len();
        let tr_buf = PulseRenderer::upload_transitions(&gpu, &tr).expect("upload transitions");

        let mut ctl = Controls::new(n_trk);
        mech.fill_warp(m, g0_m, &mut ctl);
        tape.paint(m, g0_m, hp.width_um, &mut ctl);

        // Inject one controlled oxide void cleanly inside active track `n = 1` line `110`.
        if m == E2E_TRACK_N {
            let void_rf0 = NTSC_TRACK_MARGIN_RF + E2E_VOID_LINE * NTSC_RF_PER_LINE + E2E_VOID_START_IN_LINE;
            let void_rf1 = void_rf0 + E2E_VOID_LEN_RF;
            let c0 = void_rf0 / STRIDE;
            let c1 = (void_rf1 / STRIDE + 1).min(ctl.mag.len());
            for v in &mut ctl.mag[c0..c1] {
                *v = 0.0;
            }
        }
        let gpu_ctl = PulseControls::upload(&gpu, &ctl).expect("upload controls");

        let lat_vecs = lateral_weights(
            &tracking,
            TapeSpeed::Sp,
            hp.width_um,
            E2E_RF_SEED ^ 0x3333,
            m,
            n_trk,
            g0_m,
        );
        let mut lat_bufs = Vec::with_capacity(5);
        let mut lat_lens = Vec::with_capacity(5);
        let mut lat_max = Vec::with_capacity(5);
        for (idx, wv) in lat_vecs.iter().enumerate() {
            let wmax = wv.iter().copied().fold(0.0f32, f32::max);
            lat_max.push(wmax);
            lat_lens.push(wv.len());
            if wmax >= LATERAL_ACTIVE_THRESHOLD || idx == 2 {
                lat_bufs.push(Some(gpu.upload_f32(wv, "lateral")));
            } else {
                lat_bufs.push(None);
            }
        }

        let lat_mean_main =
            lat_vecs[2].iter().map(|&v| f64::from(v)).sum::<f64>() / lat_vecs[2].len() as f64;
        uploads.insert(
            m,
            TrackUpload {
                tr_buf,
                tr_len,
                ctl: gpu_ctl,
                lat_bufs,
                lat_lens,
                lat_max,
                lat_mean_main,
            },
        );
    }

    let mag_ctl_len = uploads[&E2E_TRACK_N].ctl.mag_len;
    let const_one_mag = gpu.upload_f32(&vec![1.0f32; mag_ctl_len], "const_one_mag");

    let boxcar = Boxcar::new(&gpu).expect("Boxcar");
    let boxcar_ws = BoxcarWorkspace::new(&gpu, n_trk).expect("BoxcarWorkspace");
    let ops = DeckOps::new(&gpu).expect("DeckOps");
    let contour_lp =
        IirCascade::new(&gpu, &butter_lp(CONTOUR_ORDER, CONTOUR_CORNER_HZ, NTSC_FS_RF))
            .expect("contour LP");
    let am_lpf = IirCascade::new(&gpu, &[BiquadCoeffs::one_pole_lp(AM_LPF_HZ, NTSC_FS_RF)])
        .expect("am LPF");
    let res_iir = IirCascade::new(
        &gpu,
        &[BiquadCoeffs::peaking(
            hp.q_freq_hz,
            hp.q_q,
            hp.q_gain_db,
            NTSC_FS_RF,
        )],
    )
    .expect("head resonance");
    let iir_ws_trk = IirWorkspace::new(&gpu, n_trk, false).expect("track IIR workspace");

    let rf_ring = [
        gpu.storage_f32(n_trk, "rf_ring_0"),
        gpu.storage_f32(n_trk, "rf_ring_1"),
        gpu.storage_f32(n_trk, "rf_ring_2"),
    ];
    let rf_tmp = gpu.storage_f32(n_trk, "rf_tmp");
    let rf_tmp2 = gpu.storage_f32(n_trk, "rf_tmp2");

    let g0_seg = ntsc_consts::switch_time(E2E_TRACK_N) - NTSC_SEGMENT_WARM_RF as i64;
    let seg_gpu = SegmentGpu::new(&gpu, SegmentSpec::from_ntsc(&deck, g0_seg));

    // Single CommandEncoder covering render_rf(0, 1, 2) -> segment copy -> process_segment -> staging copy.
    let mut enc = gpu
        .device()
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("phase2_e2e_single_encoder"),
        });

    for m in [E2E_TRACK_N - 1, E2E_TRACK_N, E2E_TRACK_N + 1] {
        let slot = m.rem_euclid(3) as usize;
        encode_render_track_rf(
            &gpu,
            &mut enc,
            m,
            n_trk,
            &rf_ring[slot],
            &rf_tmp,
            &rf_tmp2,
            &const_one_mag,
            &pulse,
            &boxcar,
            &boxcar_ws,
            &ops,
            &contour_lp,
            &am_lpf,
            &res_iir,
            &iir_ws_trk,
            &hp,
            head_noise,
            &uploads,
        );
    }

    // Segment assembly from rf_ring[(n-1)%3, n%3, (n+1)%3] into `seg_gpu.seg_a`.
    let f32_bytes = std::mem::size_of::<f32>() as u64;
    let slot_prev = (E2E_TRACK_N - 1).rem_euclid(3) as usize;
    let slot_curr = E2E_TRACK_N.rem_euclid(3) as usize;
    let slot_next = (E2E_TRACK_N + 1).rem_euclid(3) as usize;

    let pre_src = (NTSC_FIELD_RF + NTSC_TRACK_MARGIN_RF - NTSC_SEGMENT_WARM_RF) as u64 * f32_bytes;
    let warm_bytes = NTSC_SEGMENT_WARM_RF as u64 * f32_bytes;
    let margin_bytes = NTSC_TRACK_MARGIN_RF as u64 * f32_bytes;
    let field_bytes = NTSC_FIELD_RF as u64 * f32_bytes;

    enc.copy_buffer_to_buffer(&rf_ring[slot_prev], pre_src, &seg_gpu.seg_a, 0, warm_bytes);
    enc.copy_buffer_to_buffer(
        &rf_ring[slot_curr],
        margin_bytes,
        &seg_gpu.seg_a,
        warm_bytes,
        field_bytes,
    );
    enc.copy_buffer_to_buffer(
        &rf_ring[slot_next],
        margin_bytes,
        &seg_gpu.seg_a,
        warm_bytes + field_bytes,
        warm_bytes,
    );

    seg_gpu.encode_process_and_stage(&gpu, &mut enc);
    gpu.queue().submit(Some(enc.finish()));

    let res = seg_gpu.readback(&gpu);
    assert_eq!(res.bb_luma.len(), NTSC_FIELD_BB);
    assert_eq!(res.bb_cunder.len(), NTSC_FIELD_BB);
    assert_eq!(res.bb_dropout.len(), NTSC_FIELD_BB);

    assert!(
        res.bb_luma.iter().all(|v| v.is_finite()),
        "E2E bb_luma contains NaN/inf"
    );
    assert!(
        res.bb_cunder.iter().all(|v| v.is_finite()),
        "E2E bb_cunder contains NaN/inf"
    );
    assert!(
        res.carrier_level.is_finite() && res.carrier_level > MIN_E2E_CARRIER_LEVEL,
        "E2E unexpected carrier_level={}",
        res.carrier_level
    );

    // Physical sync tip, black bar, and white bar checks over clean active lines `[25..95]`,
    // aligning `k` to global horizontal line phase since `switch_time(1)` sits at a half line.
    let bb_per_line = NTSC_RF_PER_LINE / NTSC_OS;
    let active_g_bb = ntsc_consts::switch_time(E2E_TRACK_N) / NTSC_OS as i64;
    let line0_offset = ((bb_per_line as i64 - active_g_bb.rem_euclid(bb_per_line as i64))
        % bb_per_line as i64) as usize;

    let mut sync_sum = 0.0f64;
    let mut sync_cnt = 0usize;
    let mut black_sum = 0.0f64;
    let mut black_cnt = 0usize;
    let mut white_sum = 0.0f64;
    let mut white_cnt = 0usize;
    let mut burst_sq = 0.0f64;
    let mut burst_cnt = 0usize;
    let mut chroma_sq = 0.0f64;
    let mut chroma_cnt = 0usize;
    let mut chroma_tone_sum = 0.0f64;
    let mut black_tone_sum = 0.0f64;
    let mut tone_lines = 0usize;

    let project_40fh = |seg: &[f32], x0: usize| -> f64 {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        for (i, &v) in seg.iter().enumerate() {
            let ph = 2.0 * PI * CUNDER_CYCLES_PER_LINE * ((x0 + i) as f64 / bb_per_line as f64);
            re += f64::from(v) * ph.cos();
            im += f64::from(v) * ph.sin();
        }
        2.0 * (re * re + im * im).sqrt() / seg.len() as f64
    };

    for line in 25..95 {
        let base = line0_offset + line * bb_per_line;
        for dx in 20..50 {
            sync_sum += f64::from(res.bb_luma[base + dx]);
            sync_cnt += 1;
        }
        for dx in 84..108 {
            burst_sq += f64::from(res.bb_cunder[base + dx]).powi(2);
            burst_cnt += 1;
        }
        for dx in 180..300 {
            black_sum += f64::from(res.bb_luma[base + dx]);
            black_cnt += 1;
        }
        for dx in 360..540 {
            chroma_sq += f64::from(res.bb_cunder[base + dx]).powi(2);
            chroma_cnt += 1;
        }
        for dx in 615..830 {
            white_sum += f64::from(res.bb_luma[base + dx]);
            white_cnt += 1;
        }
        black_tone_sum += project_40fh(&res.bb_cunder[base + 180..base + 300], 180);
        chroma_tone_sum += project_40fh(&res.bb_cunder[base + 360..base + 540], 360);
        tone_lines += 1;
    }

    let sync_mean = (sync_sum / sync_cnt as f64) as f32;
    let black_mean = (black_sum / black_cnt as f64) as f32;
    let white_mean = (white_sum / white_cnt as f64) as f32;
    let burst_rms = (burst_sq / burst_cnt as f64).sqrt() as f32;
    let chroma_rms = (chroma_sq / chroma_cnt as f64).sqrt() as f32;
    let black_tone_amp = (black_tone_sum / tone_lines as f64) as f32;
    let chroma_tone_amp = (chroma_tone_sum / tone_lines as f64) as f32;

    // Account for DC offset error (order ~ -2 IRE plus slow supply hum).
    let expected_sync = E2E_LUMA_SYNC_IRE + deck.dc_error_ire as f32;
    let expected_white = E2E_LUMA_WHITE_IRE + deck.dc_error_ire as f32;
    let swing = white_mean - sync_mean;

    // Exact DOC event localization check around line 110 void.
    let void_bb0 = E2E_VOID_LINE * bb_per_line + E2E_VOID_START_IN_LINE / NTSC_OS;
    let void_bb1 = void_bb0 + E2E_VOID_LEN_RF / NTSC_OS;
    let win_lo = void_bb0.saturating_sub(24);
    let win_hi = (void_bb1 + 64).min(NTSC_FIELD_BB);

    let mut drops_inside = 0usize;
    let mut drops_outside = 0usize;
    let mut unkilled_chroma = 0usize;
    for (k, &d) in res.bb_dropout.iter().enumerate() {
        if d != 0 {
            if (win_lo..win_hi).contains(&k) {
                drops_inside += 1;
            } else {
                drops_outside += 1;
            }
            if res.bb_cunder[k] != 0.0 {
                unkilled_chroma += 1;
            }
        }
    }

    let expected_doc_frac =
        ((drops_inside + drops_outside) as f64 / NTSC_FIELD_BB as f64) as f32;
    let doc_frac_err = (res.doc_fraction - expected_doc_frac).abs();

    println!(
        "e2e_zero_mid_readback: carrier={:.4} sync={sync_mean:.2} black={black_mean:.2} \
         white={white_mean:.2} swing={swing:.2} burst_rms={burst_rms:.4} chroma_rms={chroma_rms:.4} \
         tone40_chroma={chroma_tone_amp:.5} tone40_black={black_tone_amp:.5} \
         drops_in={drops_inside} drops_out={drops_outside} doc_frac={:.6}",
        res.carrier_level, res.doc_fraction
    );

    assert!(
        (sync_mean - expected_sync).abs() <= SYNC_WHITE_TOL_IRE,
        "sync_mean={sync_mean:.2} expected~={expected_sync:.2}"
    );
    assert!(
        (white_mean - expected_white).abs() <= SYNC_WHITE_TOL_IRE,
        "white_mean={white_mean:.2} expected~={expected_white:.2}"
    );
    assert!(
        (120.0..=150.0).contains(&swing),
        "unexpected luma swing {swing:.2} IRE"
    );
    assert!(
        burst_rms > MIN_E2E_CUNDER_RMS,
        "expected nonzero burst chroma, got {burst_rms}"
    );
    assert!(
        chroma_rms > MIN_E2E_CUNDER_RMS,
        "expected nonzero bar chroma, got {chroma_rms}"
    );
    assert!(
        chroma_tone_amp > MIN_E2E_CUNDER_TONE_RATIO * black_tone_amp,
        "expected coherent 40*fH colour-under tone: chroma={chroma_tone_amp:.5} black={black_tone_amp:.5}"
    );
    assert!(
        drops_inside >= 120,
        "expected DOC event >= 120 BB samples inside injected void [{win_lo}..{win_hi}), got {drops_inside}"
    );
    assert_eq!(
        drops_outside, 0,
        "unexpected DOC triggers outside injected void [{win_lo}..{win_hi}): {drops_outside}"
    );
    assert_eq!(unkilled_chroma, 0, "bb_cunder not zeroed during dropout");
    assert!(
        doc_frac_err <= DOC_FRAC_TOL,
        "doc_fraction mismatch gpu={} expected={expected_doc_frac}",
        res.doc_fraction
    );
}
