#![forbid(unsafe_code)]
//! GPU compute kernels for vhsphys-core.

/// Maximum number of samples accepted by any kernel dispatch.
pub const MAX_LEN: usize = 1 << 22;

pub mod agc_doc;
pub mod boxcar;
pub mod camera;
pub mod context;
pub mod crt;
pub mod deck_ops;
pub mod decode;
pub mod discriminator;
pub mod fir;
pub mod iir;
pub mod interference;
pub(crate) mod math_f64;
pub mod playback;
pub mod profile;
pub mod pulse;
pub mod record;
pub mod sub_deemphasis;

pub use agc_doc::{AgcKernel, AgcParams, AgcWorkspace, DocKernel, DocParams, DocWorkspace};
pub use boxcar::{Boxcar, BoxcarWorkspace, azimuth_window};
pub use camera::{
    BasebandGpu, BasebandOut, CameraConfig, CameraLayout, CameraProcessing, CameraStripeAlignment,
    CameraTargetSignal, CameraTubeGpu, CameraVideoOut,
};
pub use context::{Gpu, GpuError};
pub use deck_ops::{
    DeckOps, HeadNoiseParams, NoiseKey, ProdToIreParams, ReduceOp, SupplyDisturbanceParams,
    contour_delay_samples, contour_fade_len, contour_is_active,
};
pub use discriminator::Discriminator;
pub use fir::Fir;
pub use iir::{BiquadCoeffs, IirCascade, IirWorkspace, Initial, SectionState, butter_hp, butter_lp};
pub use interference::{RfPickupKernel, head_signal_gain};
pub use playback::{
    DeckConfig, FieldOutput, HeadConfig, PlaybackConfig, SupplyConfig, TapeSpeedMode, TrackData,
    TrackSource, VideoStandard, VramPlaybackEngine, VramUsage, convert_ntsc_transitions,
    convert_pal_transitions,
};
pub use pulse::{GpuTransition, PulseControls, PulseParams, PulseRenderer};
pub use record::{RecordConfig, RecordKernel, RecordWorkspace, unpack_transition};
pub use sub_deemphasis::{SubDeemphasisAnalysis, SubDeemphasisGpu, SubDeemphasisParams};
