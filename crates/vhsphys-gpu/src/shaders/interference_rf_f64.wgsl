// RF head-lead interference pickup kernels using native IEEE-754 binary64 arithmetic
// when SHADER_F64 is available. Expects `math_f64.wgsl` to be prepended ahead of this module.

const WG_SIZE: u32 = 256u;

// Radio modulation selectors matching host RadioUniform::mode.
const RADIO_MODE_CW: u32 = 1u;
const RADIO_MODE_AM: u32 = 2u;
const RADIO_MODE_SSB: u32 = 3u;

// Programme partial count matching vhsphys_core::interference::PROGRAM_PARTIALS.
const NUM_PARTIALS: u32 = 10u;

struct ToneF64 {
    // (phi0, step_hi) where step_hi has 24 significant bits so k * step_hi is exact in f64.
    v0: vec2<f64>,
    // (step_lo, amp)
    v1: vec2<f64>,
}

struct RadioParamsF64 {
    len: u32,
    mode: u32,
    num_tones: u32,
    _pad0: u32,
    amp_scale: f64,
    depth: f64,
    tones: array<ToneF64, 11>,
}

struct DimmerParamsF64 {
    total_samples: u32,
    num_spans: u32,
    _pad0: u32,
    _pad1: u32,
    dimmer_scale: f64,
    inv_tau_samples: f64,
    ring_step_hi: f64,
    ring_step_lo: f64,
}

struct DimmerSpan {
    lo_rel: u32,
    hi_rel: u32,
    prefix_start: u32,
    ev_start: u32,
    ev_end: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

struct DimmerEventF64 {
    lo_rel: u32,
    hi_rel: u32,
    _pad0: u32,
    _pad1: u32,
    sign_step: f64,
    neg_rel: f64,
    ring_phi0: f64,
    _pad2: f64,
}

@group(0) @binding(0) var<uniform> radio_params: RadioParamsF64;
@group(0) @binding(1) var<storage, read_write> rf_buf: array<f32>;
@group(0) @binding(2) var<uniform> dimmer_params: DimmerParamsF64;
@group(0) @binding(3) var<storage, read> dimmer_spans: array<DimmerSpan>;
@group(0) @binding(4) var<storage, read> dimmer_events: array<DimmerEventF64>;
// What the host evaluated for the track, added in place of the kernels above while a lane moves what they read.
@group(0) @binding(5) var<storage, read> host_pickup: array<f32>;

fn eval_step_cycles_f64(k: u32, step_hi: f64, step_lo: f64) -> f64 {
    let fk = f64(k);
    let hi_prod = fk * step_hi;
    let hi_frac = hi_prod - floor(hi_prod);
    let cyc = hi_frac + fk * step_lo;
    return cyc - floor(cyc);
}

fn eval_tone_cycles_f64(k: u32, tone: ToneF64) -> f64 {
    let step = eval_step_cycles_f64(k, tone.v0.y, tone.v1.x);
    let cyc = tone.v0.x + step;
    return cyc - floor(cyc);
}

@compute @workgroup_size(WG_SIZE)
fn radio_pickup(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= radio_params.len {
        return;
    }

    var sig: f64 = 0.0lf;

    if radio_params.mode == RADIO_MODE_CW {
        let cyc = eval_tone_cycles_f64(i, radio_params.tones[0u]);
        sig = cos_2pi_f64(cyc);
    } else if radio_params.mode == RADIO_MODE_AM {
        let cyc_c = eval_tone_cycles_f64(i, radio_params.tones[0u]);
        let carrier = cos_2pi_f64(cyc_c);
        var even: f64 = 0.0lf;
        var odd: f64 = 0.0lf;
        for (var k: u32 = 0u; k < NUM_PARTIALS; k = k + 2u) {
            let t_e = radio_params.tones[1u + k];
            let cyc_e = eval_tone_cycles_f64(i, t_e);
            even = even + t_e.v1.y * sin_2pi_f64(cyc_e);
            let t_o = radio_params.tones[2u + k];
            let cyc_o = eval_tone_cycles_f64(i, t_o);
            odd = odd + t_o.v1.y * sin_2pi_f64(cyc_o);
        }
        sig = (1.0lf + radio_params.depth * (even + odd)) * carrier;
    } else if radio_params.mode == RADIO_MODE_SSB {
        var even: f64 = 0.0lf;
        var odd: f64 = 0.0lf;
        for (var k: u32 = 0u; k < NUM_PARTIALS; k = k + 2u) {
            let t_e = radio_params.tones[k];
            let cyc_e = eval_tone_cycles_f64(i, t_e);
            even = even + t_e.v1.y * cos_2pi_f64(cyc_e);
            let t_o = radio_params.tones[k + 1u];
            let cyc_o = eval_tone_cycles_f64(i, t_o);
            odd = odd + t_o.v1.y * cos_2pi_f64(cyc_o);
        }
        sig = even + odd;
    }

    rf_buf[i] = f32(f64(rf_buf[i]) + radio_params.amp_scale * sig);
}

@compute @workgroup_size(WG_SIZE)
fn dimmer_pickup(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if tid >= dimmer_params.total_samples {
        return;
    }

    var lo: u32 = 0u;
    var hi: u32 = dimmer_params.num_spans - 1u;
    while lo < hi {
        let mid = lo + ((hi - lo + 1u) >> 1u);
        if dimmer_spans[mid].prefix_start <= tid {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }

    let sp = dimmer_spans[lo];
    let rel = sp.lo_rel + (tid - sp.prefix_start);
    let step_cyc = eval_step_cycles_f64(rel, dimmer_params.ring_step_hi, dimmer_params.ring_step_lo);
    let rel_f = f64(rel);

    var acc: f64 = 0.0lf;
    for (var e: u32 = sp.ev_start; e < sp.ev_end; e = e + 1u) {
        let ev = dimmer_events[e];
        if rel < ev.lo_rel || rel > ev.hi_rel {
            continue;
        }
        let age_samples = max(rel_f + ev.neg_rel, 0.0lf);
        let decay = exp_f64(-age_samples * dimmer_params.inv_tau_samples);

        let cyc_raw = ev.ring_phi0 + step_cyc;
        let cyc = cyc_raw - floor(cyc_raw);
        acc = acc + ev.sign_step * decay * sin_2pi_f64(cyc);
    }

    rf_buf[rel] = f32(f64(rf_buf[rel]) + dimmer_params.dimmer_scale * acc);
}

// Adds the pickup the host evaluated for the track onto the head signal, one sample per thread.
@compute @workgroup_size(WG_SIZE)
fn add_host_pickup(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= min(arrayLength(&host_pickup), arrayLength(&rf_buf)) {
        return;
    }
    rf_buf[i] = rf_buf[i] + host_pickup[i];
}
