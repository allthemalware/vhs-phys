// RF head-lead interference pickup kernels: zero-drift split-phase CW/AM/SSB radio
// carriers and sparse span-packed phase-cut dimmer burst ringing.

const WG_SIZE: u32 = 256u;

// Radio modulation selectors matching host RadioUniform::mode.
const RADIO_MODE_CW: u32 = 1u;
const RADIO_MODE_AM: u32 = 2u;
const RADIO_MODE_SSB: u32 = 3u;

// Programme partial count matching vhsphys_core::interference::PROGRAM_PARTIALS.
const NUM_PARTIALS: u32 = 10u;

// Bottom 12 mantissa bits cleared for exact IEEE Dekker-Veltkamp splitting.
const VELTKAMP_MASK: u32 = 0xFFFFF000u;

struct SplitTone {
    // (phi0_hi, phi0_lo, s0_hi, s0_lo)
    v0: vec4<f32>,
    // (s1_hi, s1_lo, s2_hi, s2_lo)
    v1: vec4<f32>,
    // (amp, 0, 0, 0)
    v2: vec4<f32>,
}

struct RadioParams {
    len: u32,
    mode: u32,
    num_tones: u32,
    zero_mask: u32,
    amp_scale: f32,
    depth: f32,
    tau_hi: f32,
    tau_lo: f32,
    tones: array<SplitTone, 11>,
}

struct DimmerParams {
    total_samples: u32,
    num_spans: u32,
    zero_mask: u32,
    _pad0: u32,
    dimmer_scale: f32,
    inv_tau_samples: f32,
    tau_hi: f32,
    tau_lo: f32,
    // (s0_hi, s0_lo, s1_hi, s1_lo)
    ring_s01: vec4<f32>,
    // (s2_hi, s2_lo, 0, 0)
    ring_s2: vec4<f32>,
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

struct DimmerEvent {
    lo_rel: u32,
    hi_rel: u32,
    sign_step: f32,
    _pad0: f32,
    neg_rel_hi: f32,
    neg_rel_lo: f32,
    ring_phi0_hi: f32,
    ring_phi0_lo: f32,
}

@group(0) @binding(0) var<uniform> radio_params: RadioParams;
@group(0) @binding(1) var<storage, read_write> rf_buf: array<f32>;
@group(0) @binding(2) var<uniform> dimmer_params: DimmerParams;
@group(0) @binding(3) var<storage, read> dimmer_spans: array<DimmerSpan>;
@group(0) @binding(4) var<storage, read> dimmer_events: array<DimmerEvent>;
// What the host evaluated for the track, added in place of the kernels above while a lane moves what they read.
@group(0) @binding(5) var<storage, read> host_pickup: array<f32>;

// Runtime-zero XOR prevents SPIR-V/NIR algebraic folds from collapsing (a + b) - a -> b.
fn f32_guard(x: f32, zero_mask: u32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ zero_mask);
}

fn two_sum(a: f32, b: f32, zero_mask: u32) -> vec2<f32> {
    let s = a + b;
    let s_op = f32_guard(s, zero_mask);
    let v = s_op - a;
    let v_op = f32_guard(v, zero_mask);
    let err = (a - (s_op - v_op)) + (b - v_op);
    return vec2<f32>(s, err);
}

fn split_f32(a: f32) -> vec2<f32> {
    let a_hi = bitcast<f32>(bitcast<u32>(a) & VELTKAMP_MASK);
    let a_lo = a - a_hi;
    return vec2<f32>(a_hi, a_lo);
}

fn two_prod(a: f32, b: f32, zero_mask: u32) -> vec2<f32> {
    let p = f32_guard(a * b, zero_mask);
    let sa = split_f32(a);
    let sb = split_f32(b);
    let err = ((f32_guard(sa.x * sb.x - p, zero_mask) + sa.x * sb.y) + sa.y * sb.x) + sa.y * sb.y;
    return vec2<f32>(p, err);
}

fn df_add(a: vec2<f32>, b: vec2<f32>, zero_mask: u32) -> vec2<f32> {
    let s = two_sum(a.x, b.x, zero_mask);
    let t = two_sum(a.y, b.y, zero_mask);
    let c = s.y + t.x;
    let v = two_sum(s.x, c, zero_mask);
    return two_sum(v.x, v.y + t.y, zero_mask);
}

fn df_mul(a: vec2<f32>, b: vec2<f32>, zero_mask: u32) -> vec2<f32> {
    let p = two_prod(a.x, b.x, zero_mask);
    let cross = a.x * b.y + a.y * b.x;
    return two_sum(p.x, p.y + cross, zero_mask);
}

// Evaluates fractional phase increment across a (7, 7, 8)-bit split for k < 2^22.
fn eval_step_cycles(
    k: u32,
    s0_hi: f32,
    s0_lo: f32,
    s1_hi: f32,
    s1_lo: f32,
    s2_hi: f32,
    s2_lo: f32,
    zero_mask: u32,
) -> vec2<f32> {
    let fk0 = f32(k & 127u);
    let fk1 = f32((k >> 7u) & 127u);
    let fk2 = f32(k >> 14u);

    // Every fk_j * s_j_hi product fits inside 24 mantissa bits with zero rounding.
    var cyc = two_sum(fract(fk2 * s2_hi), fk2 * s2_lo, zero_mask);
    cyc = df_add(cyc, two_sum(fract(fk1 * s1_hi), fk1 * s1_lo, zero_mask), zero_mask);
    cyc = df_add(cyc, two_sum(fract(fk0 * s0_hi), fk0 * s0_lo, zero_mask), zero_mask);
    return cyc;
}

// Reduces cycles directly into [-0.5, 0.5] so tiny negative phases avoid +1.0 rounding loss.
fn wrap_cycles_centered(cyc: vec2<f32>, zero_mask: u32) -> vec2<f32> {
    let whole = floor(cyc.x + 0.5);
    return two_sum(cyc.x - whole, cyc.y, zero_mask);
}

fn eval_tone_cycles(k: u32, tone: SplitTone, zero_mask: u32) -> vec2<f32> {
    let step = eval_step_cycles(
        k,
        tone.v0.z,
        tone.v0.w,
        tone.v1.x,
        tone.v1.y,
        tone.v1.z,
        tone.v1.w,
        zero_mask,
    );
    return wrap_cycles_centered(df_add(vec2<f32>(tone.v0.x, tone.v0.y), step, zero_mask), zero_mask);
}

fn sin_cycles_df(centered_cyc: vec2<f32>, tau_df: vec2<f32>, zero_mask: u32) -> f32 {
    let w = df_mul(centered_cyc, tau_df, zero_mask);
    return sin(w.x) + cos(w.x) * w.y;
}

fn cos_cycles_df(centered_cyc: vec2<f32>, tau_df: vec2<f32>, zero_mask: u32) -> f32 {
    let w = df_mul(centered_cyc, tau_df, zero_mask);
    return cos(w.x) - sin(w.x) * w.y;
}

@compute @workgroup_size(WG_SIZE)
fn radio_pickup(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= radio_params.len {
        return;
    }

    let zm = radio_params.zero_mask;
    let tau_df = vec2<f32>(radio_params.tau_hi, radio_params.tau_lo);
    var sig: f32 = 0.0;

    if radio_params.mode == RADIO_MODE_CW {
        let cyc = eval_tone_cycles(i, radio_params.tones[0u], zm);
        sig = cos_cycles_df(cyc, tau_df, zm);
    } else if radio_params.mode == RADIO_MODE_AM {
        let cyc_c = eval_tone_cycles(i, radio_params.tones[0u], zm);
        let carrier = cos_cycles_df(cyc_c, tau_df, zm);
        var even: f32 = 0.0;
        var odd: f32 = 0.0;
        for (var k: u32 = 0u; k < NUM_PARTIALS; k = k + 2u) {
            let t_e = radio_params.tones[1u + k];
            let cyc_e = eval_tone_cycles(i, t_e, zm);
            even = even + t_e.v2.x * sin_cycles_df(cyc_e, tau_df, zm);
            let t_o = radio_params.tones[2u + k];
            let cyc_o = eval_tone_cycles(i, t_o, zm);
            odd = odd + t_o.v2.x * sin_cycles_df(cyc_o, tau_df, zm);
        }
        sig = (1.0 + radio_params.depth * (even + odd)) * carrier;
    } else if radio_params.mode == RADIO_MODE_SSB {
        var even: f32 = 0.0;
        var odd: f32 = 0.0;
        for (var k: u32 = 0u; k < NUM_PARTIALS; k = k + 2u) {
            let t_e = radio_params.tones[k];
            let cyc_e = eval_tone_cycles(i, t_e, zm);
            even = even + t_e.v2.x * cos_cycles_df(cyc_e, tau_df, zm);
            let t_o = radio_params.tones[k + 1u];
            let cyc_o = eval_tone_cycles(i, t_o, zm);
            odd = odd + t_o.v2.x * cos_cycles_df(cyc_o, tau_df, zm);
        }
        sig = even + odd;
    }

    rf_buf[i] = rf_buf[i] + radio_params.amp_scale * sig;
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
    let zm = dimmer_params.zero_mask;
    let tau_df = vec2<f32>(dimmer_params.tau_hi, dimmer_params.tau_lo);
    let step_cyc = eval_step_cycles(
        rel,
        dimmer_params.ring_s01.x,
        dimmer_params.ring_s01.y,
        dimmer_params.ring_s01.z,
        dimmer_params.ring_s01.w,
        dimmer_params.ring_s2.x,
        dimmer_params.ring_s2.y,
        zm,
    );

    var acc: f32 = 0.0;
    let rel_df = vec2<f32>(f32(rel), 0.0);
    for (var e: u32 = sp.ev_start; e < sp.ev_end; e = e + 1u) {
        let ev = dimmer_events[e];
        if rel < ev.lo_rel || rel > ev.hi_rel {
            continue;
        }
        let age_df = df_add(rel_df, vec2<f32>(ev.neg_rel_hi, ev.neg_rel_lo), zm);
        let age_samples = max(age_df.x + age_df.y, 0.0);
        let decay = exp(-age_samples * dimmer_params.inv_tau_samples);

        let cyc_raw = df_add(vec2<f32>(ev.ring_phi0_hi, ev.ring_phi0_lo), step_cyc, zm);
        let cyc = wrap_cycles_centered(cyc_raw, zm);
        let ring_sin = sin_cycles_df(cyc, tau_df, zm);
        acc = acc + ev.sign_step * decay * ring_sin;
    }

    rf_buf[rel] = rf_buf[rel] + dimmer_params.dimmer_scale * acc;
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
