// Lorentzian pulse superposition by tiled spatial gather (f64 path),
// matching vhsphys_core::head::render_pulses.

const WG_SIZE: u32 = 128u;
const PI_F64: f64 = 3.1415926535897932lf;
// Exact power-of-two reciprocal of Controls STRIDE (16).
const INV_STRIDE_F64: f64 = 0.0625lf;
const SKIP_MARGIN: i32 = 60;
const SEARCH_MARGIN: i32 = 57;
const MIN_RADIUS: i32 = 16;
const MAX_RADIUS: i32 = 56;
// Outer fraction of the window half-width tapered smoothly to zero, as head::TAPER.
const TAPER: f64 = 0.25lf;

struct Params {
    n: u32,
    tr_len: u32,
    shift_int: i32,
    w_hi: i32,
    has_lateral: u32,
    warp_max_i: u32,
    dd_max_i: u32,
    mag_max_i: u32,
    lat_max_i: u32,
    w_lo: i32,
    shift_frac: f64,
    h0: f64,
    inv_um: f64,
}

struct GpuTransition {
    t_int: i32,
    t_frac: f32,
    s: i32,
    _pad: i32,
}

struct SplitPos {
    i: i32,
    f: f64,
}

struct InterpCoord {
    idx: u32,
    frac: f64,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> transitions: array<GpuTransition>;
@group(0) @binding(2) var<storage, read> ctl_warp: array<f32>;
@group(0) @binding(3) var<storage, read> ctl_dd: array<f32>;
@group(0) @binding(4) var<storage, read> ctl_mag: array<f32>;
@group(0) @binding(5) var<storage, read> lateral: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;

// Remaining span of the start search [0] and the end search [1]: first index and length.
var<workgroup> wg_span_lo: array<u32, 2>;
var<workgroup> wg_span_len: array<u32, 2>;
var<workgroup> wg_cand_start: u32;
var<workgroup> wg_cand_end: u32;
var<workgroup> sh_tc_int: array<i32, WG_SIZE>;
var<workgroup> sh_tc_frac: array<f64, WG_SIZE>;
var<workgroup> sh_c: array<f64, WG_SIZE>;
var<workgroup> sh_h2: array<f64, WG_SIZE>;
var<workgroup> sh_r: array<i32, WG_SIZE>;
var<workgroup> sh_inv_taper: array<f64, WG_SIZE>;

fn compute_tt(t_int: i32, t_frac: f32) -> SplitPos {
    let sum_frac = f64(t_frac) + params.shift_frac;
    var carry = floor(sum_frac);
    var frac = sum_frac - carry;
    // Guard against rounding to 1.0 so fraction stays strictly in [0, 1).
    if frac >= 1.0lf {
        carry = carry + 1.0lf;
        frac = 0.0lf;
    }
    return SplitPos(t_int + params.shift_int + i32(carry), frac);
}

fn controls_coord(tt_int: i32, tt_frac: f64, max_i: u32) -> InterpCoord {
    if tt_int < 0 {
        return InterpCoord(0u, 0.0lf);
    }
    let q = u32(tt_int) >> 4u;
    if q <= max_i {
        let rem = u32(tt_int) & 15u;
        return InterpCoord(q, (f64(rem) + tt_frac) * INV_STRIDE_F64);
    }
    let diff = tt_int - i32(max_i << 4u);
    return InterpCoord(max_i, (f64(diff) + tt_frac) * INV_STRIDE_F64);
}

fn sample_control(arr_a: f32, arr_b: f32, frac: f64) -> f64 {
    return f64(arr_a + (arr_b - arr_a) * f32(frac));
}

// Rounds of the lane-parallel search: each divides the span by the workgroup size, so
// four cover any transition count up to 2^28.
const SEARCH_ROUNDS: u32 = 4u;

// Whole-sample time of transition `k` after the track shift.
fn transition_sample(k: u32) -> i32 {
    let tr = transitions[k];
    return compute_tt(tr.t_int, tr.t_frac).i;
}

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let tile_a = i32(wg_id.x * WG_SIZE);
    let tile_b = min(tile_a + i32(WG_SIZE), i32(params.n));

    // A transition at t lands at t + warp with warp in [w_lo, w_hi], so the ones that
    // can reach this tile lie between these two bounds. The transition times rise
    // monotonically, so both ends of the candidate range are found by search; the warp
    // itself may be non-monotonic.
    let lo_bound = tile_a - SEARCH_MARGIN - params.w_hi - 1;
    let hi_bound = tile_b + SEARCH_MARGIN - params.w_lo + 1;

    // Both searches look for the first transition whose whole-sample time reaches a
    // bound (`lo_bound` for the start, `hi_bound + 1` for the end). Every lane probes one
    // point of the remaining span per round and the lane that brackets the answer
    // narrows the span, so the span shrinks by the workgroup size each round where a
    // single lane halving it would need some seventeen steps per search.
    if local_id.x == 0u {
        wg_span_lo[0] = 0u;
        wg_span_len[0] = params.tr_len;
        wg_span_lo[1] = 0u;
        wg_span_len[1] = params.tr_len;
    }
    workgroupBarrier();

    for (var round = 0u; round < SEARCH_ROUNDS; round = round + 1u) {
        for (var which = 0u; which < 2u; which = which + 1u) {
            let bound = select(hi_bound + 1, lo_bound, which == 0u);
            let lo = wg_span_lo[which];
            let len = wg_span_len[which];
            let end = lo + len;
            let step = max((len + WG_SIZE - 1u) / WG_SIZE, 1u);
            let p = lo + local_id.x * step;
            let p_next = p + step;
            let before = p < end && transition_sample(p) < bound;
            let next_before = local_id.x + 1u < WG_SIZE
                && p_next < end
                && transition_sample(p_next) < bound;
            if local_id.x == 0u && !before {
                wg_span_len[which] = 0u;
            } else if before && !next_before {
                wg_span_lo[which] = p + 1u;
                wg_span_len[which] = min(p_next, end) - (p + 1u);
            }
        }
        workgroupBarrier();
    }

    if local_id.x == 0u {
        wg_cand_start = wg_span_lo[0];
        wg_cand_end = wg_span_lo[1];
    }

    workgroupBarrier();

    let c_start = wg_cand_start;
    let c_end = wg_cand_end;
    let gid = wg_id.x * WG_SIZE + local_id.x;
    let in_bounds = gid < params.n;
    let sample_i = i32(gid);
    var acc = 0.0lf;

    var base = c_start;
    loop {
        if base >= c_end {
            break;
        }
        let k = base + local_id.x;
        if k < c_end {
            let tr = transitions[k];
            let tt = compute_tt(tr.t_int, tr.t_frac);
            let n_i32 = i32(params.n);
            let out_of_range = (tt.i < -SKIP_MARGIN)
                || (tt.i > n_i32 + SKIP_MARGIN)
                || (tt.i == n_i32 + SKIP_MARGIN && tt.f > 0.0lf);

            var r_out: i32 = -1;
            if !out_of_range {
                let mag_c = controls_coord(tt.i, tt.f, params.mag_max_i);
                let mag = sample_control(ctl_mag[mag_c.idx], ctl_mag[mag_c.idx + 1u], mag_c.frac);

                var w = 1.0lf;
                if params.has_lateral != 0u {
                    let lat_c = controls_coord(tt.i, tt.f, params.lat_max_i);
                    w = sample_control(lateral[lat_c.idx], lateral[lat_c.idx + 1u], lat_c.frac);
                }

                let amp = 2.0lf * f64(tr.s) * mag * w;
                if amp != 0.0lf {
                    let warp_c = controls_coord(tt.i, tt.f, params.warp_max_i);
                    let warp = sample_control(ctl_warp[warp_c.idx], ctl_warp[warp_c.idx + 1u], warp_c.frac);
                    let w_floor = floor(warp);
                    let w_frac = warp - w_floor;
                    let tc_sum_frac = tt.f + w_frac;
                    var tc_carry = floor(tc_sum_frac);
                    var tc_frac = tc_sum_frac - tc_carry;
                    if tc_frac >= 1.0lf {
                        tc_carry = tc_carry + 1.0lf;
                        tc_frac = 0.0lf;
                    }
                    let tc_int = tt.i + i32(w_floor) + i32(tc_carry);

                    let dd_c = controls_coord(tt.i, tt.f, params.dd_max_i);
                    let dd = sample_control(ctl_dd[dd_c.idx], ctl_dd[dd_c.idx + 1u], dd_c.frac);
                    let h = params.h0 + dd * params.inv_um;
                    let r = clamp(i32(8.0f * f32(h)), MIN_RADIUS, MAX_RADIUS);

                    if tc_int + r >= tile_a && tc_int - r < tile_b {
                        sh_tc_int[local_id.x] = tc_int;
                        sh_tc_frac[local_id.x] = tc_frac;
                        sh_c[local_id.x] = (amp * h) / PI_F64;
                        sh_h2[local_id.x] = h * h;
                        sh_inv_taper[local_id.x] = 1.0lf / (TAPER * f64(r));
                        r_out = r;
                    }
                }
            }
            sh_r[local_id.x] = r_out;
        }

        workgroupBarrier();

        let count = min(WG_SIZE, c_end - base);
        if in_bounds {
            for (var j = 0u; j < count; j = j + 1u) {
                let r = sh_r[j];
                if r >= 0 {
                    let d = sample_i - sh_tc_int[j];
                    if d >= -r && d <= r {
                        let x = f64(d) - sh_tc_frac[j];
                        // weight 1 inside (1 - TAPER) r, falling smoothly to 0 at r
                        let u = clamp((f64(r) - abs(x)) * sh_inv_taper[j], 0.0lf, 1.0lf);
                        acc = acc + sh_c[j] / (sh_h2[j] + x * x) * (u * u * (3.0lf - 2.0lf * u));
                    }
                }
            }
        }

        workgroupBarrier();
        base = base + WG_SIZE;
    }

    if in_bounds {
        out[gid] = f32(f64(out[gid]) + acc);
    }
}
