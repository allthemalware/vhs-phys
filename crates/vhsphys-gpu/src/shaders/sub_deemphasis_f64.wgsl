// Nonlinear VHS sub-deemphasis solver via block Schwarz overlap-save
// with (CHUNK_M + 1)-padded cooperative LDS staging, mode-specialized entry points,
// native IEEE-754 f64 arithmetic when SHADER_F64 is enabled, and a sequential fallback.

const WG_SIZE: u32 = 64u;
const CHUNK_M: u32 = 32u;
// +1 padding eliminates 32-bank LDS conflicts when lanes stride across rows.
const TILE_STRIDE: u32 = 33u;
const NUM_TEAMS: u32 = 2u;
const TEAM_SIZE: u32 = 32u;
const TEAM_SHIFT: u32 = 5u;
const LANE_MASK: u32 = 31u;
// 64 * 33 floats = 8,448 bytes (<= 16,384 byte default workgroup storage limit).
const LDS_WORDS: u32 = 2112u;

const INIT_ZERO: u32 = 0u;
const INIT_SETTLED_HOST: u32 = 1u;
const INIT_SETTLED_FROM: u32 = 2u;

struct Params {
    len: u32,
    num_blocks: u32,
    block_size: u32,
    overlap_w: u32,
    init_mode: u32,
    scalar_index: u32,
    has_lp: u32,
    has_post_hp: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
    clip_two_clip: vec2<f64>,
    half_c1_half_d: vec2<f64>,
    half_kappa_e0: vec2<f64>,
    alpha_beta: vec2<f64>,
    half_d_alpha_beta: vec2<f64>,
    half_m0_m1: vec2<f64>,
    at00_at01: vec2<f64>,
    at10_at11: vec2<f64>,
    bt0_bt1: vec2<f64>,
    unit_z0_half_rest: vec2<f64>,
    init_z0_half_rest: vec2<f64>,
}

struct BaseInit {
    z0: f64,
    half_rest: f64,
}

struct LimiterSolve {
    u: f64,
    two_clip_a: f64,
    s: f64,
    b_plus: f64,
    is_neg: bool,
}

struct StateS1 {
    z0: f64,
    half_rest: f64,
    u: f64,
}

struct StateS2 {
    z0: f64,
    z1: f64,
    half_rest: f64,
    u: f64,
}

struct StateS1Post {
    z0: f64,
    q: f64,
    half_rest: f64,
    u: f64,
}

struct StateS2Post {
    z0: f64,
    z1: f64,
    q: f64,
    half_rest: f64,
    u: f64,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> scalar_buf: array<f32>;

var<workgroup> lds: array<f32, LDS_WORDS>;

fn settle_base(y0: f64) -> BaseInit {
    let z0 = params.unit_z0_half_rest.x * y0;
    let half_rest = params.unit_z0_half_rest.y * y0;
    return BaseInit(z0, half_rest);
}

fn init_block_base(i_start: u32) -> BaseInit {
    if i_start > 0u {
        return settle_base(f64(src[i_start]));
    }
    if params.init_mode == INIT_ZERO {
        return BaseInit(0.0lf, 0.0lf);
    }
    if params.init_mode == INIT_SETTLED_HOST {
        return BaseInit(params.init_z0_half_rest.x, params.init_z0_half_rest.y);
    }
    return settle_base(f64(scalar_buf[params.scalar_index]));
}

fn solve_limiter_input(y: f64, half_rest: f64, u_prev: f64) -> LimiterSolve {
    let half_w = fma(params.half_c1_half_d.y, y, fma(params.half_kappa_e0.x, u_prev, half_rest));
    let is_neg = half_w < 0.0lf;
    let a = abs(half_w);
    let b = params.half_c1_half_d.x - a;
    let b_plus = params.half_c1_half_d.x + a;
    let two_clip_a = params.clip_two_clip.y * a;
    let s = sqrt(fma(b, b, two_clip_a));

    var u_mag: f64;
    if b >= 0.0lf {
        u_mag = two_clip_a / (s + b);
    } else {
        u_mag = s - b;
    }
    let u = select(u_mag, -u_mag, is_neg);
    return LimiterSolve(u, two_clip_a, s, b_plus, is_neg);
}

// Compute L(u) = (2 * clip * a) / (s + half_c1 + a) directly from limiter radicals.
fn eval_limiter(sol: LimiterSolve) -> f64 {
    let l_mag = sol.two_clip_a / (sol.s + sol.b_plus);
    return select(l_mag, -l_mag, sol.is_neg);
}

fn emit_no_post(y: f64, l_val: f64) -> f32 {
    return f32(y - l_val);
}

fn emit_with_post(y: f64, q: f64, l_val: f64) -> f32 {
    return f32(y - q - params.half_kappa_e0.y * l_val);
}

// ============================================================
// Mode-specialized per-sample recurrences
// ============================================================

fn step_s1_warmup(st: ptr<function, StateS1>, y: f64) {
    let sol = solve_limiter_input(y, (*st).half_rest, (*st).u);
    (*st).half_rest = params.half_m0_m1.x * (*st).z0;
    (*st).z0 = fma(params.at00_at01.x, (*st).z0, params.bt0_bt1.x * sol.u);
    (*st).u = sol.u;
}

fn step_s1_emit(st: ptr<function, StateS1>, y: f64) -> f32 {
    let sol = solve_limiter_input(y, (*st).half_rest, (*st).u);
    let l_val = eval_limiter(sol);
    let out_y = emit_no_post(y, l_val);
    (*st).half_rest = params.half_m0_m1.x * (*st).z0;
    (*st).z0 = fma(params.at00_at01.x, (*st).z0, params.bt0_bt1.x * sol.u);
    (*st).u = sol.u;
    return out_y;
}

fn step_s2_warmup(st: ptr<function, StateS2>, y: f64) {
    let sol = solve_limiter_input(y, (*st).half_rest, (*st).u);
    let z0 = (*st).z0;
    let z1 = (*st).z1;
    (*st).half_rest = fma(params.half_m0_m1.x, z0, params.half_m0_m1.y * z1);
    (*st).z0 = fma(params.at00_at01.x, z0, fma(params.at00_at01.y, z1, params.bt0_bt1.x * sol.u));
    (*st).z1 = fma(params.at10_at11.x, z0, fma(params.at10_at11.y, z1, params.bt0_bt1.y * sol.u));
    (*st).u = sol.u;
}

fn step_s2_emit(st: ptr<function, StateS2>, y: f64) -> f32 {
    let sol = solve_limiter_input(y, (*st).half_rest, (*st).u);
    let l_val = eval_limiter(sol);
    let out_y = emit_no_post(y, l_val);
    let z0 = (*st).z0;
    let z1 = (*st).z1;
    (*st).half_rest = fma(params.half_m0_m1.x, z0, params.half_m0_m1.y * z1);
    (*st).z0 = fma(params.at00_at01.x, z0, fma(params.at00_at01.y, z1, params.bt0_bt1.x * sol.u));
    (*st).z1 = fma(params.at10_at11.x, z0, fma(params.at10_at11.y, z1, params.bt0_bt1.y * sol.u));
    (*st).u = sol.u;
    return out_y;
}

fn step_s1_post_core(st: ptr<function, StateS1Post>, y: f64) -> f64 {
    let sol = solve_limiter_input(y, (*st).half_rest, (*st).u);
    let l_val = eval_limiter(sol);
    let mz = params.half_m0_m1.x * (*st).z0;
    (*st).half_rest = fma(-params.half_d_alpha_beta.y, (*st).q, fma(-params.half_d_alpha_beta.x, l_val, mz));
    (*st).q = fma(params.alpha_beta.y, (*st).q, params.alpha_beta.x * l_val);
    (*st).z0 = fma(params.at00_at01.x, (*st).z0, params.bt0_bt1.x * sol.u);
    (*st).u = sol.u;
    return l_val;
}

fn step_s1_post_warmup(st: ptr<function, StateS1Post>, y: f64) {
    let _unused = step_s1_post_core(st, y);
}

fn step_s1_post_emit(st: ptr<function, StateS1Post>, y: f64) -> f32 {
    let q_prev = (*st).q;
    let l_val = step_s1_post_core(st, y);
    return emit_with_post(y, q_prev, l_val);
}

fn step_s2_post_core(st: ptr<function, StateS2Post>, y: f64) -> f64 {
    let sol = solve_limiter_input(y, (*st).half_rest, (*st).u);
    let l_val = eval_limiter(sol);
    let z0 = (*st).z0;
    let z1 = (*st).z1;
    let mz = fma(params.half_m0_m1.x, z0, params.half_m0_m1.y * z1);
    (*st).half_rest = fma(-params.half_d_alpha_beta.y, (*st).q, fma(-params.half_d_alpha_beta.x, l_val, mz));
    (*st).q = fma(params.alpha_beta.y, (*st).q, params.alpha_beta.x * l_val);
    (*st).z0 = fma(params.at00_at01.x, z0, fma(params.at00_at01.y, z1, params.bt0_bt1.x * sol.u));
    (*st).z1 = fma(params.at10_at11.x, z0, fma(params.at10_at11.y, z1, params.bt0_bt1.y * sol.u));
    (*st).u = sol.u;
    return l_val;
}

fn step_s2_post_warmup(st: ptr<function, StateS2Post>, y: f64) {
    let _unused = step_s2_post_core(st, y);
}

fn step_s2_post_emit(st: ptr<function, StateS2Post>, y: f64) -> f32 {
    let q_prev = (*st).q;
    let l_val = step_s2_post_core(st, y);
    return emit_with_post(y, q_prev, l_val);
}

// ============================================================
// Cooperative coalesced LDS staging
// ============================================================

fn stage_warmup_chunk(wg_base: u32, team: u32, lane: u32, chunk_idx: u32) {
    var row_out_start = (wg_base + team) * params.block_size;
    var signed_idx = i32(row_out_start) - i32(params.overlap_w)
        + i32(chunk_idx * CHUNK_M + lane);
    var lds_idx = team * TILE_STRIDE + lane;
    let step_samples = NUM_TEAMS * params.block_size;
    let step_signed = i32(step_samples);
    let step_lds = NUM_TEAMS * TILE_STRIDE;

    for (var pair = 0u; pair < TEAM_SIZE; pair = pair + 1u) {
        var v = 0.0;
        if row_out_start < params.len && signed_idx >= 0 && u32(signed_idx) < params.len {
            v = src[u32(signed_idx)];
        }
        lds[lds_idx] = v;
        row_out_start += step_samples;
        signed_idx += step_signed;
        lds_idx += step_lds;
    }
}

fn stage_output_chunk(wg_base: u32, team: u32, lane: u32, chunk_idx: u32) {
    var g_idx = (wg_base + team) * params.block_size + chunk_idx * CHUNK_M + lane;
    var lds_idx = team * TILE_STRIDE + lane;
    let step_samples = NUM_TEAMS * params.block_size;
    let step_lds = NUM_TEAMS * TILE_STRIDE;

    for (var pair = 0u; pair < TEAM_SIZE; pair = pair + 1u) {
        var v = 0.0;
        if g_idx < params.len {
            v = src[g_idx];
        }
        lds[lds_idx] = v;
        g_idx += step_samples;
        lds_idx += step_lds;
    }
}

fn store_output_chunk(wg_base: u32, team: u32, lane: u32, chunk_idx: u32) {
    var g_idx = (wg_base + team) * params.block_size + chunk_idx * CHUNK_M + lane;
    var lds_idx = team * TILE_STRIDE + lane;
    let step_samples = NUM_TEAMS * params.block_size;
    let step_lds = NUM_TEAMS * TILE_STRIDE;

    for (var pair = 0u; pair < TEAM_SIZE; pair = pair + 1u) {
        if g_idx < params.len {
            dst[g_idx] = lds[lds_idx];
        }
        g_idx += step_samples;
        lds_idx += step_lds;
    }
}

// ============================================================
// Specialized Schwarz compute entry points
// ============================================================

@compute @workgroup_size(WG_SIZE, 1, 1)
fn schwarz_s1(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let wg_base = wg_id.x * WG_SIZE;
    let t = wg_base + lid;
    let active_block = t < params.num_blocks;
    let out_start = t * params.block_size;
    let out_end = min(params.len, out_start + params.block_size);
    let i_start = select(0u, out_start - params.overlap_w, out_start > params.overlap_w);

    var st = StateS1(0.0lf, 0.0lf, 0.0lf);
    if active_block {
        let base_init = init_block_base(i_start);
        st = StateS1(base_init.z0, base_init.half_rest, 0.0lf);
    }

    let team = lid >> TEAM_SHIFT;
    let lane = lid & LANE_MASK;
    let row_base = lid * TILE_STRIDE;

    let num_warm_chunks = params.overlap_w / CHUNK_M;
    for (var c = 0u; c < num_warm_chunks; c = c + 1u) {
        stage_warmup_chunk(wg_base, team, lane, c);
        workgroupBarrier();

        let my_signed_base = i32(out_start) - i32(params.overlap_w) + i32(c * CHUNK_M);
        if active_block && my_signed_base >= i32(i_start) {
            for (var m = 0u; m < CHUNK_M; m = m + 1u) {
                step_s1_warmup(&st, f64(lds[row_base + m]));
            }
        } else if active_block && my_signed_base + i32(CHUNK_M) > i32(i_start) {
            for (var m = 0u; m < CHUNK_M; m = m + 1u) {
                if my_signed_base + i32(m) >= i32(i_start) {
                    step_s1_warmup(&st, f64(lds[row_base + m]));
                }
            }
        }
        workgroupBarrier();
    }

    let num_out_chunks = params.block_size / CHUNK_M;
    for (var c = 0u; c < num_out_chunks; c = c + 1u) {
        stage_output_chunk(wg_base, team, lane, c);
        workgroupBarrier();

        let my_chunk_start = out_start + c * CHUNK_M;
        if active_block && my_chunk_start < out_end {
            let valid_m = min(CHUNK_M, out_end - my_chunk_start);
            for (var m = 0u; m < valid_m; m = m + 1u) {
                let idx = row_base + m;
                lds[idx] = step_s1_emit(&st, f64(lds[idx]));
            }
        }
        workgroupBarrier();

        store_output_chunk(wg_base, team, lane, c);
        if c + 1u < num_out_chunks {
            workgroupBarrier();
        }
    }
}

@compute @workgroup_size(WG_SIZE, 1, 1)
fn schwarz_s2(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let wg_base = wg_id.x * WG_SIZE;
    let t = wg_base + lid;
    let active_block = t < params.num_blocks;
    let out_start = t * params.block_size;
    let out_end = min(params.len, out_start + params.block_size);
    let i_start = select(0u, out_start - params.overlap_w, out_start > params.overlap_w);

    var st = StateS2(0.0lf, 0.0lf, 0.0lf, 0.0lf);
    if active_block {
        let base_init = init_block_base(i_start);
        st = StateS2(base_init.z0, 0.0lf, base_init.half_rest, 0.0lf);
    }

    let team = lid >> TEAM_SHIFT;
    let lane = lid & LANE_MASK;
    let row_base = lid * TILE_STRIDE;

    let num_warm_chunks = params.overlap_w / CHUNK_M;
    for (var c = 0u; c < num_warm_chunks; c = c + 1u) {
        stage_warmup_chunk(wg_base, team, lane, c);
        workgroupBarrier();

        let my_signed_base = i32(out_start) - i32(params.overlap_w) + i32(c * CHUNK_M);
        if active_block && my_signed_base >= i32(i_start) {
            for (var m = 0u; m < CHUNK_M; m = m + 1u) {
                step_s2_warmup(&st, f64(lds[row_base + m]));
            }
        } else if active_block && my_signed_base + i32(CHUNK_M) > i32(i_start) {
            for (var m = 0u; m < CHUNK_M; m = m + 1u) {
                if my_signed_base + i32(m) >= i32(i_start) {
                    step_s2_warmup(&st, f64(lds[row_base + m]));
                }
            }
        }
        workgroupBarrier();
    }

    let num_out_chunks = params.block_size / CHUNK_M;
    for (var c = 0u; c < num_out_chunks; c = c + 1u) {
        stage_output_chunk(wg_base, team, lane, c);
        workgroupBarrier();

        let my_chunk_start = out_start + c * CHUNK_M;
        if active_block && my_chunk_start < out_end {
            let valid_m = min(CHUNK_M, out_end - my_chunk_start);
            for (var m = 0u; m < valid_m; m = m + 1u) {
                let idx = row_base + m;
                lds[idx] = step_s2_emit(&st, f64(lds[idx]));
            }
        }
        workgroupBarrier();

        store_output_chunk(wg_base, team, lane, c);
        if c + 1u < num_out_chunks {
            workgroupBarrier();
        }
    }
}

@compute @workgroup_size(WG_SIZE, 1, 1)
fn schwarz_s1_post(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let wg_base = wg_id.x * WG_SIZE;
    let t = wg_base + lid;
    let active_block = t < params.num_blocks;
    let out_start = t * params.block_size;
    let out_end = min(params.len, out_start + params.block_size);
    let i_start = select(0u, out_start - params.overlap_w, out_start > params.overlap_w);

    var st = StateS1Post(0.0lf, 0.0lf, 0.0lf, 0.0lf);
    if active_block {
        let base_init = init_block_base(i_start);
        st = StateS1Post(base_init.z0, 0.0lf, base_init.half_rest, 0.0lf);
    }

    let team = lid >> TEAM_SHIFT;
    let lane = lid & LANE_MASK;
    let row_base = lid * TILE_STRIDE;

    let num_warm_chunks = params.overlap_w / CHUNK_M;
    for (var c = 0u; c < num_warm_chunks; c = c + 1u) {
        stage_warmup_chunk(wg_base, team, lane, c);
        workgroupBarrier();

        let my_signed_base = i32(out_start) - i32(params.overlap_w) + i32(c * CHUNK_M);
        if active_block && my_signed_base >= i32(i_start) {
            for (var m = 0u; m < CHUNK_M; m = m + 1u) {
                step_s1_post_warmup(&st, f64(lds[row_base + m]));
            }
        } else if active_block && my_signed_base + i32(CHUNK_M) > i32(i_start) {
            for (var m = 0u; m < CHUNK_M; m = m + 1u) {
                if my_signed_base + i32(m) >= i32(i_start) {
                    step_s1_post_warmup(&st, f64(lds[row_base + m]));
                }
            }
        }
        workgroupBarrier();
    }

    let num_out_chunks = params.block_size / CHUNK_M;
    for (var c = 0u; c < num_out_chunks; c = c + 1u) {
        stage_output_chunk(wg_base, team, lane, c);
        workgroupBarrier();

        let my_chunk_start = out_start + c * CHUNK_M;
        if active_block && my_chunk_start < out_end {
            let valid_m = min(CHUNK_M, out_end - my_chunk_start);
            for (var m = 0u; m < valid_m; m = m + 1u) {
                let idx = row_base + m;
                lds[idx] = step_s1_post_emit(&st, f64(lds[idx]));
            }
        }
        workgroupBarrier();

        store_output_chunk(wg_base, team, lane, c);
        if c + 1u < num_out_chunks {
            workgroupBarrier();
        }
    }
}

@compute @workgroup_size(WG_SIZE, 1, 1)
fn schwarz_s2_post(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let wg_base = wg_id.x * WG_SIZE;
    let t = wg_base + lid;
    let active_block = t < params.num_blocks;
    let out_start = t * params.block_size;
    let out_end = min(params.len, out_start + params.block_size);
    let i_start = select(0u, out_start - params.overlap_w, out_start > params.overlap_w);

    var st = StateS2Post(0.0lf, 0.0lf, 0.0lf, 0.0lf, 0.0lf);
    if active_block {
        let base_init = init_block_base(i_start);
        st = StateS2Post(base_init.z0, 0.0lf, 0.0lf, base_init.half_rest, 0.0lf);
    }

    let team = lid >> TEAM_SHIFT;
    let lane = lid & LANE_MASK;
    let row_base = lid * TILE_STRIDE;

    let num_warm_chunks = params.overlap_w / CHUNK_M;
    for (var c = 0u; c < num_warm_chunks; c = c + 1u) {
        stage_warmup_chunk(wg_base, team, lane, c);
        workgroupBarrier();

        let my_signed_base = i32(out_start) - i32(params.overlap_w) + i32(c * CHUNK_M);
        if active_block && my_signed_base >= i32(i_start) {
            for (var m = 0u; m < CHUNK_M; m = m + 1u) {
                step_s2_post_warmup(&st, f64(lds[row_base + m]));
            }
        } else if active_block && my_signed_base + i32(CHUNK_M) > i32(i_start) {
            for (var m = 0u; m < CHUNK_M; m = m + 1u) {
                if my_signed_base + i32(m) >= i32(i_start) {
                    step_s2_post_warmup(&st, f64(lds[row_base + m]));
                }
            }
        }
        workgroupBarrier();
    }

    let num_out_chunks = params.block_size / CHUNK_M;
    for (var c = 0u; c < num_out_chunks; c = c + 1u) {
        stage_output_chunk(wg_base, team, lane, c);
        workgroupBarrier();

        let my_chunk_start = out_start + c * CHUNK_M;
        if active_block && my_chunk_start < out_end {
            let valid_m = min(CHUNK_M, out_end - my_chunk_start);
            for (var m = 0u; m < valid_m; m = m + 1u) {
                let idx = row_base + m;
                lds[idx] = step_s2_post_emit(&st, f64(lds[idx]));
            }
        }
        workgroupBarrier();

        store_output_chunk(wg_base, team, lane, c);
        if c + 1u < num_out_chunks {
            workgroupBarrier();
        }
    }
}

@compute @workgroup_size(WG_SIZE, 1, 1)
fn sequential_solve(@builtin(local_invocation_id) local_id: vec3<u32>) {
    if local_id.x != 0u {
        return;
    }
    let base_init = init_block_base(0u);
    if params.has_lp != 0u {
        if params.has_post_hp != 0u {
            var st = StateS2Post(base_init.z0, 0.0lf, 0.0lf, base_init.half_rest, 0.0lf);
            for (var i = 0u; i < params.len; i = i + 1u) {
                dst[i] = step_s2_post_emit(&st, f64(src[i]));
            }
        } else {
            var st = StateS2(base_init.z0, 0.0lf, base_init.half_rest, 0.0lf);
            for (var i = 0u; i < params.len; i = i + 1u) {
                dst[i] = step_s2_emit(&st, f64(src[i]));
            }
        }
    } else if params.has_post_hp != 0u {
        var st = StateS1Post(base_init.z0, 0.0lf, base_init.half_rest, 0.0lf);
        for (var i = 0u; i < params.len; i = i + 1u) {
            dst[i] = step_s1_post_emit(&st, f64(src[i]));
        }
    } else {
        var st = StateS1(base_init.z0, base_init.half_rest, 0.0lf);
        for (var i = 0u; i < params.len; i = i + 1u) {
            dst[i] = step_s1_emit(&st, f64(src[i]));
        }
    }
}
