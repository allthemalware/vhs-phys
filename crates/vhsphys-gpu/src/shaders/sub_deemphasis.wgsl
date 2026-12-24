// Nonlinear VHS sub-deemphasis solver via block Schwarz overlap-save
// with (CHUNK_M + 1)-padded cooperative LDS staging, mode-specialized entry points,
// NIR-guarded FMA df32 arithmetic, and a sequential fallback.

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
    // Runtime-zero bitmask preventing compiler reassociation of two_sum and two_prod.
    zero_mask: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    // Packed df32 pairs: (first.hi, first.lo, second.hi, second.lo).
    clip_two_clip: vec4<f32>,
    half_c1_half_d: vec4<f32>,
    half_kappa_e0: vec4<f32>,
    alpha_beta: vec4<f32>,
    half_d_alpha_beta: vec4<f32>,
    half_m0_m1: vec4<f32>,
    at00_at01: vec4<f32>,
    at10_at11: vec4<f32>,
    bt0_bt1: vec4<f32>,
    unit_z0_half_rest: vec4<f32>,
    init_z0_half_rest: vec4<f32>,
}

struct BaseInit {
    z0: vec2<f32>,
    half_rest: vec2<f32>,
}

struct LimiterSolve {
    u: vec2<f32>,
    two_clip_a: vec2<f32>,
    s: vec2<f32>,
    b_plus: vec2<f32>,
    is_neg: bool,
}

struct StateS1 {
    z0: vec2<f32>,
    half_rest: vec2<f32>,
    u: vec2<f32>,
}

struct StateS2 {
    z0: vec2<f32>,
    z1: vec2<f32>,
    half_rest: vec2<f32>,
    u: vec2<f32>,
}

struct StateS1Post {
    z0: vec2<f32>,
    q: vec2<f32>,
    half_rest: vec2<f32>,
    u: vec2<f32>,
}

struct StateS2Post {
    z0: vec2<f32>,
    z1: vec2<f32>,
    q: vec2<f32>,
    half_rest: vec2<f32>,
    u: vec2<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<storage, read> scalar_buf: array<f32>;

var<workgroup> lds: array<f32, LDS_WORDS>;

fn f32_guard(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ params.zero_mask);
}

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let s_op = f32_guard(s);
    let v = s_op - a;
    let v_op = f32_guard(v);
    let e = (a - (s_op - v_op)) + (b - v_op);
    return vec2<f32>(s, e);
}

fn quick_two_sum(hi: f32, lo: f32) -> vec2<f32> {
    let s = hi + lo;
    let s_op = f32_guard(s);
    let e = lo - (s_op - hi);
    return vec2<f32>(s, e);
}

fn two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let p_op = f32_guard(p);
    let err = fma(a, b, -p_op);
    return vec2<f32>(p, err);
}

fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let t_lo = a.y + b.y;
    let s = two_sum(a.x, b.x);
    return two_sum(s.x, s.y + t_lo);
}

fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return df_add(a, vec2<f32>(-b.x, -b.y));
}

fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = two_prod(a.x, b.x);
    let lo = fma(a.x, b.y, fma(a.y, b.x, p.y));
    return quick_two_sum(p.x, lo);
}

fn df_mul_f32(a: vec2<f32>, b: f32) -> vec2<f32> {
    let p = two_prod(a.x, b);
    let lo = fma(a.y, b, p.y);
    return quick_two_sum(p.x, lo);
}

fn df_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let inv_b = 1.0 / b.x;
    let q0 = a.x * inv_b;
    let r = df_sub(a, df_mul_f32(b, q0));
    let q1 = (r.x + r.y) * inv_b;
    return quick_two_sum(q0, q1);
}

fn df_sqrt(x: vec2<f32>) -> vec2<f32> {
    if x.x <= 0.0 {
        return vec2<f32>(0.0, 0.0);
    }
    let inv_r = inverseSqrt(x.x);
    let r0 = x.x * inv_r;
    let sq = two_prod(r0, r0);
    let rem = df_sub(x, sq);
    let dr = (rem.x + rem.y) * (0.5 * inv_r);
    return quick_two_sum(r0, dr);
}

fn settle_base(y0: f32) -> BaseInit {
    let z0 = df_mul_f32(params.unit_z0_half_rest.xy, y0);
    let half_rest = df_mul_f32(params.unit_z0_half_rest.zw, y0);
    return BaseInit(z0, half_rest);
}

fn init_block_base(i_start: u32) -> BaseInit {
    if i_start > 0u {
        return settle_base(src[i_start]);
    }
    if params.init_mode == INIT_ZERO {
        return BaseInit(vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 0.0));
    }
    if params.init_mode == INIT_SETTLED_HOST {
        return BaseInit(params.init_z0_half_rest.xy, params.init_z0_half_rest.zw);
    }
    return settle_base(scalar_buf[params.scalar_index]);
}

fn solve_limiter_input(y: f32, half_rest: vec2<f32>, u_prev: vec2<f32>) -> LimiterSolve {
    let half_dy = df_mul_f32(params.half_c1_half_d.zw, y);
    let k_u = df_mul(params.half_kappa_e0.xy, u_prev);
    let half_w = df_add(df_add(half_dy, k_u), half_rest);

    let is_neg = (half_w.x < 0.0) || (half_w.x == 0.0 && half_w.y < 0.0);
    let a = select(half_w, vec2<f32>(-half_w.x, -half_w.y), is_neg);
    let b = df_sub(params.half_c1_half_d.xy, a);
    let b_plus = df_add(params.half_c1_half_d.xy, a);
    let two_clip_a = df_mul(params.clip_two_clip.zw, a);
    let s = df_sqrt(df_add(df_mul(b, b), two_clip_a));

    var u_mag: vec2<f32>;
    if b.x > 0.0 || (b.x == 0.0 && b.y >= 0.0) {
        u_mag = df_div(two_clip_a, df_add(s, b));
    } else {
        u_mag = df_sub(s, b);
    }
    let u = select(u_mag, vec2<f32>(-u_mag.x, -u_mag.y), is_neg);
    return LimiterSolve(u, two_clip_a, s, b_plus, is_neg);
}

// Compute L(u) = (2 * clip * a) / (s + half_c1 + a) directly from limiter radicals.
fn eval_limiter(sol: LimiterSolve) -> vec2<f32> {
    let l_mag = df_div(sol.two_clip_a, df_add(sol.s, sol.b_plus));
    return select(l_mag, vec2<f32>(-l_mag.x, -l_mag.y), sol.is_neg);
}

fn emit_no_post(y: f32, l_val: vec2<f32>) -> f32 {
    let x_df = df_sub(vec2<f32>(y, 0.0), l_val);
    return x_df.x + x_df.y;
}

fn emit_with_post(y: f32, q: vec2<f32>, l_val: vec2<f32>) -> f32 {
    let e0_l = df_mul(l_val, params.half_kappa_e0.zw);
    let x_df = df_sub(df_sub(vec2<f32>(y, 0.0), q), e0_l);
    return x_df.x + x_df.y;
}

// ============================================================
// Mode-specialized per-sample recurrences
// ============================================================

fn step_s1_warmup(st: ptr<function, StateS1>, y: f32) {
    let sol = solve_limiter_input(y, (*st).half_rest, (*st).u);
    (*st).half_rest = df_mul(params.half_m0_m1.xy, (*st).z0);
    (*st).z0 = df_add(
        df_mul(params.at00_at01.xy, (*st).z0),
        df_mul(params.bt0_bt1.xy, sol.u),
    );
    (*st).u = sol.u;
}

fn step_s1_emit(st: ptr<function, StateS1>, y: f32) -> f32 {
    let sol = solve_limiter_input(y, (*st).half_rest, (*st).u);
    let l_val = eval_limiter(sol);
    let out_y = emit_no_post(y, l_val);
    (*st).half_rest = df_mul(params.half_m0_m1.xy, (*st).z0);
    (*st).z0 = df_add(
        df_mul(params.at00_at01.xy, (*st).z0),
        df_mul(params.bt0_bt1.xy, sol.u),
    );
    (*st).u = sol.u;
    return out_y;
}

fn step_s2_warmup(st: ptr<function, StateS2>, y: f32) {
    let sol = solve_limiter_input(y, (*st).half_rest, (*st).u);
    let z0 = (*st).z0;
    let z1 = (*st).z1;
    (*st).half_rest = df_add(
        df_mul(params.half_m0_m1.xy, z0),
        df_mul(params.half_m0_m1.zw, z1),
    );
    (*st).z0 = df_add(
        df_add(df_mul(params.at00_at01.xy, z0), df_mul(params.at00_at01.zw, z1)),
        df_mul(params.bt0_bt1.xy, sol.u),
    );
    (*st).z1 = df_add(
        df_add(df_mul(params.at10_at11.xy, z0), df_mul(params.at10_at11.zw, z1)),
        df_mul(params.bt0_bt1.zw, sol.u),
    );
    (*st).u = sol.u;
}

fn step_s2_emit(st: ptr<function, StateS2>, y: f32) -> f32 {
    let sol = solve_limiter_input(y, (*st).half_rest, (*st).u);
    let l_val = eval_limiter(sol);
    let out_y = emit_no_post(y, l_val);
    let z0 = (*st).z0;
    let z1 = (*st).z1;
    (*st).half_rest = df_add(
        df_mul(params.half_m0_m1.xy, z0),
        df_mul(params.half_m0_m1.zw, z1),
    );
    (*st).z0 = df_add(
        df_add(df_mul(params.at00_at01.xy, z0), df_mul(params.at00_at01.zw, z1)),
        df_mul(params.bt0_bt1.xy, sol.u),
    );
    (*st).z1 = df_add(
        df_add(df_mul(params.at10_at11.xy, z0), df_mul(params.at10_at11.zw, z1)),
        df_mul(params.bt0_bt1.zw, sol.u),
    );
    (*st).u = sol.u;
    return out_y;
}

fn step_s1_post_core(st: ptr<function, StateS1Post>, y: f32) -> vec2<f32> {
    let sol = solve_limiter_input(y, (*st).half_rest, (*st).u);
    let l_val = eval_limiter(sol);
    let mz = df_mul(params.half_m0_m1.xy, (*st).z0);
    let db_q = df_mul(params.half_d_alpha_beta.zw, (*st).q);
    let da_l = df_mul(params.half_d_alpha_beta.xy, l_val);
    (*st).half_rest = df_sub(df_sub(mz, db_q), da_l);
    (*st).q = df_add(
        df_mul(params.alpha_beta.zw, (*st).q),
        df_mul(params.alpha_beta.xy, l_val),
    );
    (*st).z0 = df_add(
        df_mul(params.at00_at01.xy, (*st).z0),
        df_mul(params.bt0_bt1.xy, sol.u),
    );
    (*st).u = sol.u;
    return l_val;
}

fn step_s1_post_warmup(st: ptr<function, StateS1Post>, y: f32) {
    let _unused = step_s1_post_core(st, y);
}

fn step_s1_post_emit(st: ptr<function, StateS1Post>, y: f32) -> f32 {
    let q_prev = (*st).q;
    let l_val = step_s1_post_core(st, y);
    return emit_with_post(y, q_prev, l_val);
}

fn step_s2_post_core(st: ptr<function, StateS2Post>, y: f32) -> vec2<f32> {
    let sol = solve_limiter_input(y, (*st).half_rest, (*st).u);
    let l_val = eval_limiter(sol);
    let z0 = (*st).z0;
    let z1 = (*st).z1;
    let mz = df_add(
        df_mul(params.half_m0_m1.xy, z0),
        df_mul(params.half_m0_m1.zw, z1),
    );
    let db_q = df_mul(params.half_d_alpha_beta.zw, (*st).q);
    let da_l = df_mul(params.half_d_alpha_beta.xy, l_val);
    (*st).half_rest = df_sub(df_sub(mz, db_q), da_l);
    (*st).q = df_add(
        df_mul(params.alpha_beta.zw, (*st).q),
        df_mul(params.alpha_beta.xy, l_val),
    );
    (*st).z0 = df_add(
        df_add(df_mul(params.at00_at01.xy, z0), df_mul(params.at00_at01.zw, z1)),
        df_mul(params.bt0_bt1.xy, sol.u),
    );
    (*st).z1 = df_add(
        df_add(df_mul(params.at10_at11.xy, z0), df_mul(params.at10_at11.zw, z1)),
        df_mul(params.bt0_bt1.zw, sol.u),
    );
    (*st).u = sol.u;
    return l_val;
}

fn step_s2_post_warmup(st: ptr<function, StateS2Post>, y: f32) {
    let _unused = step_s2_post_core(st, y);
}

fn step_s2_post_emit(st: ptr<function, StateS2Post>, y: f32) -> f32 {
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

    var st = StateS1(vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0));
    if active_block {
        let base_init = init_block_base(i_start);
        st = StateS1(base_init.z0, base_init.half_rest, vec2<f32>(0.0));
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
                step_s1_warmup(&st, lds[row_base + m]);
            }
        } else if active_block && my_signed_base + i32(CHUNK_M) > i32(i_start) {
            for (var m = 0u; m < CHUNK_M; m = m + 1u) {
                if my_signed_base + i32(m) >= i32(i_start) {
                    step_s1_warmup(&st, lds[row_base + m]);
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
                lds[idx] = step_s1_emit(&st, lds[idx]);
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

    var st = StateS2(vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0));
    if active_block {
        let base_init = init_block_base(i_start);
        st = StateS2(base_init.z0, vec2<f32>(0.0), base_init.half_rest, vec2<f32>(0.0));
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
                step_s2_warmup(&st, lds[row_base + m]);
            }
        } else if active_block && my_signed_base + i32(CHUNK_M) > i32(i_start) {
            for (var m = 0u; m < CHUNK_M; m = m + 1u) {
                if my_signed_base + i32(m) >= i32(i_start) {
                    step_s2_warmup(&st, lds[row_base + m]);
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
                lds[idx] = step_s2_emit(&st, lds[idx]);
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

    var st = StateS1Post(vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0), vec2<f32>(0.0));
    if active_block {
        let base_init = init_block_base(i_start);
        st = StateS1Post(base_init.z0, vec2<f32>(0.0), base_init.half_rest, vec2<f32>(0.0));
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
                step_s1_post_warmup(&st, lds[row_base + m]);
            }
        } else if active_block && my_signed_base + i32(CHUNK_M) > i32(i_start) {
            for (var m = 0u; m < CHUNK_M; m = m + 1u) {
                if my_signed_base + i32(m) >= i32(i_start) {
                    step_s1_post_warmup(&st, lds[row_base + m]);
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
                lds[idx] = step_s1_post_emit(&st, lds[idx]);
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

    var st = StateS2Post(
        vec2<f32>(0.0),
        vec2<f32>(0.0),
        vec2<f32>(0.0),
        vec2<f32>(0.0),
        vec2<f32>(0.0),
    );
    if active_block {
        let base_init = init_block_base(i_start);
        st = StateS2Post(
            base_init.z0,
            vec2<f32>(0.0),
            vec2<f32>(0.0),
            base_init.half_rest,
            vec2<f32>(0.0),
        );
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
                step_s2_post_warmup(&st, lds[row_base + m]);
            }
        } else if active_block && my_signed_base + i32(CHUNK_M) > i32(i_start) {
            for (var m = 0u; m < CHUNK_M; m = m + 1u) {
                if my_signed_base + i32(m) >= i32(i_start) {
                    step_s2_post_warmup(&st, lds[row_base + m]);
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
                lds[idx] = step_s2_post_emit(&st, lds[idx]);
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
            var st = StateS2Post(
                base_init.z0,
                vec2<f32>(0.0),
                vec2<f32>(0.0),
                base_init.half_rest,
                vec2<f32>(0.0),
            );
            for (var i = 0u; i < params.len; i = i + 1u) {
                dst[i] = step_s2_post_emit(&st, src[i]);
            }
        } else {
            var st = StateS2(
                base_init.z0,
                vec2<f32>(0.0),
                base_init.half_rest,
                vec2<f32>(0.0),
            );
            for (var i = 0u; i < params.len; i = i + 1u) {
                dst[i] = step_s2_emit(&st, src[i]);
            }
        }
    } else if params.has_post_hp != 0u {
        var st = StateS1Post(
            base_init.z0,
            vec2<f32>(0.0),
            base_init.half_rest,
            vec2<f32>(0.0),
        );
        for (var i = 0u; i < params.len; i = i + 1u) {
            dst[i] = step_s1_post_emit(&st, src[i]);
        }
    } else {
        var st = StateS1(base_init.z0, base_init.half_rest, vec2<f32>(0.0));
        for (var i = 0u; i < params.len; i = i + 1u) {
            dst[i] = step_s1_emit(&st, src[i]);
        }
    }
}
