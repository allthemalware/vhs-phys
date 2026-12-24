// Associative state-space prefix scan for transposed direct form II biquads
// using compensated double-f32 (hi + lo) arithmetic with zero f64 in WGSL.
// Supports single-section (s1) and fused two-section lower-triangular (s2) groups
// with coalesced (BLOCK_K + 1)-padded LDS tile staging and double-buffered scans.

const WG_SIZE: u32 = 128u;
const LOG2_WG: u32 = 7u;
const BLOCK_K: u32 = 16u;
const LOG2_K: u32 = 4u;
const BLOCK_K_MASK: u32 = 15u;
const TILE_STRIDE: u32 = 17u;
const TILE_SAMPLES: u32 = 2048u;

const WG_SCAN_SIZE: u32 = 128u;
const LOG2_WG_SCAN: u32 = 7u;

// Maximum power index for MAX_LEN = 1 << 22: 22 - LOG2_K = 18 (p = 0..17).
const NUM_A_POWS: u32 = 18u;

// Single shared workgroup array aliased between (BLOCK_K + 1)-padded tile staging
// (WG_SIZE * TILE_STRIDE = 2176) and double-buffered SoA scan (2 * WG_SIZE * 8 = 2048).
const LDS_WORDS: u32 = 2176u;

struct Mat2Df {
    // Row 0: (m00.hi, m00.lo, m01.hi, m01.lo)
    row0: vec4<f32>,
    // Row 1: (m10.hi, m10.lo, m11.hi, m11.lo)
    row1: vec4<f32>,
}

struct Mat4LowerDf {
    m00: Mat2Df,
    m10: Mat2Df,
    m11: Mat2Df,
}

struct StatePair {
    s0: vec4<f32>,
    s1: vec4<f32>,
}

struct Params {
    n: u32,
    num_blocks: u32,
    num_wg: u32,
    spine_chunk: u32,
    spine_log2_chunk: u32,
    use_scalar_buf: u32,
    scalar_index: u32,
    // Always 0u at runtime; opaque bitmask prevents Mesa NIR from folding two_sum.
    zero_mask: u32,
    // Packed df32 coefficients and initial/unit states: (x.hi, x.lo, y.hi, y.lo).
    s0_b0_b1: vec4<f32>,
    s0_b2_a1: vec4<f32>,
    s0_a2_pad: vec4<f32>,
    s0_z_init: vec4<f32>,
    s0_z_unit: vec4<f32>,
    s1_b0_b1: vec4<f32>,
    s1_b2_a1: vec4<f32>,
    s1_a2_pad: vec4<f32>,
    s1_z_init: vec4<f32>,
    s1_z_unit: vec4<f32>,
    a_pows: array<Mat4LowerDf, NUM_A_POWS>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read_write> block_incl: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> wg_sum: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> wg_start: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> scalar_buf: array<f32>;

var<workgroup> lds: array<f32, LDS_WORDS>;

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let s_op = bitcast<f32>(bitcast<u32>(s) ^ params.zero_mask);
    let v = s_op - a;
    let v_op = bitcast<f32>(bitcast<u32>(v) ^ params.zero_mask);
    let e = (a - (s_op - v_op)) + (b - v_op);
    return vec2<f32>(s, e);
}

// Bit-mask high 12 mantissa bits so the split cannot be folded away by compiler contraction.
fn split_f32(a: f32) -> vec2<f32> {
    let a_hi = bitcast<f32>(bitcast<u32>(a) & 0xFFFFF000u);
    let a_lo = a - a_hi;
    return vec2<f32>(a_hi, a_lo);
}

fn two_prod_split_r(a: f32, b: f32, sb: vec2<f32>) -> vec2<f32> {
    let p = a * b;
    let sa = split_f32(a);
    let e = ((sa.x * sb.x - p) + sa.x * sb.y + sa.y * sb.x) + sa.y * sb.y;
    return vec2<f32>(p, e);
}

fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = two_sum(a.x, b.x);
    let t = two_sum(a.y, b.y);
    let c = s.y + t.x;
    let v = two_sum(s.x, c);
    let w = v.y + t.y;
    return two_sum(v.x, w);
}

fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return df_add(a, vec2<f32>(-b.x, -b.y));
}

fn df_mul_s(a: vec2<f32>, b: vec2<f32>, sb: vec2<f32>) -> vec2<f32> {
    let p = two_prod_split_r(a.x, b.x, sb);
    let lo = p.y + (a.x * b.y + a.y * b.x);
    return two_sum(p.x, lo);
}

fn df_mul_f32_s(a: vec2<f32>, b: f32, sb: vec2<f32>) -> vec2<f32> {
    let p = two_prod_split_r(a.x, b, sb);
    let lo = p.y + a.y * b;
    return two_sum(p.x, lo);
}

fn state_add(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
    let z1 = df_add(a.xy, b.xy);
    let z2 = df_add(a.zw, b.zw);
    return vec4<f32>(z1.x, z1.y, z2.x, z2.y);
}

fn scale_state(u: vec4<f32>, x: f32) -> vec4<f32> {
    let sx = split_f32(x);
    let z1 = df_mul_f32_s(u.xy, x, sx);
    let z2 = df_mul_f32_s(u.zw, x, sx);
    return vec4<f32>(z1.x, z1.y, z2.x, z2.y);
}

fn mul_mat_presplit(m: Mat2Df, v: vec4<f32>, sv0: vec2<f32>, sv1: vec2<f32>) -> vec4<f32> {
    let z1 = df_add(df_mul_s(m.row0.xy, v.xy, sv0), df_mul_s(m.row0.zw, v.zw, sv1));
    let z2 = df_add(df_mul_s(m.row1.xy, v.xy, sv0), df_mul_s(m.row1.zw, v.zw, sv1));
    return vec4<f32>(z1.x, z1.y, z2.x, z2.y);
}

fn mul_mat(m: Mat2Df, v: vec4<f32>) -> vec4<f32> {
    let sv0 = split_f32(v.x);
    let sv1 = split_f32(v.z);
    return mul_mat_presplit(m, v, sv0, sv1);
}

fn mul_mat4_lower(m: Mat4LowerDf, v: StatePair) -> StatePair {
    let sv00 = split_f32(v.s0.x);
    let sv01 = split_f32(v.s0.z);
    let next0 = mul_mat_presplit(m.m00, v.s0, sv00, sv01);
    let c10 = mul_mat_presplit(m.m10, v.s0, sv00, sv01);
    let c11 = mul_mat(m.m11, v.s1);
    return StatePair(next0, state_add(c10, c11));
}

fn combine_s2(m: Mat4LowerDf, prev: StatePair, cur: StatePair) -> StatePair {
    let prop = mul_mat4_lower(m, prev);
    return StatePair(state_add(prop.s0, cur.s0), state_add(prop.s1, cur.s1));
}

// SoA layout in LDS gives 0 bank conflicts across consecutive threads.
fn lds_write_s1(buf_idx: u32, lid: u32, stride: u32, s: vec4<f32>) {
    let base = buf_idx * (stride * 4u) + lid;
    lds[base] = s.x;
    lds[base + stride] = s.y;
    lds[base + 2u * stride] = s.z;
    lds[base + 3u * stride] = s.w;
}

fn lds_read_s1(buf_idx: u32, lid: u32, stride: u32) -> vec4<f32> {
    let base = buf_idx * (stride * 4u) + lid;
    return vec4<f32>(
        lds[base],
        lds[base + stride],
        lds[base + 2u * stride],
        lds[base + 3u * stride],
    );
}

fn lds_write_s2(buf_idx: u32, lid: u32, stride: u32, p: StatePair) {
    let base = buf_idx * (stride * 8u) + lid;
    lds[base] = p.s0.x;
    lds[base + stride] = p.s0.y;
    lds[base + 2u * stride] = p.s0.z;
    lds[base + 3u * stride] = p.s0.w;
    lds[base + 4u * stride] = p.s1.x;
    lds[base + 5u * stride] = p.s1.y;
    lds[base + 6u * stride] = p.s1.z;
    lds[base + 7u * stride] = p.s1.w;
}

fn lds_read_s2(buf_idx: u32, lid: u32, stride: u32) -> StatePair {
    let base = buf_idx * (stride * 8u) + lid;
    return StatePair(
        vec4<f32>(
            lds[base],
            lds[base + stride],
            lds[base + 2u * stride],
            lds[base + 3u * stride],
        ),
        vec4<f32>(
            lds[base + 4u * stride],
            lds[base + 5u * stride],
            lds[base + 6u * stride],
            lds[base + 7u * stride],
        ),
    );
}

fn stage_input_tile(wg_base: u32, lid: u32) {
    for (var offset = lid; offset < TILE_SAMPLES; offset = offset + WG_SIZE) {
        let g_idx = wg_base + offset;
        var v = 0.0;
        if g_idx < params.n {
            v = input[g_idx];
        }
        let blk = offset >> LOG2_K;
        let lane = offset & BLOCK_K_MASK;
        lds[blk * TILE_STRIDE + lane] = v;
    }
}

fn store_output_tile(wg_base: u32, lid: u32) {
    for (var offset = lid; offset < TILE_SAMPLES; offset = offset + WG_SIZE) {
        let g_idx = wg_base + offset;
        if g_idx < params.n {
            let blk = offset >> LOG2_K;
            let lane = offset & BLOCK_K_MASK;
            output[g_idx] = lds[blk * TILE_STRIDE + lane];
        }
    }
}

// ============================================================
// Single-section (S = 1) entry points
// ============================================================

@compute @workgroup_size(128, 1, 1)
fn local_scan_s1(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let b = wg_id.x * WG_SIZE + lid;
    stage_input_tile(wg_id.x * TILE_SAMPLES, lid);
    workgroupBarrier();

    var z1 = vec2<f32>(0.0, 0.0);
    var z2 = vec2<f32>(0.0, 0.0);
    if b < params.num_blocks {
        let b0 = params.s0_b0_b1.xy;
        let b1 = params.s0_b0_b1.zw;
        let b2 = params.s0_b2_a1.xy;
        let a1 = params.s0_b2_a1.zw;
        let a2 = params.s0_a2_pad.xy;
        let start = b * BLOCK_K;
        let end_k = min(BLOCK_K, params.n - start);
        let row_base = lid * TILE_STRIDE;
        for (var k = 0u; k < end_k; k = k + 1u) {
            let x = lds[row_base + k];
            let sx = split_f32(x);
            let y = df_add(df_mul_f32_s(b0, x, sx), z1);
            let sy = split_f32(y.x);
            z1 = df_add(df_sub(df_mul_f32_s(b1, x, sx), df_mul_s(a1, y, sy)), z2);
            z2 = df_sub(df_mul_f32_s(b2, x, sx), df_mul_s(a2, y, sy));
        }
    }
    // Ensure all tile reads finish before aliasing LDS for the double-buffered scan.
    workgroupBarrier();

    var cur = vec4<f32>(z1.x, z1.y, z2.x, z2.y);
    lds_write_s1(0u, lid, WG_SIZE, cur);
    workgroupBarrier();

    var src = 0u;
    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let dst = 1u - src;
        let d = 1u << s;
        if lid >= d {
            let prev = lds_read_s1(src, lid - d, WG_SIZE);
            cur = state_add(mul_mat(params.a_pows[s].m00, prev), cur);
        }
        if s + 1u < LOG2_WG {
            lds_write_s1(dst, lid, WG_SIZE, cur);
            workgroupBarrier();
            src = dst;
        }
    }

    if b < params.num_blocks {
        block_incl[b] = cur;
    }
    if lid == WG_SIZE - 1u {
        wg_sum[wg_id.x] = cur;
    }
}

@compute @workgroup_size(128, 1, 1)
fn wg_scan_s1(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lid = local_id.x;
    if params.num_wg == 1u {
        if lid == 0u {
            var init_s = params.s0_z_init;
            if params.use_scalar_buf != 0u {
                init_s = scale_state(params.s0_z_unit, scalar_buf[params.scalar_index]);
            }
            wg_start[0] = init_s;
        }
        return;
    }

    let w_start = lid * params.spine_chunk;
    let wg_mat = params.a_pows[LOG2_WG].m00;

    var acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    for (var c = 0u; c < params.spine_chunk; c = c + 1u) {
        let w = w_start + c;
        if w < params.num_wg {
            acc = state_add(mul_mat(wg_mat, acc), wg_sum[w]);
        }
    }

    lds_write_s1(0u, lid, WG_SCAN_SIZE, acc);
    workgroupBarrier();

    let chunk_pow_base = LOG2_WG + params.spine_log2_chunk;
    var src = 0u;
    for (var s = 0u; s < LOG2_WG_SCAN; s = s + 1u) {
        let dst = 1u - src;
        let d = 1u << s;
        if lid >= d {
            let prev = lds_read_s1(src, lid - d, WG_SCAN_SIZE);
            acc = state_add(mul_mat(params.a_pows[chunk_pow_base + s].m00, prev), acc);
        }
        lds_write_s1(dst, lid, WG_SCAN_SIZE, acc);
        workgroupBarrier();
        src = dst;
    }

    var chunk_excl = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    if lid > 0u {
        chunk_excl = lds_read_s1(src, lid - 1u, WG_SCAN_SIZE);
    }

    var prop_init = params.s0_z_init;
    if params.use_scalar_buf != 0u {
        prop_init = scale_state(params.s0_z_unit, scalar_buf[params.scalar_index]);
    }
    for (var bit = 0u; bit < LOG2_WG_SCAN; bit = bit + 1u) {
        if ((lid >> bit) & 1u) != 0u {
            prop_init = mul_mat(params.a_pows[chunk_pow_base + bit].m00, prop_init);
        }
    }

    var cur_start = state_add(chunk_excl, prop_init);
    for (var c = 0u; c < params.spine_chunk; c = c + 1u) {
        let w = w_start + c;
        if w < params.num_wg {
            wg_start[w] = cur_start;
            cur_start = state_add(mul_mat(wg_mat, cur_start), wg_sum[w]);
        }
    }
}

@compute @workgroup_size(128, 1, 1)
fn finalize_s1(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let wg_base = wg_id.x * TILE_SAMPLES;
    stage_input_tile(wg_base, lid);
    workgroupBarrier();

    let b = wg_id.x * WG_SIZE + lid;
    if b < params.num_blocks {
        var s_prop = wg_start[wg_id.x];
        for (var bit = 0u; bit < LOG2_WG; bit = bit + 1u) {
            if ((lid >> bit) & 1u) != 0u {
                s_prop = mul_mat(params.a_pows[bit].m00, s_prop);
            }
        }
        var state = s_prop;
        if lid > 0u {
            state = state_add(block_incl[b - 1u], state);
        }
        var z1 = state.xy;
        var z2 = state.zw;

        let b0 = params.s0_b0_b1.xy;
        let b1 = params.s0_b0_b1.zw;
        let b2 = params.s0_b2_a1.xy;
        let a1 = params.s0_b2_a1.zw;
        let a2 = params.s0_a2_pad.xy;

        let start = b * BLOCK_K;
        let end_k = min(BLOCK_K, params.n - start);
        let row_base = lid * TILE_STRIDE;
        for (var k = 0u; k < end_k; k = k + 1u) {
            let idx = row_base + k;
            let x = lds[idx];
            let sx = split_f32(x);
            let y = df_add(df_mul_f32_s(b0, x, sx), z1);
            let sy = split_f32(y.x);
            z1 = df_add(df_sub(df_mul_f32_s(b1, x, sx), df_mul_s(a1, y, sy)), z2);
            z2 = df_sub(df_mul_f32_s(b2, x, sx), df_mul_s(a2, y, sy));
            lds[idx] = y.x + y.y;
        }
    }
    workgroupBarrier();

    store_output_tile(wg_base, lid);
}

// ============================================================
// Fused two-section (S = 2) entry points
// ============================================================

@compute @workgroup_size(128, 1, 1)
fn local_scan_s2(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let b = wg_id.x * WG_SIZE + lid;
    stage_input_tile(wg_id.x * TILE_SAMPLES, lid);
    workgroupBarrier();

    var z1_0 = vec2<f32>(0.0, 0.0);
    var z2_0 = vec2<f32>(0.0, 0.0);
    var z1_1 = vec2<f32>(0.0, 0.0);
    var z2_1 = vec2<f32>(0.0, 0.0);
    if b < params.num_blocks {
        let b0_0 = params.s0_b0_b1.xy;
        let b1_0 = params.s0_b0_b1.zw;
        let b2_0 = params.s0_b2_a1.xy;
        let a1_0 = params.s0_b2_a1.zw;
        let a2_0 = params.s0_a2_pad.xy;
        let b0_1 = params.s1_b0_b1.xy;
        let b1_1 = params.s1_b0_b1.zw;
        let b2_1 = params.s1_b2_a1.xy;
        let a1_1 = params.s1_b2_a1.zw;
        let a2_1 = params.s1_a2_pad.xy;
        let start = b * BLOCK_K;
        let end_k = min(BLOCK_K, params.n - start);
        let row_base = lid * TILE_STRIDE;
        for (var k = 0u; k < end_k; k = k + 1u) {
            let x = lds[row_base + k];
            let sx = split_f32(x);
            let y0 = df_add(df_mul_f32_s(b0_0, x, sx), z1_0);
            let sy0 = split_f32(y0.x);
            z1_0 = df_add(df_sub(df_mul_f32_s(b1_0, x, sx), df_mul_s(a1_0, y0, sy0)), z2_0);
            z2_0 = df_sub(df_mul_f32_s(b2_0, x, sx), df_mul_s(a2_0, y0, sy0));
            let y1 = df_add(df_mul_s(b0_1, y0, sy0), z1_1);
            let sy1 = split_f32(y1.x);
            z1_1 = df_add(df_sub(df_mul_s(b1_1, y0, sy0), df_mul_s(a1_1, y1, sy1)), z2_1);
            z2_1 = df_sub(df_mul_s(b2_1, y0, sy0), df_mul_s(a2_1, y1, sy1));
        }
    }
    workgroupBarrier();

    var cur = StatePair(
        vec4<f32>(z1_0.x, z1_0.y, z2_0.x, z2_0.y),
        vec4<f32>(z1_1.x, z1_1.y, z2_1.x, z2_1.y),
    );
    lds_write_s2(0u, lid, WG_SIZE, cur);
    workgroupBarrier();

    var src = 0u;
    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let dst = 1u - src;
        let d = 1u << s;
        if lid >= d {
            let prev = lds_read_s2(src, lid - d, WG_SIZE);
            cur = combine_s2(params.a_pows[s], prev, cur);
        }
        if s + 1u < LOG2_WG {
            lds_write_s2(dst, lid, WG_SIZE, cur);
            workgroupBarrier();
            src = dst;
        }
    }

    if b < params.num_blocks {
        block_incl[b] = cur.s0;
        block_incl[params.num_blocks + b] = cur.s1;
    }
    if lid == WG_SIZE - 1u {
        wg_sum[wg_id.x] = cur.s0;
        wg_sum[params.num_wg + wg_id.x] = cur.s1;
    }
}

@compute @workgroup_size(128, 1, 1)
fn wg_scan_s2(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lid = local_id.x;
    if params.num_wg == 1u {
        if lid == 0u {
            var init = StatePair(params.s0_z_init, params.s1_z_init);
            if params.use_scalar_buf != 0u {
                let x_ref = scalar_buf[params.scalar_index];
                init = StatePair(
                    scale_state(params.s0_z_unit, x_ref),
                    scale_state(params.s1_z_unit, x_ref),
                );
            }
            wg_start[0] = init.s0;
            wg_start[1] = init.s1;
        }
        return;
    }

    let w_start = lid * params.spine_chunk;
    let wg_mat = params.a_pows[LOG2_WG];

    var acc = StatePair(vec4<f32>(0.0), vec4<f32>(0.0));
    for (var c = 0u; c < params.spine_chunk; c = c + 1u) {
        let w = w_start + c;
        if w < params.num_wg {
            let wsum = StatePair(wg_sum[w], wg_sum[params.num_wg + w]);
            acc = combine_s2(wg_mat, acc, wsum);
        }
    }

    lds_write_s2(0u, lid, WG_SCAN_SIZE, acc);
    workgroupBarrier();

    let chunk_pow_base = LOG2_WG + params.spine_log2_chunk;
    var src = 0u;
    for (var s = 0u; s < LOG2_WG_SCAN; s = s + 1u) {
        let dst = 1u - src;
        let d = 1u << s;
        if lid >= d {
            let prev = lds_read_s2(src, lid - d, WG_SCAN_SIZE);
            acc = combine_s2(params.a_pows[chunk_pow_base + s], prev, acc);
        }
        lds_write_s2(dst, lid, WG_SCAN_SIZE, acc);
        workgroupBarrier();
        src = dst;
    }

    var chunk_excl = StatePair(vec4<f32>(0.0), vec4<f32>(0.0));
    if lid > 0u {
        chunk_excl = lds_read_s2(src, lid - 1u, WG_SCAN_SIZE);
    }

    var prop_init = StatePair(params.s0_z_init, params.s1_z_init);
    if params.use_scalar_buf != 0u {
        let x_ref = scalar_buf[params.scalar_index];
        prop_init = StatePair(
            scale_state(params.s0_z_unit, x_ref),
            scale_state(params.s1_z_unit, x_ref),
        );
    }
    for (var bit = 0u; bit < LOG2_WG_SCAN; bit = bit + 1u) {
        if ((lid >> bit) & 1u) != 0u {
            prop_init = mul_mat4_lower(params.a_pows[chunk_pow_base + bit], prop_init);
        }
    }

    var cur_start = StatePair(
        state_add(chunk_excl.s0, prop_init.s0),
        state_add(chunk_excl.s1, prop_init.s1),
    );
    for (var c = 0u; c < params.spine_chunk; c = c + 1u) {
        let w = w_start + c;
        if w < params.num_wg {
            wg_start[w] = cur_start.s0;
            wg_start[params.num_wg + w] = cur_start.s1;
            let wsum = StatePair(wg_sum[w], wg_sum[params.num_wg + w]);
            cur_start = combine_s2(wg_mat, cur_start, wsum);
        }
    }
}

@compute @workgroup_size(128, 1, 1)
fn finalize_s2(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let wg_base = wg_id.x * TILE_SAMPLES;
    stage_input_tile(wg_base, lid);
    workgroupBarrier();

    let b = wg_id.x * WG_SIZE + lid;
    if b < params.num_blocks {
        var state = StatePair(
            wg_start[wg_id.x],
            wg_start[params.num_wg + wg_id.x],
        );
        for (var bit = 0u; bit < LOG2_WG; bit = bit + 1u) {
            if ((lid >> bit) & 1u) != 0u {
                state = mul_mat4_lower(params.a_pows[bit], state);
            }
        }
        if lid > 0u {
            state = StatePair(
                state_add(block_incl[b - 1u], state.s0),
                state_add(block_incl[params.num_blocks + b - 1u], state.s1),
            );
        }

        var z1_0 = state.s0.xy;
        var z2_0 = state.s0.zw;
        var z1_1 = state.s1.xy;
        var z2_1 = state.s1.zw;

        let b0_0 = params.s0_b0_b1.xy;
        let b1_0 = params.s0_b0_b1.zw;
        let b2_0 = params.s0_b2_a1.xy;
        let a1_0 = params.s0_b2_a1.zw;
        let a2_0 = params.s0_a2_pad.xy;
        let b0_1 = params.s1_b0_b1.xy;
        let b1_1 = params.s1_b0_b1.zw;
        let b2_1 = params.s1_b2_a1.xy;
        let a1_1 = params.s1_b2_a1.zw;
        let a2_1 = params.s1_a2_pad.xy;

        let start = b * BLOCK_K;
        let end_k = min(BLOCK_K, params.n - start);
        let row_base = lid * TILE_STRIDE;
        for (var k = 0u; k < end_k; k = k + 1u) {
            let idx = row_base + k;
            let x = lds[idx];
            let sx = split_f32(x);
            let y0 = df_add(df_mul_f32_s(b0_0, x, sx), z1_0);
            let sy0 = split_f32(y0.x);
            z1_0 = df_add(df_sub(df_mul_f32_s(b1_0, x, sx), df_mul_s(a1_0, y0, sy0)), z2_0);
            z2_0 = df_sub(df_mul_f32_s(b2_0, x, sx), df_mul_s(a2_0, y0, sy0));
            let y1 = df_add(df_mul_s(b0_1, y0, sy0), z1_1);
            let sy1 = split_f32(y1.x);
            z1_1 = df_add(df_sub(df_mul_s(b1_1, y0, sy0), df_mul_s(a1_1, y1, sy1)), z2_1);
            z2_1 = df_sub(df_mul_s(b2_1, y0, sy0), df_mul_s(a2_1, y1, sy1));
            lds[idx] = y1.x + y1.y;
        }
    }
    workgroupBarrier();

    store_output_tile(wg_base, lid);
}
