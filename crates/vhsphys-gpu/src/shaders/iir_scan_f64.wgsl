// Associative state-space prefix scan for transposed direct form II biquads
// using native IEEE-754 f64 arithmetic when SHADER_F64 is enabled on the device.
// Supports single-section (s1) and fused two-section lower-triangular (s2) groups
// with coalesced (BLOCK_K + 1)-padded LDS tile staging.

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

// (BLOCK_K + 1)-padded f32 tile staging (128 * 17 * 4 = 8,704 bytes) plus
// single-buffered f64 state arrays (2 * 128 * 16 = 4,096 bytes) fits in 16 KiB LDS.
const LDS_WORDS: u32 = 2176u;

struct Mat2F64 {
    row0: vec2<f64>,
    row1: vec2<f64>,
}

struct Mat4LowerF64 {
    m00: Mat2F64,
    m10: Mat2F64,
    m11: Mat2F64,
}

struct StatePairF64 {
    s0: vec2<f64>,
    s1: vec2<f64>,
}

struct Params {
    n: u32,
    num_blocks: u32,
    num_wg: u32,
    spine_chunk: u32,
    spine_log2_chunk: u32,
    use_scalar_buf: u32,
    scalar_index: u32,
    _pad: u32,
    // Coefficients and initial/unit states packed as vec2<f64> pairs.
    s0_b0_b1: vec2<f64>,
    s0_b2_a1: vec2<f64>,
    s0_a2_pad: vec2<f64>,
    s0_z_init: vec2<f64>,
    s0_z_unit: vec2<f64>,
    s1_b0_b1: vec2<f64>,
    s1_b2_a1: vec2<f64>,
    s1_a2_pad: vec2<f64>,
    s1_z_init: vec2<f64>,
    s1_z_unit: vec2<f64>,
    a_pows: array<Mat4LowerF64, NUM_A_POWS>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read_write> block_incl: array<vec2<f64>>;
@group(0) @binding(4) var<storage, read_write> wg_sum: array<vec2<f64>>;
@group(0) @binding(5) var<storage, read_write> wg_start: array<vec2<f64>>;
@group(0) @binding(6) var<storage, read> scalar_buf: array<f32>;

var<workgroup> lds: array<f32, LDS_WORDS>;
var<workgroup> lds_s0: array<vec2<f64>, WG_SIZE>;
var<workgroup> lds_s1: array<vec2<f64>, WG_SIZE>;

fn mul_mat(m: Mat2F64, v: vec2<f64>) -> vec2<f64> {
    return vec2<f64>(
        fma(m.row0.x, v.x, m.row0.y * v.y),
        fma(m.row1.x, v.x, m.row1.y * v.y),
    );
}

fn mul_mat4_lower(m: Mat4LowerF64, p: StatePairF64) -> StatePairF64 {
    return StatePairF64(
        mul_mat(m.m00, p.s0),
        mul_mat(m.m10, p.s0) + mul_mat(m.m11, p.s1),
    );
}

fn combine_s2(m: Mat4LowerF64, prev: StatePairF64, cur: StatePairF64) -> StatePairF64 {
    let prop = mul_mat4_lower(m, prev);
    return StatePairF64(prop.s0 + cur.s0, prop.s1 + cur.s1);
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

    var z1 = 0.0lf;
    var z2 = 0.0lf;
    if b < params.num_blocks {
        let b0 = params.s0_b0_b1.x;
        let b1 = params.s0_b0_b1.y;
        let b2 = params.s0_b2_a1.x;
        let a1 = params.s0_b2_a1.y;
        let a2 = params.s0_a2_pad.x;
        let start = b * BLOCK_K;
        let end_k = min(BLOCK_K, params.n - start);
        let row_base = lid * TILE_STRIDE;
        for (var k = 0u; k < end_k; k = k + 1u) {
            let x = f64(lds[row_base + k]);
            let y = fma(b0, x, z1);
            z1 = fma(b1, x, fma(-a1, y, z2));
            z2 = fma(b2, x, -a2 * y);
        }
    }

    var cur = vec2<f64>(z1, z2);
    lds_s0[lid] = cur;
    workgroupBarrier();

    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let d = 1u << s;
        var prev = vec2<f64>(0.0lf, 0.0lf);
        let has_prev = lid >= d;
        if has_prev {
            prev = lds_s0[lid - d];
        }
        workgroupBarrier();
        if has_prev {
            cur = mul_mat(params.a_pows[s].m00, prev) + cur;
        }
        if s + 1u < LOG2_WG {
            lds_s0[lid] = cur;
            workgroupBarrier();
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
                init_s = params.s0_z_unit * f64(scalar_buf[params.scalar_index]);
            }
            wg_start[0] = init_s;
        }
        return;
    }

    let w_start = lid * params.spine_chunk;
    let wg_mat = params.a_pows[LOG2_WG].m00;

    var acc = vec2<f64>(0.0lf, 0.0lf);
    for (var c = 0u; c < params.spine_chunk; c = c + 1u) {
        let w = w_start + c;
        if w < params.num_wg {
            acc = mul_mat(wg_mat, acc) + wg_sum[w];
        }
    }

    lds_s0[lid] = acc;
    workgroupBarrier();

    let chunk_pow_base = LOG2_WG + params.spine_log2_chunk;
    for (var s = 0u; s < LOG2_WG_SCAN; s = s + 1u) {
        let d = 1u << s;
        var prev = vec2<f64>(0.0lf, 0.0lf);
        let has_prev = lid >= d;
        if has_prev {
            prev = lds_s0[lid - d];
        }
        workgroupBarrier();
        if has_prev {
            acc = mul_mat(params.a_pows[chunk_pow_base + s].m00, prev) + acc;
        }
        lds_s0[lid] = acc;
        workgroupBarrier();
    }

    var chunk_excl = vec2<f64>(0.0lf, 0.0lf);
    if lid > 0u {
        chunk_excl = lds_s0[lid - 1u];
    }

    var prop_init = params.s0_z_init;
    if params.use_scalar_buf != 0u {
        prop_init = params.s0_z_unit * f64(scalar_buf[params.scalar_index]);
    }
    for (var bit = 0u; bit < LOG2_WG_SCAN; bit = bit + 1u) {
        if ((lid >> bit) & 1u) != 0u {
            prop_init = mul_mat(params.a_pows[chunk_pow_base + bit].m00, prop_init);
        }
    }

    var cur_start = chunk_excl + prop_init;
    for (var c = 0u; c < params.spine_chunk; c = c + 1u) {
        let w = w_start + c;
        if w < params.num_wg {
            wg_start[w] = cur_start;
            cur_start = mul_mat(wg_mat, cur_start) + wg_sum[w];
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
            state = block_incl[b - 1u] + state;
        }
        var z1 = state.x;
        var z2 = state.y;

        let b0 = params.s0_b0_b1.x;
        let b1 = params.s0_b0_b1.y;
        let b2 = params.s0_b2_a1.x;
        let a1 = params.s0_b2_a1.y;
        let a2 = params.s0_a2_pad.x;

        let start = b * BLOCK_K;
        let end_k = min(BLOCK_K, params.n - start);
        let row_base = lid * TILE_STRIDE;
        for (var k = 0u; k < end_k; k = k + 1u) {
            let idx = row_base + k;
            let x = f64(lds[idx]);
            let y = fma(b0, x, z1);
            z1 = fma(b1, x, fma(-a1, y, z2));
            z2 = fma(b2, x, -a2 * y);
            lds[idx] = f32(y);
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

    var z1_0 = 0.0lf;
    var z2_0 = 0.0lf;
    var z1_1 = 0.0lf;
    var z2_1 = 0.0lf;
    if b < params.num_blocks {
        let b0_0 = params.s0_b0_b1.x;
        let b1_0 = params.s0_b0_b1.y;
        let b2_0 = params.s0_b2_a1.x;
        let a1_0 = params.s0_b2_a1.y;
        let a2_0 = params.s0_a2_pad.x;
        let b0_1 = params.s1_b0_b1.x;
        let b1_1 = params.s1_b0_b1.y;
        let b2_1 = params.s1_b2_a1.x;
        let a1_1 = params.s1_b2_a1.y;
        let a2_1 = params.s1_a2_pad.x;
        let start = b * BLOCK_K;
        let end_k = min(BLOCK_K, params.n - start);
        let row_base = lid * TILE_STRIDE;
        for (var k = 0u; k < end_k; k = k + 1u) {
            let x = f64(lds[row_base + k]);
            let y0 = fma(b0_0, x, z1_0);
            z1_0 = fma(b1_0, x, fma(-a1_0, y0, z2_0));
            z2_0 = fma(b2_0, x, -a2_0 * y0);
            let y1 = fma(b0_1, y0, z1_1);
            z1_1 = fma(b1_1, y0, fma(-a1_1, y1, z2_1));
            z2_1 = fma(b2_1, y0, -a2_1 * y1);
        }
    }

    var cur = StatePairF64(vec2<f64>(z1_0, z2_0), vec2<f64>(z1_1, z2_1));
    lds_s0[lid] = cur.s0;
    lds_s1[lid] = cur.s1;
    workgroupBarrier();

    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let d = 1u << s;
        var prev = StatePairF64(vec2<f64>(0.0lf, 0.0lf), vec2<f64>(0.0lf, 0.0lf));
        let has_prev = lid >= d;
        if has_prev {
            prev = StatePairF64(lds_s0[lid - d], lds_s1[lid - d]);
        }
        workgroupBarrier();
        if has_prev {
            cur = combine_s2(params.a_pows[s], prev, cur);
        }
        if s + 1u < LOG2_WG {
            lds_s0[lid] = cur.s0;
            lds_s1[lid] = cur.s1;
            workgroupBarrier();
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
            var init = StatePairF64(params.s0_z_init, params.s1_z_init);
            if params.use_scalar_buf != 0u {
                let x_ref = f64(scalar_buf[params.scalar_index]);
                init = StatePairF64(params.s0_z_unit * x_ref, params.s1_z_unit * x_ref);
            }
            wg_start[0] = init.s0;
            wg_start[1] = init.s1;
        }
        return;
    }

    let w_start = lid * params.spine_chunk;
    let wg_mat = params.a_pows[LOG2_WG];

    var acc = StatePairF64(vec2<f64>(0.0lf, 0.0lf), vec2<f64>(0.0lf, 0.0lf));
    for (var c = 0u; c < params.spine_chunk; c = c + 1u) {
        let w = w_start + c;
        if w < params.num_wg {
            let wsum = StatePairF64(wg_sum[w], wg_sum[params.num_wg + w]);
            acc = combine_s2(wg_mat, acc, wsum);
        }
    }

    lds_s0[lid] = acc.s0;
    lds_s1[lid] = acc.s1;
    workgroupBarrier();

    let chunk_pow_base = LOG2_WG + params.spine_log2_chunk;
    for (var s = 0u; s < LOG2_WG_SCAN; s = s + 1u) {
        let d = 1u << s;
        var prev = StatePairF64(vec2<f64>(0.0lf, 0.0lf), vec2<f64>(0.0lf, 0.0lf));
        let has_prev = lid >= d;
        if has_prev {
            prev = StatePairF64(lds_s0[lid - d], lds_s1[lid - d]);
        }
        workgroupBarrier();
        if has_prev {
            acc = combine_s2(params.a_pows[chunk_pow_base + s], prev, acc);
        }
        lds_s0[lid] = acc.s0;
        lds_s1[lid] = acc.s1;
        workgroupBarrier();
    }

    var chunk_excl = StatePairF64(vec2<f64>(0.0lf, 0.0lf), vec2<f64>(0.0lf, 0.0lf));
    if lid > 0u {
        chunk_excl = StatePairF64(lds_s0[lid - 1u], lds_s1[lid - 1u]);
    }

    var prop_init = StatePairF64(params.s0_z_init, params.s1_z_init);
    if params.use_scalar_buf != 0u {
        let x_ref = f64(scalar_buf[params.scalar_index]);
        prop_init = StatePairF64(params.s0_z_unit * x_ref, params.s1_z_unit * x_ref);
    }
    for (var bit = 0u; bit < LOG2_WG_SCAN; bit = bit + 1u) {
        if ((lid >> bit) & 1u) != 0u {
            prop_init = mul_mat4_lower(params.a_pows[chunk_pow_base + bit], prop_init);
        }
    }

    var cur_start = StatePairF64(chunk_excl.s0 + prop_init.s0, chunk_excl.s1 + prop_init.s1);
    for (var c = 0u; c < params.spine_chunk; c = c + 1u) {
        let w = w_start + c;
        if w < params.num_wg {
            wg_start[w] = cur_start.s0;
            wg_start[params.num_wg + w] = cur_start.s1;
            let wsum = StatePairF64(wg_sum[w], wg_sum[params.num_wg + w]);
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
        var state = StatePairF64(wg_start[wg_id.x], wg_start[params.num_wg + wg_id.x]);
        for (var bit = 0u; bit < LOG2_WG; bit = bit + 1u) {
            if ((lid >> bit) & 1u) != 0u {
                state = mul_mat4_lower(params.a_pows[bit], state);
            }
        }
        if lid > 0u {
            state = StatePairF64(
                block_incl[b - 1u] + state.s0,
                block_incl[params.num_blocks + b - 1u] + state.s1,
            );
        }

        var z1_0 = state.s0.x;
        var z2_0 = state.s0.y;
        var z1_1 = state.s1.x;
        var z2_1 = state.s1.y;

        let b0_0 = params.s0_b0_b1.x;
        let b1_0 = params.s0_b0_b1.y;
        let b2_0 = params.s0_b2_a1.x;
        let a1_0 = params.s0_b2_a1.y;
        let a2_0 = params.s0_a2_pad.x;
        let b0_1 = params.s1_b0_b1.x;
        let b1_1 = params.s1_b0_b1.y;
        let b2_1 = params.s1_b2_a1.x;
        let a1_1 = params.s1_b2_a1.y;
        let a2_1 = params.s1_a2_pad.x;

        let start = b * BLOCK_K;
        let end_k = min(BLOCK_K, params.n - start);
        let row_base = lid * TILE_STRIDE;
        for (var k = 0u; k < end_k; k = k + 1u) {
            let idx = row_base + k;
            let x = f64(lds[idx]);
            let y0 = fma(b0_0, x, z1_0);
            z1_0 = fma(b1_0, x, fma(-a1_0, y0, z2_0));
            z2_0 = fma(b2_0, x, -a2_0 * y0);
            let y1 = fma(b0_1, y0, z1_1);
            z1_1 = fma(b1_1, y0, fma(-a1_1, y1, z2_1));
            z2_1 = fma(b2_1, y0, -a2_1 * y1);
            lds[idx] = f32(y1);
        }
    }
    workgroupBarrier();

    store_output_tile(wg_base, lid);
}
