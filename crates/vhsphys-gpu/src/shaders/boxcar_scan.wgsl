// Moving-average boxcar filter and centred azimuth smoothing via compensated
// double-f32 (hi + lo) 3-dispatch reduce-then-scan inclusive prefix sums.

const WG_SIZE: u32 = 256u;
const LOG2_WG: u32 = 8u;
const BLOCK_K: u32 = 8u;
// WG_LEN = WG_SIZE * BLOCK_K = 2048 samples per workgroup.
const WG_LEN: u32 = 2048u;
// Padded stride avoids 32-bank LDS conflicts when threads step across blocks.
const TILE_STRIDE: u32 = 9u;
// Holds up to WG_LEN + (BLOCK_K - 1) samples = 2055 <= 257 * 8; padded to 257 * 9 floats.
const TILE_F32: u32 = 2313u;

const MODE_OVERWRITE: u32 = 0u;
const MODE_ADD: u32 = 1u;

struct Params {
    n: u32,
    w: u32,
    d: u32,
    mode: u32,
    num_blocks: u32,
    num_wg: u32,
    spine_chunk: u32,
    _pad0: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read_write> block_incl: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> wg_sum: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> wg_start: array<vec2<f32>>;

var<workgroup> tile: array<f32, TILE_F32>;
var<workgroup> scan_buf: array<vec2<f32>, 512u>;

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    // Opaque runtime-zero XOR prevents shader compilers from folding (a + b) - a -> b.
    let s_op = bitcast<f32>(bitcast<u32>(s) ^ params._pad0);
    let v = s_op - a;
    let v_op = bitcast<f32>(bitcast<u32>(v) ^ params._pad0);
    let e = (a - (s_op - v_op)) + (b - v_op);
    return vec2<f32>(s, e);
}

fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let s = two_sum(a.x, b.x);
    let t = two_sum(a.y, b.y);
    let c = s.y + t.x;
    let v = two_sum(s.x, c);
    let w = v.y + t.y;
    return two_sum(v.x, w);
}

fn df_add_f32(a: vec2<f32>, b: f32) -> vec2<f32> {
    let s = two_sum(a.x, b);
    let c = s.y + a.y;
    return two_sum(s.x, c);
}

fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return df_add(a, vec2<f32>(-b.x, -b.y));
}

// Mask high 12 mantissa bits so Veltkamp splitting cannot be folded away.
fn split_f32(a: f32) -> vec2<f32> {
    let a_hi = bitcast<f32>(bitcast<u32>(a) & 0xFFFFF000u);
    let a_lo = a - a_hi;
    return vec2<f32>(a_hi, a_lo);
}

fn two_prod(a: f32, b: f32) -> vec2<f32> {
    let p = a * b;
    let sa = split_f32(a);
    let sb = split_f32(b);
    let e = ((sa.x * sb.x - p) + sa.x * sb.y + sa.y * sb.x) + sa.y * sb.y;
    return vec2<f32>(p, e);
}

fn df_div_f32(a: vec2<f32>, b: f32) -> f32 {
    let q = a.x / b;
    let p = two_prod(q, b);
    let p_op = bitcast<f32>(bitcast<u32>(p.x) ^ params._pad0);
    let r = (a.x - p_op) - p.y + a.y;
    return q + r / b;
}

fn read_tile(rel: u32) -> f32 {
    let blk = rel / BLOCK_K;
    let off = rel % BLOCK_K;
    return tile[blk * TILE_STRIDE + off];
}

fn block_prefix(b: u32) -> vec2<f32> {
    let wg = b / WG_SIZE;
    let lid_b = b % WG_SIZE;
    var p = wg_start[wg];
    if lid_b > 0u {
        p = df_add(p, block_incl[b - 1u]);
    }
    return p;
}

// Pass 1: coalesced tile load, sequential df32 block sum, and double-buffered workgroup scan.
@compute @workgroup_size(256, 1, 1)
fn local_scan(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let wg_base = wg_id.x * WG_LEN;

    for (var k = 0u; k < BLOCK_K; k = k + 1u) {
        let u = k * WG_SIZE + lid;
        let g = wg_base + u;
        let val = select(0.0, input[g], g < params.n);
        let blk = u / BLOCK_K;
        let off = u % BLOCK_K;
        tile[blk * TILE_STRIDE + off] = val;
    }
    workgroupBarrier();

    let tile_base = lid * TILE_STRIDE;
    var acc = vec2<f32>(0.0, 0.0);
    for (var t = 0u; t < BLOCK_K; t = t + 1u) {
        acc = df_add_f32(acc, tile[tile_base + t]);
    }

    scan_buf[lid] = acc;
    workgroupBarrier();

    // Double-buffered Hillis-Steele inclusive scan uses 1 barrier per round instead of 2.
    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let src_off = (s & 1u) * WG_SIZE;
        let dst_off = ((s + 1u) & 1u) * WG_SIZE;
        let d = 1u << s;
        var combined = scan_buf[src_off + lid];
        if lid >= d {
            combined = df_add(scan_buf[src_off + lid - d], combined);
        }
        scan_buf[dst_off + lid] = combined;
        workgroupBarrier();
    }

    let final_off = (LOG2_WG & 1u) * WG_SIZE;
    let b = wg_id.x * WG_SIZE + lid;
    if b < params.num_blocks {
        block_incl[b] = scan_buf[final_off + lid];
    }
    if lid == WG_SIZE - 1u {
        wg_sum[wg_id.x] = scan_buf[final_off + WG_SIZE - 1u];
    }
}

// Pass 2: single-workgroup exclusive scan across workgroup totals.
@compute @workgroup_size(256, 1, 1)
fn wg_scan(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lid = local_id.x;
    let w_start = lid * params.spine_chunk;

    var acc = vec2<f32>(0.0, 0.0);
    for (var c = 0u; c < params.spine_chunk; c = c + 1u) {
        let w = w_start + c;
        if w < params.num_wg {
            acc = df_add(acc, wg_sum[w]);
        }
    }

    scan_buf[lid] = acc;
    workgroupBarrier();

    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let src_off = (s & 1u) * WG_SIZE;
        let dst_off = ((s + 1u) & 1u) * WG_SIZE;
        let d = 1u << s;
        var combined = scan_buf[src_off + lid];
        if lid >= d {
            combined = df_add(scan_buf[src_off + lid - d], combined);
        }
        scan_buf[dst_off + lid] = combined;
        workgroupBarrier();
    }

    let final_off = (LOG2_WG & 1u) * WG_SIZE;
    var cur = vec2<f32>(0.0, 0.0);
    if lid > 0u {
        cur = scan_buf[final_off + lid - 1u];
    }
    for (var c = 0u; c < params.spine_chunk; c = c + 1u) {
        let w = w_start + c;
        if w < params.num_wg {
            wg_start[w] = cur;
            cur = df_add(cur, wg_sum[w]);
        }
    }
}

// Pass 3: resolve right and left prefix endpoints in LDS and write or accumulate outputs.
@compute @workgroup_size(256, 1, 1)
fn finalize(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let i_wg0 = wg_id.x * WG_LEN;
    if i_wg0 >= params.n {
        return;
    }
    if params.mode == MODE_ADD && i_wg0 + params.d >= params.n {
        return;
    }

    let i_wg_end = min(i_wg0 + WG_LEN, params.n);
    let m_wg0 = i_wg0 + params.d;
    let active_right = m_wg0 < params.n;

    var r_base = 0u;
    var m_wg_end = 0u;
    var tile_r_count = 0u;
    if active_right {
        m_wg_end = min(i_wg_end + params.d, params.n);
        r_base = (m_wg0 / BLOCK_K) * BLOCK_K;
        tile_r_count = m_wg_end - r_base;
    }

    for (var u = lid; u < tile_r_count; u = u + WG_SIZE) {
        let val = input[r_base + u];
        let blk = u / BLOCK_K;
        let off = u % BLOCK_K;
        tile[blk * TILE_STRIDE + off] = val;
    }
    workgroupBarrier();

    let i_0 = i_wg0 + lid * BLOCK_K;
    let i_1 = min(i_0 + BLOCK_K, i_wg_end);
    let m_0 = i_0 + params.d;
    let m_1 = min(i_1 + params.d, params.n);
    let has_right = active_right && (i_0 < i_1) && (m_0 < m_1);

    var pr: array<vec2<f32>, 8>;
    if has_right {
        let b_r = m_0 / BLOCK_K;
        var p_r = block_prefix(b_r);
        let b_r_start = b_r * BLOCK_K;
        for (var idx = b_r_start; idx < m_0; idx = idx + 1u) {
            p_r = df_add_f32(p_r, read_tile(idx - r_base));
        }
        let count_r = m_1 - m_0;
        for (var t = 0u; t < count_r; t = t + 1u) {
            p_r = df_add_f32(p_r, read_tile((m_0 + t) - r_base));
            pr[t] = p_r;
        }
    }
    workgroupBarrier();

    var l_base = 0u;
    var tile_l_count = 0u;
    if active_right && m_wg_end > params.w {
        let l_wg0 = max(m_wg0, params.w) - params.w;
        l_base = (l_wg0 / BLOCK_K) * BLOCK_K;
        let l_end = m_wg_end - params.w;
        tile_l_count = l_end - l_base;
    }

    for (var u = lid; u < tile_l_count; u = u + WG_SIZE) {
        let val = input[l_base + u];
        let blk = u / BLOCK_K;
        let off = u % BLOCK_K;
        tile[blk * TILE_STRIDE + off] = val;
    }
    workgroupBarrier();

    var out_vals: array<f32, 8>;
    for (var t = 0u; t < BLOCK_K; t = t + 1u) {
        out_vals[t] = 0.0;
    }

    if has_right {
        let count_r = m_1 - m_0;
        var p_l = vec2<f32>(0.0, 0.0);
        if m_1 > params.w {
            if m_0 >= params.w {
                let l_0 = m_0 - params.w;
                let b_l = l_0 / BLOCK_K;
                p_l = block_prefix(b_l);
                let b_l_start = b_l * BLOCK_K;
                for (var idx = b_l_start; idx < l_0; idx = idx + 1u) {
                    p_l = df_add_f32(p_l, read_tile(idx - l_base));
                }
                for (var t = 0u; t < count_r; t = t + 1u) {
                    p_l = df_add_f32(p_l, read_tile((l_0 + t) - l_base));
                    let sum = df_sub(pr[t], p_l);
                    let denom = f32(min(m_0 + t + 1u, params.w));
                    out_vals[t] = df_div_f32(sum, denom);
                }
            } else {
                for (var t = 0u; t < count_r; t = t + 1u) {
                    let m = m_0 + t;
                    if m >= params.w {
                        p_l = df_add_f32(p_l, read_tile((m - params.w) - l_base));
                    }
                    let sum = df_sub(pr[t], p_l);
                    let denom = f32(min(m + 1u, params.w));
                    out_vals[t] = df_div_f32(sum, denom);
                }
            }
        } else {
            for (var t = 0u; t < count_r; t = t + 1u) {
                let sum = pr[t];
                let denom = f32(min(m_0 + t + 1u, params.w));
                out_vals[t] = df_div_f32(sum, denom);
            }
        }
    }
    workgroupBarrier();

    let out_base = lid * TILE_STRIDE;
    for (var t = 0u; t < BLOCK_K; t = t + 1u) {
        tile[out_base + t] = out_vals[t];
    }
    workgroupBarrier();

    let wg_out_count = i_wg_end - i_wg0;
    for (var u = lid; u < wg_out_count; u = u + WG_SIZE) {
        let i = i_wg0 + u;
        let val = read_tile(u);
        if params.mode == MODE_ADD {
            if i + params.d < params.n {
                output[i] = output[i] + val;
            }
        } else {
            output[i] = val;
        }
    }
}

// Fast-path accumulate for azimuth passthrough (w < 2) without extra temporary buffers.
@compute @workgroup_size(256, 1, 1)
fn vec_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i < params.n {
        output[i] = output[i] + input[i];
    }
}
