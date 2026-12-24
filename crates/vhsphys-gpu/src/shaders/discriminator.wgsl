// Continuous-time Schmitt limiter and delay-line FM discriminator matching
// vhsphys_core::ntsc::electronics::discriminate.

const WG_SIZE: u32 = 256u;
const SCAN_ITEMS_PER_THREAD: u32 = 4u;
const SCAN_BLOCK_SIZE: u32 = 1024u;
const CELL_WIDTH: f32 = 0.25;
const INV_CELL_WIDTH: f32 = 4.0;
// 256 output samples span 4 * 256 fine cells plus 3 halo cells (1 before, 2 after).
const FINE_TILE_LEN: u32 = 1027u;

struct Params {
    n: u32,
    num_blocks: u32,
    delay_int: i32,
    _pad0: u32,
    th: f32,
    delay_frac: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read_write> state: array<u32>;
@group(0) @binding(4) var<storage, read_write> block_max: array<u32>;

var<workgroup> smem_scan: array<u32, WG_SIZE>;
var<workgroup> smem_fine: array<f32, 1028u>;

// Encodes a decisive sample index and polarity as `(idx << 1) | pol` (pol=1 for +1, 0 for -1);
// non-decisive samples encode to 0, which is the identity of max().
fn tagged_sample(idx: u32) -> u32 {
    if idx >= params.n {
        return 0u;
    }
    let v = input[idx];
    if idx == 0u {
        return select(0u, 1u, v >= 0.0);
    }
    if v > params.th {
        return (idx << 1u) | 1u;
    }
    if v < -params.th {
        return idx << 1u;
    }
    return 0u;
}

// Pass 1: reduce each 1024-sample block to its last decisive sample tag.
@compute @workgroup_size(256, 1, 1)
fn limiter_reduce(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let base = wg_id.x * SCAN_BLOCK_SIZE + lid * SCAN_ITEMS_PER_THREAD;

    var m = tagged_sample(base);
    m = max(m, tagged_sample(base + 1u));
    m = max(m, tagged_sample(base + 2u));
    m = max(m, tagged_sample(base + 3u));

    smem_scan[lid] = m;
    workgroupBarrier();

    var stride = WG_SIZE >> 1u;
    loop {
        if stride == 0u {
            break;
        }
        if lid < stride {
            smem_scan[lid] = max(smem_scan[lid], smem_scan[lid + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if lid == 0u {
        block_max[wg_id.x] = smem_scan[0u];
    }
}

// Pass 2: exclusive prefix max scan over block maxima in a single workgroup.
@compute @workgroup_size(256, 1, 1)
fn limiter_scan_blocks(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lid = local_id.x;
    let chunk = (params.num_blocks + WG_SIZE - 1u) / WG_SIZE;
    let start = lid * chunk;
    let end = min(start + chunk, params.num_blocks);

    var acc = 0u;
    for (var b = start; b < end; b = b + 1u) {
        acc = max(acc, block_max[b]);
    }
    smem_scan[lid] = acc;
    workgroupBarrier();

    for (var s = 0u; s < 8u; s = s + 1u) {
        let d = 1u << s;
        var combined = smem_scan[lid];
        if lid >= d {
            combined = max(combined, smem_scan[lid - d]);
        }
        workgroupBarrier();
        smem_scan[lid] = combined;
        workgroupBarrier();
    }

    var running = 0u;
    if lid > 0u {
        running = smem_scan[lid - 1u];
    }
    for (var b = start; b < end; b = b + 1u) {
        let cur = block_max[b];
        block_max[b] = running;
        running = max(running, cur);
    }
}

// Pass 3: propagate block prefixes across each block and write per-sample polarity (0 or 1).
@compute @workgroup_size(256, 1, 1)
fn limiter_resolve(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let base = wg_id.x * SCAN_BLOCK_SIZE + lid * SCAN_ITEMS_PER_THREAD;

    let m0 = tagged_sample(base);
    let m1 = max(m0, tagged_sample(base + 1u));
    let m2 = max(m1, tagged_sample(base + 2u));
    let m3 = max(m2, tagged_sample(base + 3u));

    smem_scan[lid] = m3;
    workgroupBarrier();

    for (var s = 0u; s < 8u; s = s + 1u) {
        let d = 1u << s;
        var combined = smem_scan[lid];
        if lid >= d {
            combined = max(combined, smem_scan[lid - d]);
        }
        workgroupBarrier();
        smem_scan[lid] = combined;
        workgroupBarrier();
    }

    var local_prefix = 0u;
    if lid > 0u {
        local_prefix = smem_scan[lid - 1u];
    }
    let prefix = max(block_max[wg_id.x], local_prefix);

    if base < params.n {
        state[base] = max(prefix, m0) & 1u;
    }
    if base + 1u < params.n {
        state[base + 1u] = max(prefix, m1) & 1u;
    }
    if base + 2u < params.n {
        state[base + 2u] = max(prefix, m2) & 1u;
    }
    if base + 3u < params.n {
        state[base + 3u] = max(prefix, m3) & 1u;
    }
}

fn edge_frac(k: u32, next_pos: bool) -> f32 {
    let a = input[k];
    let b = input[k + 1u];
    let level = select(-params.th, params.th, next_pos);
    return (level - a) / (b - a);
}

fn state_sign(s: u32) -> f32 {
    return select(-1.0, 1.0, s != 0u);
}

// Closed-form integral of limited(t) * limited(t - delay) over 1/4-sample cell `c`.
fn eval_cell(c: u32) -> f32 {
    let i_base = c >> 2u;
    let q = c & 3u;
    let cell_lo = f32(q) * CELL_WIDTH;
    let cell_hi = cell_lo + CELL_WIDTH;
    let last_interval = params.n - 1u;

    // Undelayed wave lies inside [i_base, i_base + 1), which has at most one edge.
    var w_start = state[i_base];
    var p0 = 1.0;
    if i_base < last_interval {
        let s_next = state[i_base + 1u];
        if s_next != w_start {
            let frac = edge_frac(i_base, s_next != 0u);
            if frac < cell_lo {
                w_start = s_next;
            } else if frac < cell_hi {
                p0 = clamp((frac - cell_lo) * INV_CELL_WIDTH, 0.0, 1.0);
            }
        }
    }

    // Delayed wave time u = t - delay relative to integer k0 so fractions stay in [0, 1).
    let rel_q = cell_lo - params.delay_frac;
    var k0 = i32(i_base) - params.delay_int;
    var u0_frac = rel_q;
    if rel_q < 0.0 {
        let shifted = rel_q + 1.0;
        if shifted < 1.0 {
            k0 = k0 - 1;
            u0_frac = shifted;
        } else {
            u0_frac = 0.0;
        }
    }
    let u1_frac = u0_frac + CELL_WIDTH;

    var d_start: u32;
    var p1 = 1.0;
    var p2 = 1.0;

    if k0 < 0 {
        // Before t = 0, the CPU holds the initial limiter state steady.
        d_start = state[0u];
    } else if u32(k0) >= last_interval {
        d_start = state[last_interval];
    } else {
        let uk0 = u32(k0);
        let s0 = state[uk0];
        let s1 = state[uk0 + 1u];
        d_start = s0;
        if s1 != s0 {
            let frac0 = edge_frac(uk0, s1 != 0u);
            if frac0 < u0_frac {
                d_start = s1;
            } else if frac0 < u1_frac {
                p1 = clamp((frac0 - u0_frac) * INV_CELL_WIDTH, 0.0, 1.0);
            }
        }
    }

    // Non-quarter-sample delays can straddle k0 + 1, allowing a second delayed edge in the cell.
    if u1_frac > 1.0 {
        let k1 = k0 + 1;
        if k1 >= 0 && u32(k1) < last_interval {
            let uk1 = u32(k1);
            let s1 = state[uk1];
            let s2 = state[uk1 + 1u];
            if s2 != s1 {
                let frac1 = edge_frac(uk1, s2 != 0u);
                let upper_1 = u1_frac - 1.0;
                if frac1 < upper_1 {
                    p2 = clamp((1.0 - u0_frac + frac1) * INV_CELL_WIDTH, 0.0, 1.0);
                }
            }
        }
    }

    // Sort up to three normalized edge positions in [0, 1] ascending.
    if p0 > p1 {
        let tmp = p0;
        p0 = p1;
        p1 = tmp;
    }
    if p1 > p2 {
        let tmp = p1;
        p1 = p2;
        p2 = tmp;
    }
    if p0 > p1 {
        let tmp = p0;
        p0 = p1;
        p1 = tmp;
    }

    let s = state_sign(w_start) * state_sign(d_start);
    return s * (2.0 * (p0 - p1 + p2) - 1.0);
}

// Pass 4: evaluate the 1/4-sample cells into workgroup memory and apply the 7-tap triangle / 16.
@compute @workgroup_size(256, 1, 1)
fn discriminate_integrate(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let k_start = wg_id.x * WG_SIZE;
    let total_cells = i32(params.n * 4u);
    let tile_origin = i32(k_start * 4u) - 1;

    var t = lid;
    loop {
        if t >= FINE_TILE_LEN {
            break;
        }
        let cell_idx = tile_origin + i32(t);
        if cell_idx < 0 || cell_idx >= total_cells {
            smem_fine[t] = 0.0;
        } else {
            smem_fine[t] = eval_cell(u32(cell_idx));
        }
        t = t + WG_SIZE;
    }

    workgroupBarrier();

    let k = k_start + lid;
    if k >= params.n {
        return;
    }

    let base = lid * 4u;
    let v = smem_fine[base]
        + 2.0 * smem_fine[base + 1u]
        + 3.0 * smem_fine[base + 2u]
        + 4.0 * smem_fine[base + 3u]
        + 3.0 * smem_fine[base + 4u]
        + 2.0 * smem_fine[base + 5u]
        + smem_fine[base + 6u];
    output[k] = v / 16.0;
}
