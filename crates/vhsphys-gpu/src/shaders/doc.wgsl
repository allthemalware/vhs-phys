// Three-stage exact dropout compensator (DOC) matching vhsphys_core::electronics:
// Stage A: max-plus tropical semiring reduce-then-scan for envelope env[i].
// Stage B: 7-state FSM encoded as 21-bit packed u32 function composition scan.
// Stage C: coalesced residue-line 1H recirculation walk.

const WG_SIZE: u32 = 256u;
const LOG2_WG: u32 = 8u;
const BLOCK_K: u32 = 8u;
const BLOCK_MASK: u32 = 7u;
const BLOCK_SHIFT: u32 = 3u;
// Pad per-thread rows by +1 so sequential LDS reads avoid 32-bank conflicts.
const TILE_STRIDE: u32 = 9u;
const WG_SPAN: u32 = 2048u;
// 256 * 9 floats = 9,216 bytes; combined with smem_u32 (2,048 bytes) = 11,264 bytes (<= 16,384).
const SMEM_FLOATS: u32 = 2304u;
const SMEM_U32S: u32 = 512u;
// Binary powers gamma^(BLOCK_K * 2^p) covering lengths up to MAX_LEN = 2^22.
const NUM_GAMMA_POWS: u32 = 19u;
// Coalesced line-residue workgroup width for 1H recirculation.
const RECIRC_WG_SIZE: u32 = 64u;

// 21-bit packed function tables f: {0..6} -> {0..6} stored as (f(s) << (3 * s)):
// 0=(inactive,0), 1=(active,0), 2=(active,5), 3=(active,4), 4=(active,3), 5=(active,2), 6=(active,1).
const FSM_IDENTITY: u32 = 0x1AC688u;
// For e > rel on active states 1..=6: 1->2, 2->3, 3->4, 4->5, 5->6, 6->0.
const FSM_HIGH_RELEASE: u32 = 0x0358D0u;
// For e <= rel on active states 1..=6: all reset hold to 0 (state 1).
const FSM_HIGH_HOLD_RESET: u32 = 0x049248u;

struct Params {
    n: u32,
    num_blocks: u32,
    num_wg: u32,
    spine_chunk: u32,
    spine_log2_chunk: u32,
    line_len: u32,
    active_residues: u32,
    bb_len: u32,
    os: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    reference: f32,
    gamma: f32,
    trip: f32,
    rel: f32,
    recirculation: f32,
    _fpad0: f32,
    _fpad1: f32,
    _fpad2: f32,
    // Each entry holds (gamma^(BLOCK_K * 2^p), 0, 0, 0) for 16-byte uniform stride.
    gamma_pows: array<vec4<f32>, NUM_GAMMA_POWS>,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> data_rw: array<f32>;
@group(0) @binding(3) var<storage, read_write> env_block_incl: array<f32>;
@group(0) @binding(4) var<storage, read_write> env_wg_sum: array<f32>;
@group(0) @binding(5) var<storage, read_write> env_wg_start: array<f32>;
@group(0) @binding(6) var<storage, read_write> fsm_block_incl: array<u32>;
@group(0) @binding(7) var<storage, read_write> fsm_wg_sum: array<u32>;
@group(0) @binding(8) var<storage, read_write> fsm_wg_start: array<u32>;
@group(0) @binding(9) var<storage, read_write> doc_mask: array<u32>;
@group(0) @binding(10) var<storage, read> doc_mask_ro: array<u32>;
@group(0) @binding(11) var<storage, read_write> dropout_bb: array<u32>;

var<workgroup> smem: array<f32, SMEM_FLOATS>;
var<workgroup> smem_u32: array<u32, SMEM_U32S>;

fn load_tile(wg_idx: u32, lid: u32) {
    let wg_base = wg_idx * WG_SPAN;
    for (var c = 0u; c < BLOCK_K; c = c + 1u) {
        let t = c * WG_SIZE + lid;
        let idx = wg_base + t;
        var v = 0.0;
        if idx < params.n {
            v = src[idx];
        }
        let slot = (t >> BLOCK_SHIFT) * TILE_STRIDE + (t & BLOCK_MASK);
        smem[slot] = v;
    }
}

fn resolve_env_start(wg_idx: u32, lid: u32, b: u32) -> f32 {
    var s_prop = env_wg_start[wg_idx];
    for (var bit = 0u; bit < LOG2_WG; bit = bit + 1u) {
        if ((lid >> bit) & 1u) != 0u {
            s_prop = s_prop * params.gamma_pows[bit].x;
        }
    }
    var local_excl = 0.0;
    if lid > 0u {
        local_excl = env_block_incl[b - 1u];
    }
    return max(local_excl, s_prop);
}

fn fsm_eval(f: u32, s: u32) -> u32 {
    return (f >> (s * 3u)) & 7u;
}

// Function composition (g o f)(s) = g(f(s)) where f precedes g in sample order.
fn fsm_compose(g: u32, f: u32) -> u32 {
    return (fsm_eval(g, f & 7u))
        | (fsm_eval(g, (f >> 3u) & 7u) << 3u)
        | (fsm_eval(g, (f >> 6u) & 7u) << 6u)
        | (fsm_eval(g, (f >> 9u) & 7u) << 9u)
        | (fsm_eval(g, (f >> 12u) & 7u) << 12u)
        | (fsm_eval(g, (f >> 15u) & 7u) << 15u)
        | (fsm_eval(g, (f >> 18u) & 7u) << 18u);
}

fn fsm_step(e: f32) -> u32 {
    let s0 = select(0u, 1u, e < params.trip);
    let hi = select(FSM_HIGH_HOLD_RESET, FSM_HIGH_RELEASE, e > params.rel);
    return hi | s0;
}

// Stage A Pass 1+2: tropical block maxima and workgroup scan of env[i].
@compute @workgroup_size(256, 1, 1)
fn env_local_scan(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    load_tile(wg_id.x, lid);
    workgroupBarrier();

    let b = wg_id.x * WG_SIZE + lid;
    var e = 0.0;
    if b < params.num_blocks {
        let base_slot = lid * TILE_STRIDE;
        let start = b * BLOCK_K;
        for (var k = 0u; k < BLOCK_K; k = k + 1u) {
            let idx = start + k;
            if idx >= params.n {
                break;
            }
            e = max(abs(smem[base_slot + k]), e * params.gamma);
        }
    }
    workgroupBarrier();

    smem[lid] = e;
    workgroupBarrier();

    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let src_off = (s & 1u) * WG_SIZE;
        let dst_off = ((s + 1u) & 1u) * WG_SIZE;
        let d = 1u << s;
        var val = smem[src_off + lid];
        if lid >= d {
            val = max(val, smem[src_off + lid - d] * params.gamma_pows[s].x);
        }
        smem[dst_off + lid] = val;
        workgroupBarrier();
    }

    let incl = smem[lid];
    if b < params.num_blocks {
        env_block_incl[b] = incl;
    }
    if lid == WG_SIZE - 1u {
        env_wg_sum[wg_id.x] = incl;
    }
}

// Stage A Pass 3: single-workgroup spine scan propagating initial env[-1] = reference.
@compute @workgroup_size(256, 1, 1)
fn env_wg_scan(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lid = local_id.x;
    let w_start = lid * params.spine_chunk;
    let wg_pow = params.gamma_pows[LOG2_WG].x;

    var acc = 0.0;
    for (var c = 0u; c < params.spine_chunk; c = c + 1u) {
        let w = w_start + c;
        if w < params.num_wg {
            acc = max(acc * wg_pow, env_wg_sum[w]);
        }
    }

    smem[lid] = acc;
    workgroupBarrier();

    let chunk_pow_base = LOG2_WG + params.spine_log2_chunk;
    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let src_off = (s & 1u) * WG_SIZE;
        let dst_off = ((s + 1u) & 1u) * WG_SIZE;
        let d = 1u << s;
        var val = smem[src_off + lid];
        if lid >= d {
            val = max(val, smem[src_off + lid - d] * params.gamma_pows[chunk_pow_base + s].x);
        }
        smem[dst_off + lid] = val;
        workgroupBarrier();
    }

    var chunk_excl = 0.0;
    if lid > 0u {
        chunk_excl = smem[lid - 1u];
    }

    var prop_init = params.reference;
    for (var bit = 0u; bit < LOG2_WG; bit = bit + 1u) {
        if ((lid >> bit) & 1u) != 0u {
            prop_init = prop_init * params.gamma_pows[chunk_pow_base + bit].x;
        }
    }

    var cur_start = max(chunk_excl, prop_init);
    for (var c = 0u; c < params.spine_chunk; c = c + 1u) {
        let w = w_start + c;
        if w < params.num_wg {
            env_wg_start[w] = cur_start;
            cur_start = max(cur_start * wg_pow, env_wg_sum[w]);
        }
    }
}

// Stage B Pass 1+2: resolve env[i] on the fly and scan packed 7-state FSM maps.
@compute @workgroup_size(256, 1, 1)
fn fsm_local_scan(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    load_tile(wg_id.x, lid);
    workgroupBarrier();

    let b = wg_id.x * WG_SIZE + lid;
    var f_block = FSM_IDENTITY;
    if b < params.num_blocks {
        var e = resolve_env_start(wg_id.x, lid, b);
        let base_slot = lid * TILE_STRIDE;
        let start = b * BLOCK_K;
        for (var k = 0u; k < BLOCK_K; k = k + 1u) {
            let idx = start + k;
            if idx >= params.n {
                break;
            }
            e = max(abs(smem[base_slot + k]), e * params.gamma);
            f_block = fsm_compose(fsm_step(e), f_block);
        }
    }

    smem_u32[lid] = f_block;
    workgroupBarrier();

    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let src_off = (s & 1u) * WG_SIZE;
        let dst_off = ((s + 1u) & 1u) * WG_SIZE;
        let d = 1u << s;
        var val = smem_u32[src_off + lid];
        if lid >= d {
            val = fsm_compose(val, smem_u32[src_off + lid - d]);
        }
        smem_u32[dst_off + lid] = val;
        workgroupBarrier();
    }

    let incl = smem_u32[lid];
    if b < params.num_blocks {
        fsm_block_incl[b] = incl;
    }
    if lid == WG_SIZE - 1u {
        fsm_wg_sum[wg_id.x] = incl;
    }
}

// Stage B Pass 3: single-workgroup FSM spine scan from initial state 0 (inactive, hold=0).
@compute @workgroup_size(256, 1, 1)
fn fsm_wg_scan(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lid = local_id.x;
    let w_start = lid * params.spine_chunk;

    var acc = FSM_IDENTITY;
    for (var c = 0u; c < params.spine_chunk; c = c + 1u) {
        let w = w_start + c;
        if w < params.num_wg {
            acc = fsm_compose(fsm_wg_sum[w], acc);
        }
    }

    smem_u32[lid] = acc;
    workgroupBarrier();

    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let src_off = (s & 1u) * WG_SIZE;
        let dst_off = ((s + 1u) & 1u) * WG_SIZE;
        let d = 1u << s;
        var val = smem_u32[src_off + lid];
        if lid >= d {
            val = fsm_compose(val, smem_u32[src_off + lid - d]);
        }
        smem_u32[dst_off + lid] = val;
        workgroupBarrier();
    }

    // Initial state at sample 0 is always 0 (inactive, hold = 0).
    var s_cur = 0u;
    if lid > 0u {
        s_cur = fsm_eval(smem_u32[lid - 1u], 0u);
    }

    for (var c = 0u; c < params.spine_chunk; c = c + 1u) {
        let w = w_start + c;
        if w < params.num_wg {
            fsm_wg_start[w] = s_cur;
            s_cur = fsm_eval(fsm_wg_sum[w], s_cur);
        }
    }
}

// Stage B Pass 4: resolve per-sample FSM state and write coalesced 0/1 RF doc_mask.
@compute @workgroup_size(256, 1, 1)
fn fsm_finalize(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    load_tile(wg_id.x, lid);
    workgroupBarrier();

    let b = wg_id.x * WG_SIZE + lid;
    if b < params.num_blocks {
        var e = resolve_env_start(wg_id.x, lid, b);
        var s = fsm_wg_start[wg_id.x];
        if lid > 0u {
            s = fsm_eval(fsm_block_incl[b - 1u], s);
        }
        let base_slot = lid * TILE_STRIDE;
        let start = b * BLOCK_K;
        for (var k = 0u; k < BLOCK_K; k = k + 1u) {
            let idx = start + k;
            if idx >= params.n {
                break;
            }
            e = max(abs(smem[base_slot + k]), e * params.gamma);
            s = fsm_eval(fsm_step(e), s);
            smem[base_slot + k] = select(0.0, 1.0, s != 0u && idx >= params.line_len);
        }
    }
    workgroupBarrier();

    let wg_base = wg_id.x * WG_SPAN;
    for (var c = 0u; c < BLOCK_K; c = c + 1u) {
        let t = c * WG_SIZE + lid;
        let idx = wg_base + t;
        if idx < params.n {
            let slot = (t >> BLOCK_SHIFT) * TILE_STRIDE + (t & BLOCK_MASK);
            doc_mask[idx] = select(0u, 1u, smem[slot] != 0.0);
        }
    }
}

// Stage C: coalesced residue-line walk handling arbitrary cascading 1H dropouts.
@compute @workgroup_size(64, 1, 1)
fn recirculate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let r = gid.x;
    if r >= params.active_residues {
        return;
    }

    var prev = data_rw[r];
    var idx = r + params.line_len;
    loop {
        if idx >= params.n {
            break;
        }
        if doc_mask_ro[idx] != 0u {
            prev = prev * params.recirculation;
            data_rw[idx] = prev;
        } else {
            prev = data_rw[idx];
        }
        idx = idx + params.line_len;
    }
}

@compute @workgroup_size(256, 1, 1)
fn clear_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx < params.n {
        doc_mask[idx] = 0u;
    }
}

@compute @workgroup_size(256, 1, 1)
fn extract_dropout_bb(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if k >= params.bb_len {
        return;
    }
    let base = k * params.os;
    var is_active = 0u;
    for (var j = 0u; j < params.os; j = j + 1u) {
        is_active = is_active | doc_mask_ro[base + j];
    }
    dropout_bb[k] = select(0u, 1u, is_active != 0u);
}
