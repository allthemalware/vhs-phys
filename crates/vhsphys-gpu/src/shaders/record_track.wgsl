// Continuous-signal VHS baseband-to-RF track recording kernels matching
// vhsphys_core::record::record_track with compensated double-f32 phase accumulation,
// reduce-then-scan hysteresis state resolution, and prefix-sum stream compaction.

const WG_SIZE: u32 = 256u;
const LOG2_WG: u32 = 8u;

const PHASE_BLOCK_K: u32 = 8u;
const PHASE_TILE_STRIDE: u32 = 9u;
const PHASE_WG_SPAN: u32 = 2048u;

const FSM_ITEMS: u32 = 4u;
const FSM_BLOCK: u32 = 1024u;

const BB_PER_LINE: u32 = 910u;
const RF_PER_LINE: u32 = 2730u;
const OS_FACTOR: u32 = 3u;

// Clears the low 12 mantissa bits for exact Veltkamp splitting under FMA contraction.
const SPLIT_MASK: u32 = 0xFFFFF000u;

// Combined workgroup storage across the module is 11,264 bytes (<= 16,384 byte limit).
const SMEM_F32_WORDS: u32 = 2304u;
const SMEM_U32_WORDS: u32 = 512u;

struct Params {
    tot_bb: u32,
    tot_rf: u32,
    n_rf: u32,
    pad_bb: u32,

    off_rf: u32,
    bb0_line_mod2: u32,
    bb0_col: u32,
    rf_r0: u32,

    burst_start: u32,
    burst_end: u32,
    v_switch_en: u32,
    phase_blocks: u32,

    phase_wg: u32,
    phase_spine_chunk: u32,
    fsm_blocks: u32,
    fsm_spine_chunk: u32,

    max_transitions: u32,
    // Runtime-zero bitmask preventing compiler reassociation of two_sum.
    zero_mask: u32,
    _pad0: u32,
    _pad1: u32,

    burst_boost: f32,
    sub_gain: f32,
    sub_clip: f32,
    dark_clip_ire: f32,

    white_clip_ire: f32,
    chroma_amp: f32,
    drive_offset: f32,
    relay_threshold: f32,

    // Packed df32 coefficients: (c0.hi, c0.lo, c1.hi, c1.lo).
    fm_c0_c1: vec4<f32>,
    // Packed df32 2*pi constant: (two_pi.hi, two_pi.lo, 0, 0).
    two_pi_df: vec4<f32>,
    // Precomputed colour-under carrier line rotation (cos, sin, 0, 0) for (line - line0) mod 8.
    line_rot: array<vec4<f32>, 8>,
}

struct GpuTransition {
    t_int: i32,
    t_frac: f32,
    s: i32,
    _pad: i32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src0_f32: array<f32>;
@group(0) @binding(2) var<storage, read> src1_f32: array<f32>;
@group(0) @binding(3) var<storage, read> src2_f32: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst0_f32: array<f32>;
@group(0) @binding(5) var<storage, read_write> dst1_f32: array<f32>;
@group(0) @binding(6) var<storage, read> carrier_table: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> block_incl_df: array<vec2<f32>>;
@group(0) @binding(8) var<storage, read_write> wg_sum_df: array<vec2<f32>>;
@group(0) @binding(9) var<storage, read_write> wg_start_df: array<vec2<f32>>;
@group(0) @binding(10) var<storage, read_write> fsm_block_max: array<u32>;
@group(0) @binding(11) var<storage, read_write> packed_flags: array<u32>;
@group(0) @binding(12) var<storage, read_write> wg_tr_counts: array<u32>;
@group(0) @binding(13) var<storage, read_write> count_buf: array<u32>;
@group(0) @binding(14) var<storage, read_write> out_transitions: array<GpuTransition>;

var<workgroup> smem_f32: array<f32, SMEM_F32_WORDS>;
var<workgroup> smem_u32: array<u32, SMEM_U32_WORDS>;

fn two_sum(a: f32, b: f32) -> vec2<f32> {
    let s = a + b;
    let s_op = bitcast<f32>(bitcast<u32>(s) ^ params.zero_mask);
    let v = s_op - a;
    let v_op = bitcast<f32>(bitcast<u32>(v) ^ params.zero_mask);
    let e = (a - (s_op - v_op)) + (b - v_op);
    return vec2<f32>(s, e);
}

fn split_f32(a: f32) -> vec2<f32> {
    let a_hi = bitcast<f32>(bitcast<u32>(a) & SPLIT_MASK);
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
    let lo = s.y + a.y;
    return two_sum(s.x, lo);
}

fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let p = two_prod(a.x, b.x);
    let lo = p.y + (a.x * b.y + a.y * b.x);
    return two_sum(p.x, lo);
}

fn df_mul_f32(a: vec2<f32>, b: f32) -> vec2<f32> {
    let p = two_prod(a.x, b);
    let lo = p.y + a.y * b;
    return two_sum(p.x, lo);
}

fn wrap_unit_df(v: vec2<f32>) -> vec2<f32> {
    let k = floor(v.x + v.y);
    var r = df_add_f32(v, -k);
    if (r.x > 1.0) || (r.x == 1.0 && r.y >= 0.0) {
        r = df_add_f32(r, -1.0);
    } else if (r.x < 0.0) || (r.x == 0.0 && r.y < 0.0) {
        r = df_add_f32(r, 1.0);
    }
    return r;
}

fn df_add_unit(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    var s = df_add(a, b);
    if (s.x > 1.0) || (s.x == 1.0 && s.y >= 0.0) {
        s = df_add_f32(s, -1.0);
    } else if (s.x < 0.0) || (s.x == 0.0 && s.y < 0.0) {
        s = df_add_f32(s, 1.0);
    }
    return s;
}

fn sample_dcyc(y_val: f32) -> vec2<f32> {
    let yc = clamp(y_val, params.dark_clip_ire, params.white_clip_ire);
    let dcyc = df_add(params.fm_c0_c1.xy, df_mul_f32(params.fm_c0_c1.zw, yc));
    return wrap_unit_df(dcyc);
}

fn eval_cubic(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
    let b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
    let c = -0.5 * p0 + 0.5 * p2;
    return ((a * t + b) * t + c) * t + p1;
}

// Resets output transition count to zero for empty-window invocations.
@compute @workgroup_size(1, 1, 1)
fn clear_count() {
    count_buf[0u] = 0u;
}

// Applies PAL alternate-line V inversion and horizontal colour-burst boost.
@compute @workgroup_size(256, 1, 1)
fn chroma_prep(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let i = global_id.x;
    if i >= params.tot_bb {
        return;
    }
    var cu_val = src0_f32[i];
    var cv_val = src1_f32[i];
    let col_sum = params.bb0_col + i;
    let line_off = col_sum / BB_PER_LINE;
    let col = col_sum - line_off * BB_PER_LINE;
    if (params.v_switch_en != 0u) && (((params.bb0_line_mod2 + line_off) & 1u) == 1u) {
        cv_val = -cv_val;
    }
    if (col >= params.burst_start) && (col < params.burst_end) {
        cu_val = cu_val * params.burst_boost;
        cv_val = cv_val * params.burst_boost;
    }
    dst0_f32[i] = cu_val;
    dst1_f32[i] = cv_val;
}

// 3x Catmull-Rom cubic upsampling matching vhsphys_core::dsp::upsample3.
@compute @workgroup_size(256, 1, 1)
fn upsample3(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let n = params.tot_bb;
    let k = global_id.x;
    if k >= n {
        return;
    }
    let km1 = select(0u, k - 1u, k > 0u);
    let kp1 = min(k + 1u, n - 1u);
    let kp2 = min(k + 2u, n - 1u);
    let p0 = src0_f32[km1];
    let p1 = src0_f32[k];
    let p2 = src0_f32[kp1];
    let p3 = src0_f32[kp2];
    let out_base = k * OS_FACTOR;
    dst0_f32[out_base] = p1;
    dst0_f32[out_base + 1u] = eval_cubic(p0, p1, p2, p3, 1.0 / 3.0);
    dst0_f32[out_base + 2u] = eval_cubic(p0, p1, p2, p3, 2.0 / 3.0);
}

// Sub-preemphasis diode limiter added directly when no post-limiter high-pass is configured.
@compute @workgroup_size(256, 1, 1)
fn sub_emph_limit_add(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let i = global_id.x;
    if i >= params.tot_rf {
        return;
    }
    let u = src0_f32[i] * params.sub_gain;
    let l = params.sub_clip * u / (params.sub_clip + abs(u));
    dst0_f32[i] = src1_f32[i] + l;
}

// Sub-preemphasis diode limiter output before optional post-limiter high-pass.
@compute @workgroup_size(256, 1, 1)
fn sub_emph_limit(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let i = global_id.x;
    if i >= params.tot_rf {
        return;
    }
    let u = src0_f32[i] * params.sub_gain;
    dst0_f32[i] = params.sub_clip * u / (params.sub_clip + abs(u));
}

// Adds post-limiter high-pass boost back onto the baseband-upsampled luma signal.
@compute @workgroup_size(256, 1, 1)
fn sub_emph_add(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let i = global_id.x;
    if i >= params.tot_rf {
        return;
    }
    dst0_f32[i] = src1_f32[i] + src0_f32[i];
}

// FM phase scan pass 1: coalesced tile load, sequential mod-1 cycles per block, and WG scan.
@compute @workgroup_size(256, 1, 1)
fn fm_phase_local_scan(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let wg_base = wg_id.x * PHASE_WG_SPAN;

    for (var k = 0u; k < PHASE_BLOCK_K; k = k + 1u) {
        let u = k * WG_SIZE + lid;
        let g = wg_base + u;
        let val = select(0.0, src0_f32[g], g < params.tot_rf);
        let blk = u >> 3u;
        let off = u & 7u;
        smem_f32[blk * PHASE_TILE_STRIDE + off] = val;
    }
    workgroupBarrier();

    let tile_base = lid * PHASE_TILE_STRIDE;
    let thread_g = wg_base + lid * PHASE_BLOCK_K;
    var acc = vec2<f32>(0.0, 0.0);
    for (var t = 0u; t < PHASE_BLOCK_K; t = t + 1u) {
        if (thread_g + t) < params.tot_rf {
            acc = df_add_unit(acc, sample_dcyc(smem_f32[tile_base + t]));
        }
    }
    workgroupBarrier();

    smem_f32[lid] = acc.x;
    smem_f32[WG_SIZE + lid] = acc.y;
    workgroupBarrier();

    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let src_off = (s & 1u) * 512u;
        let dst_off = ((s + 1u) & 1u) * 512u;
        let d = 1u << s;
        var cur = vec2<f32>(smem_f32[src_off + lid], smem_f32[src_off + WG_SIZE + lid]);
        if lid >= d {
            let prev = vec2<f32>(
                smem_f32[src_off + lid - d],
                smem_f32[src_off + WG_SIZE + lid - d],
            );
            cur = df_add_unit(prev, cur);
        }
        smem_f32[dst_off + lid] = cur.x;
        smem_f32[dst_off + WG_SIZE + lid] = cur.y;
        workgroupBarrier();
    }

    let blk_idx = wg_id.x * WG_SIZE + lid;
    if blk_idx < params.phase_blocks {
        block_incl_df[blk_idx] = vec2<f32>(smem_f32[lid], smem_f32[WG_SIZE + lid]);
    }
    if lid == (WG_SIZE - 1u) {
        wg_sum_df[wg_id.x] = vec2<f32>(smem_f32[lid], smem_f32[WG_SIZE + lid]);
    }
}

// FM phase scan pass 2: single-workgroup exclusive mod-1 scan over workgroup totals.
@compute @workgroup_size(256, 1, 1)
fn fm_phase_wg_scan(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lid = local_id.x;
    let start = lid * params.phase_spine_chunk;
    let end = min(start + params.phase_spine_chunk, params.phase_wg);

    var acc = vec2<f32>(0.0, 0.0);
    for (var w = start; w < end; w = w + 1u) {
        acc = df_add_unit(acc, wg_sum_df[w]);
    }

    smem_f32[lid] = acc.x;
    smem_f32[WG_SIZE + lid] = acc.y;
    workgroupBarrier();

    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let src_off = (s & 1u) * 512u;
        let dst_off = ((s + 1u) & 1u) * 512u;
        let d = 1u << s;
        var cur = vec2<f32>(smem_f32[src_off + lid], smem_f32[src_off + WG_SIZE + lid]);
        if lid >= d {
            let prev = vec2<f32>(
                smem_f32[src_off + lid - d],
                smem_f32[src_off + WG_SIZE + lid - d],
            );
            cur = df_add_unit(prev, cur);
        }
        smem_f32[dst_off + lid] = cur.x;
        smem_f32[dst_off + WG_SIZE + lid] = cur.y;
        workgroupBarrier();
    }

    var running = vec2<f32>(0.0, 0.0);
    if lid > 0u {
        running = vec2<f32>(smem_f32[lid - 1u], smem_f32[WG_SIZE + lid - 1u]);
    }
    for (var w = start; w < end; w = w + 1u) {
        let cur = wg_sum_df[w];
        wg_start_df[w] = running;
        running = df_add_unit(running, cur);
    }
}

// FM phase scan pass 3: propagate prefixes, evaluate sin(2*pi*frac), and write FM carrier.
@compute @workgroup_size(256, 1, 1)
fn fm_phase_finalize(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let wg_base = wg_id.x * PHASE_WG_SPAN;

    for (var k = 0u; k < PHASE_BLOCK_K; k = k + 1u) {
        let u = k * WG_SIZE + lid;
        let g = wg_base + u;
        let val = select(0.0, src0_f32[g], g < params.tot_rf);
        let blk = u >> 3u;
        let off = u & 7u;
        smem_f32[blk * PHASE_TILE_STRIDE + off] = val;
    }
    workgroupBarrier();

    let blk_idx = wg_id.x * WG_SIZE + lid;
    var phase = wg_start_df[wg_id.x];
    if lid > 0u {
        phase = df_add_unit(phase, block_incl_df[blk_idx - 1u]);
    }

    let tile_base = lid * PHASE_TILE_STRIDE;
    let thread_g = wg_base + lid * PHASE_BLOCK_K;
    for (var t = 0u; t < PHASE_BLOCK_K; t = t + 1u) {
        let g = thread_g + t;
        if g < params.tot_rf {
            phase = df_add_unit(phase, sample_dcyc(smem_f32[tile_base + t]));
            // Wrap into [-0.5, 0.5] cycles so theta sits in [-pi, pi] for max trig accuracy.
            var cyc = phase;
            if (cyc.x > 0.5) || (cyc.x == 0.5 && cyc.y > 0.0) {
                cyc = df_add_f32(cyc, -1.0);
            }
            let theta = df_mul(cyc, params.two_pi_df.xy);
            dst0_f32[g] = sin(theta.x) + theta.y * cos(theta.x);
        }
    }
}

fn upsample_chroma_at(k: u32, sub: u32, use_v: bool) -> f32 {
    var p0: f32;
    var p1: f32;
    var p2: f32;
    var p3: f32;
    if use_v {
        p1 = src2_f32[k];
        if sub == 0u {
            return p1;
        }
        p0 = src2_f32[k - 1u];
        p2 = src2_f32[k + 1u];
        p3 = src2_f32[k + 2u];
    } else {
        p1 = src1_f32[k];
        if sub == 0u {
            return p1;
        }
        p0 = src1_f32[k - 1u];
        p2 = src1_f32[k + 1u];
        p3 = src1_f32[k + 2u];
    }
    let frac = select(2.0 / 3.0, 1.0 / 3.0, sub == 1u);
    return eval_cubic(p0, p1, p2, p3, frac);
}

// Upsamples baseband chroma planes on the fly, modulates onto rotated carrier, and sums with FM.
@compute @workgroup_size(256, 1, 1)
fn build_i_rec(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let n = global_id.x;
    if n >= params.n_rf {
        return;
    }
    let fm_val = src0_f32[params.off_rf + n];
    let q = n / OS_FACTOR;
    let sub = n - q * OS_FACTOR;
    let k = params.pad_bb + q;
    let cu_val = upsample_chroma_at(k, sub, false);
    let cv_val = upsample_chroma_at(k, sub, true);

    let r_sum = params.rf_r0 + n;
    let line_off = r_sum / RF_PER_LINE;
    let r = r_sum - line_off * RF_PER_LINE;
    let tc_ts = carrier_table[r];
    let rot = params.line_rot[line_off & 7u];
    let cr = tc_ts.x * rot.x - tc_ts.y * rot.y;
    let ci = tc_ts.x * rot.y + tc_ts.y * rot.x;
    let u = params.chroma_amp * (cu_val * cr - cv_val * ci);
    dst0_f32[n] = fm_val + u + params.drive_offset;
}

// Encodes initial state at n == 0 from fm[off] > 0.0 and threshold crossings for n >= 1.
fn tagged_sample(idx: u32) -> u32 {
    if idx >= params.n_rf {
        return 0u;
    }
    if idx == 0u {
        return select(0u, 1u, src0_f32[params.off_rf] > 0.0);
    }
    let v = src1_f32[idx];
    if v > params.relay_threshold {
        return (idx << 1u) | 1u;
    }
    if v < -params.relay_threshold {
        return idx << 1u;
    }
    return 0u;
}

// Hysteresis FSM pass 1: block max-tag reduction over 1024 RF samples per workgroup.
@compute @workgroup_size(256, 1, 1)
fn fsm_reduce(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let base = wg_id.x * FSM_BLOCK + lid * FSM_ITEMS;
    var m = tagged_sample(base);
    m = max(m, tagged_sample(base + 1u));
    m = max(m, tagged_sample(base + 2u));
    m = max(m, tagged_sample(base + 3u));

    smem_u32[lid] = m;
    workgroupBarrier();

    var stride = WG_SIZE >> 1u;
    loop {
        if stride == 0u {
            break;
        }
        if lid < stride {
            smem_u32[lid] = max(smem_u32[lid], smem_u32[lid + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if lid == 0u {
        fsm_block_max[wg_id.x] = smem_u32[0u];
    }
}

// Hysteresis FSM pass 2: exclusive max scan over block tags in a single workgroup.
@compute @workgroup_size(256, 1, 1)
fn fsm_scan_blocks(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lid = local_id.x;
    let start = lid * params.fsm_spine_chunk;
    let end = min(start + params.fsm_spine_chunk, params.fsm_blocks);

    var acc = 0u;
    for (var b = start; b < end; b = b + 1u) {
        acc = max(acc, fsm_block_max[b]);
    }
    smem_u32[lid] = acc;
    workgroupBarrier();

    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let src_off = (s & 1u) * WG_SIZE;
        let dst_off = ((s + 1u) & 1u) * WG_SIZE;
        let d = 1u << s;
        var combined = smem_u32[src_off + lid];
        if lid >= d {
            combined = max(combined, smem_u32[src_off + lid - d]);
        }
        smem_u32[dst_off + lid] = combined;
        workgroupBarrier();
    }

    var running = 0u;
    if lid > 0u {
        running = smem_u32[lid - 1u];
    }
    for (var b = start; b < end; b = b + 1u) {
        let cur = fsm_block_max[b];
        fsm_block_max[b] = running;
        running = max(running, cur);
    }
}

// Hysteresis FSM pass 3: resolve transition flags + polarities and count transitions per block.
@compute @workgroup_size(256, 1, 1)
fn fsm_resolve_count(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let tid = wg_id.x * WG_SIZE + lid;
    let base = tid * FSM_ITEMS;

    let m0 = tagged_sample(base);
    let m1 = max(m0, tagged_sample(base + 1u));
    let m2 = max(m1, tagged_sample(base + 2u));
    let m3 = max(m2, tagged_sample(base + 3u));

    smem_u32[lid] = m3;
    workgroupBarrier();

    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let src_off = (s & 1u) * WG_SIZE;
        let dst_off = ((s + 1u) & 1u) * WG_SIZE;
        let d = 1u << s;
        var combined = smem_u32[src_off + lid];
        if lid >= d {
            combined = max(combined, smem_u32[src_off + lid - d]);
        }
        smem_u32[dst_off + lid] = combined;
        workgroupBarrier();
    }

    var local_prefix = 0u;
    if lid > 0u {
        local_prefix = smem_u32[lid - 1u];
    }
    let prefix = max(fsm_block_max[wg_id.x], local_prefix);

    let s_prev = prefix & 1u;
    let s0 = max(prefix, m0) & 1u;
    let s1 = max(prefix, m1) & 1u;
    let s2 = max(prefix, m2) & 1u;
    let s3 = max(prefix, m3) & 1u;

    let e0 = select(0u, 1u, (base > 0u) && (base < params.n_rf) && (s0 != s_prev));
    let e1 = select(0u, 1u, ((base + 1u) < params.n_rf) && (s1 != s0));
    let e2 = select(0u, 1u, ((base + 2u) < params.n_rf) && (s2 != s1));
    let e3 = select(0u, 1u, ((base + 3u) < params.n_rf) && (s3 != s2));

    let emit_mask = e0 | (e1 << 1u) | (e2 << 2u) | (e3 << 3u);
    let pol_mask = s0 | (s1 << 1u) | (s2 << 2u) | (s3 << 3u);
    packed_flags[tid] = emit_mask | (pol_mask << 4u);

    let count = e0 + e1 + e2 + e3;
    // Wait until all threads read `smem_u32[lid - 1u]` before overwriting bank 0.
    workgroupBarrier();

    smem_u32[lid] = count;
    workgroupBarrier();

    var stride = WG_SIZE >> 1u;
    loop {
        if stride == 0u {
            break;
        }
        if lid < stride {
            smem_u32[lid] = smem_u32[lid] + smem_u32[lid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if lid == 0u {
        wg_tr_counts[wg_id.x] = smem_u32[0u];
    }
}

// Stream compaction pass 1: exclusive prefix sum over block transition counts + emit total count.
@compute @workgroup_size(256, 1, 1)
fn tr_scan_blocks(@builtin(local_invocation_id) local_id: vec3<u32>) {
    let lid = local_id.x;
    let start = lid * params.fsm_spine_chunk;
    let end = min(start + params.fsm_spine_chunk, params.fsm_blocks);

    var acc = 0u;
    for (var b = start; b < end; b = b + 1u) {
        acc = acc + wg_tr_counts[b];
    }
    smem_u32[lid] = acc;
    workgroupBarrier();

    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let src_off = (s & 1u) * WG_SIZE;
        let dst_off = ((s + 1u) & 1u) * WG_SIZE;
        let d = 1u << s;
        var combined = smem_u32[src_off + lid];
        if lid >= d {
            combined = combined + smem_u32[src_off + lid - d];
        }
        smem_u32[dst_off + lid] = combined;
        workgroupBarrier();
    }

    let total = smem_u32[WG_SIZE - 1u];
    var running = 0u;
    if lid > 0u {
        running = smem_u32[lid - 1u];
    }
    for (var b = start; b < end; b = b + 1u) {
        let cur = wg_tr_counts[b];
        wg_tr_counts[b] = running;
        running = running + cur;
    }

    if lid == 0u {
        count_buf[0u] = min(total, params.max_transitions);
    }
}

// Newton steps refining a reversal on the record current's cubic, as record::NEWTON_STEPS.
const NEWTON_STEPS: u32 = 2u;

// Where the Catmull-Rom cubic through p0..p3 (i[n-2], i[n-1], i[n], i[n+1]) crosses `level`
// between p1 and p2, from the straight-line estimate, as record::cubic_crossing.
fn cubic_crossing(p0: f32, p1: f32, p2: f32, p3: f32, level: f32) -> f32 {
    let a3 = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
    let b3 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
    let c3 = -0.5 * p0 + 0.5 * p2;
    let denom = p2 - p1;
    var x = clamp(select(0.0, (level - p1) / denom, denom != 0.0), 0.0, 1.0);
    for (var k = 0u; k < NEWTON_STEPS; k = k + 1u) {
        let f = ((a3 * x + b3) * x + c3) * x + p1 - level;
        let d = (3.0 * a3 * x + 2.0 * b3) * x + c3;
        if abs(d) < 1e-12 {
            break;
        }
        let step = f / d;
        x = clamp(x - step, 0.0, 1.0);
        if abs(step) < 1e-9 {
            break;
        }
    }
    return x;
}

// Stream compaction pass 2: compute sub-sample crossing times and pack active GpuTransitions.
@compute @workgroup_size(256, 1, 1)
fn tr_emit(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let lid = local_id.x;
    let tid = wg_id.x * WG_SIZE + lid;
    let base = tid * FSM_ITEMS;

    let flags = packed_flags[tid];
    let emit_mask = flags & 0xFu;
    let pol_mask = (flags >> 4u) & 0xFu;
    let count = (emit_mask & 1u)
        + ((emit_mask >> 1u) & 1u)
        + ((emit_mask >> 2u) & 1u)
        + ((emit_mask >> 3u) & 1u);

    smem_u32[lid] = count;
    workgroupBarrier();

    for (var s = 0u; s < LOG2_WG; s = s + 1u) {
        let src_off = (s & 1u) * WG_SIZE;
        let dst_off = ((s + 1u) & 1u) * WG_SIZE;
        let d = 1u << s;
        var combined = smem_u32[src_off + lid];
        if lid >= d {
            combined = combined + smem_u32[src_off + lid - d];
        }
        smem_u32[dst_off + lid] = combined;
        workgroupBarrier();
    }

    var local_excl = 0u;
    if lid > 0u {
        local_excl = smem_u32[lid - 1u];
    }
    var out_pos = wg_tr_counts[wg_id.x] + local_excl;

    for (var j = 0u; j < FSM_ITEMS; j = j + 1u) {
        if ((emit_mask >> j) & 1u) != 0u {
            let n = base + j;
            if (n > 0u) && (n < params.n_rf) {
                let is_rising = ((pol_mask >> j) & 1u) != 0u;
                let level = select(-params.relay_threshold, params.relay_threshold, is_rising);
                // the host's relay starts with i[0] twice and ends with the last current twice
                let p0 = src1_f32[max(n, 2u) - 2u];
                let p3 = src1_f32[min(n + 1u, params.n_rf - 1u)];
                let frac_raw = cubic_crossing(p0, src1_f32[n - 1u], src1_f32[n], p3, level);
                let fl = floor(frac_raw);
                var t_int = i32(n - 1u) + i32(fl);
                var t_frac = frac_raw - fl;
                if t_frac >= 1.0 {
                    t_int = t_int + 1;
                    t_frac = 0.0;
                } else if t_frac < 0.0 {
                    t_frac = 0.0;
                }
                if out_pos < params.max_transitions {
                    out_transitions[out_pos] = GpuTransition(
                        t_int,
                        t_frac,
                        select(-1, 1, is_rising),
                        0,
                    );
                }
                out_pos = out_pos + 1u;
            }
        }
    }
}
