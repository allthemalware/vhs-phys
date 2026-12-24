// Tiled 1D symmetric FIR convolution matching vhsphys_core::dsp::fir_centred.

const WG_SIZE: u32 = 256u;
// Maximum odd tap count is 511, so the tile plus halo is at most 256 + 511 - 1 = 766.
const MAX_TILE_LEN: u32 = 766u;

struct Params {
    n: u32,
    taps_len: u32,
    half: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> taps: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

var<workgroup> tile: array<f32, MAX_TILE_LEN>;

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
) {
    let tile_len = WG_SIZE + params.taps_len - 1u;
    let tile_start = i32(wg_id.x * WG_SIZE) - i32(params.half);
    let max_idx = i32(params.n) - 1;

    // Every invocation helps fill the workgroup tile before the barrier.
    var t = local_id.x;
    loop {
        if t >= tile_len {
            break;
        }
        // Clamp out-of-range indices to edge samples to match CPU boundary handling.
        let src_idx = clamp(tile_start + i32(t), 0, max_idx);
        tile[t] = input[u32(src_idx)];
        t += WG_SIZE;
    }

    workgroupBarrier();

    let gid = wg_id.x * WG_SIZE + local_id.x;
    if gid >= params.n {
        return;
    }

    var acc = 0.0;
    let base = local_id.x;
    for (var k = 0u; k < params.taps_len; k = k + 1u) {
        acc += taps[k] * tile[base + k];
    }
    output[gid] = acc;
}
