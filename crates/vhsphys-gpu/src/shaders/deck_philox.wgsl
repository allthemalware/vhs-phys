// Counter-based Philox-4x32-10 PRNG, Box-Muller transform, and head front-end noise kernels.

// Workgroup size kept at 256 so dispatches up to MAX_LEN (1 << 22) fit inside 65,535 workgroups.
const WG_SIZE: u32 = 256u;

// Standard Random123 Philox-4x32-10 multipliers and Weyl key sequence constants.
const PHILOX_MUL0: u32 = 0xD2511F53u;
const PHILOX_MUL1: u32 = 0xCD9E8D57u;
const PHILOX_WEYL0: u32 = 0x9E3779B9u;
const PHILOX_WEYL1: u32 = 0xBB67AE85u;
const PHILOX_ROUNDS: u32 = 10u;

// Dyadic reciprocals for exact 32-bit uniform mapping into (0, 1] without zero underflow.
const INV_2_32: f32 = 2.3283064e-10;
const INV_2_24: f32 = 5.9604645e-8;
// Closest IEEE-754 binary32 approximation of 2 * pi.
const TAU: f32 = 6.2831855;

struct PhiloxParams {
    len: u32,
    key_x: u32,
    key_y: u32,
    ctr_y: u32,
    ctr_z: u32,
    ctr_w: u32,
    offset: u32,
    scale_a: f32,
    scale_b: f32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<uniform> params: PhiloxParams;
@group(0) @binding(1) var<storage, read_write> raw_out: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> rf_buf: array<f32>;
@group(0) @binding(3) var<storage, read> am_env: array<f32>;

// Exact 32x32 -> 64-bit unsigned product returned as (hi, lo) using pure u32 16-bit halves.
fn mul_hi_lo(a: u32, b: u32) -> vec2<u32> {
    let a_lo = a & 0xFFFFu;
    let a_hi = a >> 16u;
    let b_lo = b & 0xFFFFu;
    let b_hi = b >> 16u;

    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;

    let cy = (p0 >> 16u) + (p1 & 0xFFFFu) + (p2 & 0xFFFFu);
    let lo = (p0 & 0xFFFFu) | (cy << 16u);
    let hi = p3 + (p1 >> 16u) + (p2 >> 16u) + (cy >> 16u);
    return vec2<u32>(hi, lo);
}

fn philox4x32_10(ctr_in: vec4<u32>, key_in: vec2<u32>) -> vec4<u32> {
    var ctr = ctr_in;
    var key = key_in;
    for (var r: u32 = 0u; r < PHILOX_ROUNDS; r = r + 1u) {
        let m0 = mul_hi_lo(PHILOX_MUL0, ctr.x);
        let m1 = mul_hi_lo(PHILOX_MUL1, ctr.z);
        ctr = vec4<u32>(
            m1.x ^ ctr.y ^ key.x,
            m1.y,
            m0.x ^ ctr.w ^ key.y,
            m0.y,
        );
        key = vec2<u32>(key.x + PHILOX_WEYL0, key.y + PHILOX_WEYL1);
    }
    return ctr;
}

// Converts two 32-bit Philox words into orthogonal standard normal variates (z0, z1).
fn box_muller(w0: u32, w1: u32) -> vec2<f32> {
    // Midpoint-offset lower byte keeps u1 >= 2^-33 so log(u1) is finite up to ~6.76 sigma.
    let lo = (f32(w0 & 255u) + 0.5) * INV_2_32;
    let hi = f32(w0 >> 8u) * INV_2_24;
    let u1 = lo + hi;
    let u2 = f32(w1 >> 8u) * INV_2_24;

    let radius = sqrt(max(-2.0 * log(u1), 0.0));
    let angle = TAU * u2;
    return vec2<f32>(radius * cos(angle), radius * sin(angle));
}

fn sample_normals(idx: u32) -> vec2<f32> {
    let ctr = vec4<u32>(params.offset + idx, params.ctr_y, params.ctr_z, params.ctr_w);
    let key = vec2<u32>(params.key_x, params.key_y);
    let w = philox4x32_10(ctr, key);
    return box_muller(w.x, w.y);
}

@compute @workgroup_size(WG_SIZE)
fn philox_raw(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= params.len {
        return;
    }
    let ctr = vec4<u32>(params.offset + idx, params.ctr_y, params.ctr_z, params.ctr_w);
    let key = vec2<u32>(params.key_x, params.key_y);
    raw_out[idx] = philox4x32_10(ctr, key);
}

@compute @workgroup_size(WG_SIZE)
fn am_noise(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= params.len {
        return;
    }
    let z = sample_normals(idx);
    rf_buf[idx] = z.x * params.scale_a;
}

@compute @workgroup_size(WG_SIZE)
fn head_mix(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= params.len {
        return;
    }
    // Recompute the identical counter in registers so z1 is orthogonal to z0 with zero noise buffer.
    let z = sample_normals(idx);
    let env = am_env[idx];
    rf_buf[idx] = rf_buf[idx] * (1.0 + env) * params.scale_a + z.y * params.scale_b;
}

// Noise the host drew with its own generator, in the order its head front end takes it: for each
// sample the media AM draw, then the amplifier's white draw.
@group(0) @binding(4) var<storage, read> host_noise: array<f32>;

@compute @workgroup_size(WG_SIZE)
fn am_noise_host(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= params.len {
        return;
    }
    rf_buf[idx] = host_noise[2u * idx] * params.scale_a;
}

@compute @workgroup_size(WG_SIZE)
fn head_mix_host(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= params.len {
        return;
    }
    let env = am_env[idx];
    rf_buf[idx] = rf_buf[idx] * (1.0 + env) * params.scale_a + host_noise[2u * idx + 1u] * params.scale_b;
}
