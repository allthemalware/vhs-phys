// Picture-tube CRT electron-beam deflection, brightness Jacobian modulation,
// phosphor aperture-grille purity mixing, and final RGB rasterization.

const WG_SIZE: u32 = 256u;
const GRID_W: u32 = 48u;
const GRID_H: u32 = 36u;
const GRID_NODES: u32 = 1728u;

const INVERSION_STEPS: u32 = 6u;
const INVERSION_TOLERANCE_PX: f32 = 1.0e-3;
const INVERSION_DAMPING: f32 = 0.65;

const GAIN_MIN: f32 = 0.25;
const GAIN_MAX: f32 = 4.0;
const PURITY_FLAT_STRIPES: f32 = 1.0e-3;

struct CrtUniforms {
    active_w: u32,
    active_h: u32,
    active_start: u32,
    bb_per_line: u32,

    frame_bb: u32,
    field0_first_line: u32,
    field1_first_line: u32,
    _pad0: u32,

    setup_ire: f32,
    video_span_ire: f32,
    cells_per_px_x: f32,
    cells_per_px_y: f32,

    stripes_per_px: f32,
    limit_px: f32,
    _pad1: f32,
    _pad2: f32,
}

struct LocalShift {
    d: vec2<f32>,
    jac_x: vec2<f32>,
    jac_y: vec2<f32>,
}

@group(0) @binding(0) var<uniform> params: CrtUniforms;
@group(0) @binding(1) var<storage, read> bb_y: array<f32>;
@group(0) @binding(2) var<storage, read> bb_cu: array<f32>;
@group(0) @binding(3) var<storage, read> bb_cv: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_rgb_u32: array<u32>;
@group(0) @binding(5) var<storage, read> magnet_grid: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read> unit_xy_grid: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> row_stray: array<vec2<f32>>;

// Per-row combined 48 x 36 displacement field staged in LDS (13,824 B <= 16,384 B).
var<workgroup> grid: array<vec2<f32>, GRID_NODES>;

fn ycc_to_rgb(y_ire: f32, cu: f32, cv: f32) -> vec3<f32> {
    let y = (y_ire - params.setup_ire) / params.video_span_ire;
    let u = cu / params.video_span_ire;
    let v = cv / params.video_span_ire;
    let r = y + v / 0.877;
    let b = y + u / 0.492;
    let g = (y - 0.299 * r - 0.114 * b) / 0.587;
    return clamp(vec3<f32>(r, g, b), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn cubic_sample(p0: f32, p1: f32, p2: f32, p3: f32, t: f32) -> f32 {
    let a = -0.5 * p0 + 1.5 * p1 - 1.5 * p2 + 0.5 * p3;
    let b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
    let c = -0.5 * p0 + 0.5 * p2;
    return ((a * t + b) * t + c) * t + p1;
}

fn cr_weights(t: f32) -> vec4<f32> {
    return vec4<f32>(
        t * (t * (-0.5 * t + 1.0) - 0.5),
        t * t * (1.5 * t - 2.5) + 1.0,
        t * (t * (-1.5 * t + 2.0) + 0.5),
        t * t * (0.5 * t - 0.5)
    );
}

fn cr_weight_slopes(t: f32) -> vec4<f32> {
    return vec4<f32>(
        -1.5 * t * t + 2.0 * t - 0.5,
        4.5 * t * t - 5.0 * t,
        -4.5 * t * t + 4.0 * t + 0.5,
        1.5 * t * t - t
    );
}

fn grid_node(i: i32, j: i32) -> vec2<f32> {
    let ic = u32(clamp(i, 0, i32(GRID_W) - 1));
    let jc = u32(clamp(j, 0, i32(GRID_H) - 1));
    return grid[jc * GRID_W + ic];
}

fn sample_grid_displacement(col: f32, row: f32) -> vec2<f32> {
    let gx = clamp(col * params.cells_per_px_x, 0.0, f32(GRID_W - 1u));
    let gy = clamp(row * params.cells_per_px_y, 0.0, f32(GRID_H - 1u));
    let i = min(i32(floor(gx)), i32(GRID_W) - 2);
    let j = min(i32(floor(gy)), i32(GRID_H) - 2);
    let tx = gx - f32(i);
    let ty = gy - f32(j);
    let wx = cr_weights(tx);
    let wy = cr_weights(ty);
    var wx_arr = array<f32, 4>(wx.x, wx.y, wx.z, wx.w);
    var wy_arr = array<f32, 4>(wy.x, wy.y, wy.z, wy.w);

    var d = vec2<f32>(0.0);
    for (var m: i32 = 0; m < 4; m++) {
        var row_val = vec2<f32>(0.0);
        for (var n: i32 = 0; n < 4; n++) {
            let p = grid_node(i + n - 1, j + m - 1);
            row_val += wx_arr[n] * p;
        }
        d += wy_arr[m] * row_val;
    }
    return d;
}

fn sample_grid_full(col: f32, row: f32) -> LocalShift {
    let gx = clamp(col * params.cells_per_px_x, 0.0, f32(GRID_W - 1u));
    let gy = clamp(row * params.cells_per_px_y, 0.0, f32(GRID_H - 1u));
    let i = min(i32(floor(gx)), i32(GRID_W) - 2);
    let j = min(i32(floor(gy)), i32(GRID_H) - 2);
    let tx = gx - f32(i);
    let ty = gy - f32(j);
    let wx = cr_weights(tx);
    let dwx = cr_weight_slopes(tx);
    let wy = cr_weights(ty);
    let dwy = cr_weight_slopes(ty);
    var wx_arr = array<f32, 4>(wx.x, wx.y, wx.z, wx.w);
    var dwx_arr = array<f32, 4>(dwx.x, dwx.y, dwx.z, dwx.w);
    var wy_arr = array<f32, 4>(wy.x, wy.y, wy.z, wy.w);
    var dwy_arr = array<f32, 4>(dwy.x, dwy.y, dwy.z, dwy.w);

    var d = vec2<f32>(0.0);
    var jac_x = vec2<f32>(0.0);
    var jac_y = vec2<f32>(0.0);
    for (var m: i32 = 0; m < 4; m++) {
        var row_val = vec2<f32>(0.0);
        var row_dx = vec2<f32>(0.0);
        for (var n: i32 = 0; n < 4; n++) {
            let p = grid_node(i + n - 1, j + m - 1);
            row_val += wx_arr[n] * p;
            row_dx += dwx_arr[n] * p;
        }
        d += wy_arr[m] * row_val;
        jac_x.x += wy_arr[m] * row_dx.x * params.cells_per_px_x;
        jac_x.y += dwy_arr[m] * row_val.x * params.cells_per_px_y;
        jac_y.x += wy_arr[m] * row_dx.y * params.cells_per_px_x;
        jac_y.y += dwy_arr[m] * row_val.y * params.cells_per_px_y;
    }
    return LocalShift(d, jac_x, jac_y);
}

fn shift_gain(local: LocalShift) -> f32 {
    let det = (1.0 + local.jac_x.x) * (1.0 + local.jac_y.y) - local.jac_x.y * local.jac_y.x;
    let abs_det = abs(det);
    if (abs_det < (1.0 / GAIN_MAX)) {
        return GAIN_MAX;
    }
    return clamp(1.0 / abs_det, GAIN_MIN, GAIN_MAX);
}

fn sample_line_gun(r: i32, x_clamped: f32) -> vec3<f32> {
    if (r < 0 || r >= i32(params.active_h)) {
        return vec3<f32>(0.0);
    }
    let ru = u32(r);
    let field = ru & 1u;
    let first_line = select(params.field0_first_line, params.field1_first_line, field == 1u);
    let line_idx = first_line + (ru >> 1u);
    // Keep base index in integer arithmetic so fractional position tx retains full f32 precision.
    let line_base = i32(line_idx * params.bb_per_line + params.active_start);
    let max_bb = i32(params.frame_bb) - 1;

    let xf = floor(x_clamped);
    let ix = i32(xf);
    let tx = x_clamped - xf;

    let i0 = clamp(line_base + ix - 1, 0, max_bb);
    let i1 = clamp(line_base + ix, 0, max_bb);
    let i2 = clamp(line_base + ix + 1, 0, max_bb);
    let i3 = clamp(line_base + ix + 2, 0, max_bb);

    let y_ire = cubic_sample(bb_y[i0], bb_y[i1], bb_y[i2], bb_y[i3], tx);
    let cu_ire = cubic_sample(bb_cu[i0], bb_cu[i1], bb_cu[i2], bb_cu[i3], tx);
    let cv_ire = cubic_sample(bb_cv[i0], bb_cv[i1], bb_cv[i2], bb_cv[i3], tx);
    return ycc_to_rgb(y_ire, cu_ire, cv_ire) * 255.0;
}

fn sample_baseband_gun(s: vec2<f32>) -> vec3<f32> {
    let w = f32(params.active_w);
    let h = f32(params.active_h);
    if (s.x <= -1.0 || s.y <= -1.0 || s.x >= w || s.y >= h) {
        return vec3<f32>(0.0);
    }
    let y0f = floor(s.y);
    let fy = s.y - y0f;
    let y0 = i32(y0f);

    let x_clamped = clamp(s.x, 0.0, w - 1.0);
    var x_weight = 1.0;
    if (s.x < 0.0) {
        x_weight = 1.0 + s.x;
    } else if (s.x > w - 1.0) {
        x_weight = w - s.x;
    }

    let top = sample_line_gun(y0, x_clamped);
    let bottom = sample_line_gun(y0 + 1, x_clamped);
    return (top + fy * (bottom - top)) * x_weight;
}

fn permutation_weights(shift_in_stripes: f32) -> vec3<f32> {
    let whole = floor(shift_in_stripes);
    let f = shift_in_stripes - whole;
    let n = ((i32(whole) % 3) + 3) % 3;
    var w = vec3<f32>(0.0);
    if (n == 0) {
        w.x += 1.0 - f;
        w.y += f;
    } else if (n == 1) {
        w.y += 1.0 - f;
        w.z += f;
    } else {
        w.z += 1.0 - f;
        w.x += f;
    }
    return w;
}

fn mean_permutation_weights(shift: f32, slope: f32) -> vec3<f32> {
    if (abs(slope) < PURITY_FLAT_STRIPES) {
        return permutation_weights(shift);
    }
    var mean = vec3<f32>(0.0);
    var offsets = array<f32, 4>(-0.375, -0.125, 0.125, 0.375);
    for (var k: u32 = 0u; k < 4u; k++) {
        mean += permutation_weights(shift + slope * offsets[k]) * 0.25;
    }
    return mean;
}

fn mix_colours(w: vec3<f32>, rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        w.x * rgb.x + w.y * rgb.z + w.z * rgb.y,
        w.x * rgb.y + w.y * rgb.x + w.z * rgb.z,
        w.x * rgb.z + w.y * rgb.y + w.z * rgb.x
    );
}

@compute @workgroup_size(256, 1, 1)
fn crt_ideal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let row = gid.y;
    if (col >= params.active_w || row >= params.active_h) {
        return;
    }
    let field = row & 1u;
    let first_line = select(params.field0_first_line, params.field1_first_line, field == 1u);
    let line_idx = first_line + (row >> 1u);
    let s = line_idx * params.bb_per_line + params.active_start + col;
    let rgb = ycc_to_rgb(bb_y[s], bb_cu[s], bb_cv[s]);
    let q = vec3<u32>(clamp(rgb * 255.0 + 0.5, vec3<f32>(0.0), vec3<f32>(255.0)));
    out_rgb_u32[row * params.active_w + col] = q.x | (q.y << 8u) | (q.z << 16u);
}

@compute @workgroup_size(256, 1, 1)
fn crt_scan(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = gid.y;
    let col = gid.x;
    if (row >= params.active_h) {
        return;
    }

    // All threads in the workgroup share row = gid.y, so this barrier path is uniform.
    let stray = row_stray[row];
    let limit = vec2<f32>(params.limit_px);
    for (var idx = lid.x; idx < GRID_NODES; idx += WG_SIZE) {
        let m = magnet_grid[idx];
        let u = unit_xy_grid[idx];
        let d = m + stray.x * u.xy + stray.y * u.zw;
        grid[idx] = clamp(d, -limit, limit);
    }
    workgroupBarrier();

    if (col >= params.active_w) {
        return;
    }

    let q = vec2<f32>(f32(col), f32(row));
    let d0 = sample_grid_displacement(q.x, q.y);
    var s = q - d0;
    for (var step: u32 = 1u; step < INVERSION_STEPS; step++) {
        let d = sample_grid_displacement(s.x, s.y);
        let target_aim = q - d;
        let alpha = select(INVERSION_DAMPING, 1.0, step == 1u);
        let moved = alpha * (target_aim - s);
        s += moved;
        if (abs(moved.x) < INVERSION_TOLERANCE_PX && abs(moved.y) < INVERSION_TOLERANCE_PX) {
            break;
        }
    }
    let local = sample_grid_full(s.x, s.y);

    let rgb = sample_baseband_gun(s);
    let weights = mean_permutation_weights(
        local.d.x * params.stripes_per_px,
        local.jac_x.x * params.stripes_per_px
    );
    let mixed = mix_colours(weights, rgb);
    let gain = shift_gain(local);
    // Floor(x + 0.5) matches Rust f32::round() halfway-away-from-zero for non-negative values.
    let out_f = clamp(floor(max(mixed * gain, vec3<f32>(0.0)) + 0.5), vec3<f32>(0.0), vec3<f32>(255.0));
    let px = vec3<u32>(out_f);
    out_rgb_u32[row * params.active_w + col] = px.x | (px.y << 8u) | (px.z << 16u);
}
