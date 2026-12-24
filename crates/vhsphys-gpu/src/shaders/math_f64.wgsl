// Shared IEEE-754 binary64 math helpers for shaders enabled with SHADER_F64.
// Uses explicit range reduction and Horner polynomials built from + - * / fma
// so results keep full f64 precision on backends whose SPIR-V GLSL.std.450
// exp/log builtins drop below 53-bit accuracy.

const LN2_0_F64: f64 = 0.6931471675634384lf;
const LN2_1_F64: f64 = 1.2996506759677118e-08lf;
const LN2_2_F64: f64 = 1.3421277060097865e-16lf;
const INV_LN2_F64: f64 = 1.4426950408889634lf;

const PIO2_0_F64: f64 = 1.5707963109016418lf;
const PIO2_1_F64: f64 = 1.5893254712295857e-08lf;
const PIO2_2_F64: f64 = 6.123233995736766e-17lf;
const INV_PIO2_F64: f64 = 0.6366197723675814lf;

const TAU_0_F64: f64 = 6.283185243606567lf;
const TAU_1_F64: f64 = 6.357301884918343e-08lf;
const TAU_2_F64: f64 = 2.4492935982947064e-16lf;
const INV_TAU_F64: f64 = 0.15915494309189535lf;

const SQRT2_F64: f64 = 1.4142135623730951lf;
const SUBNORM_MIN_F64: f64 = 2.2250738585072014e-308lf;
const POW2_54_F64: f64 = 1.8014398509481984e+16lf;
const POW2_M54_F64: f64 = 5.551115123125783e-17lf;

// Exponential underflow/overflow bounds for IEEE-754 binary64.
const EXP_MIN_F64: f64 = -745.1332191019412lf;
const EXP_MAX_F64: f64 = 709.782712893384lf;
const EXP2_MIN_F64: f64 = -1074.0lf;
const EXP2_MAX_F64: f64 = 1023.9999999999999lf;

const EXP_C2: f64 = 0.5lf;
const EXP_C3: f64 = 0.16666666666666666lf;
const EXP_C4: f64 = 0.041666666666666664lf;
const EXP_C5: f64 = 0.008333333333333333lf;
const EXP_C6: f64 = 0.001388888888888889lf;
const EXP_C7: f64 = 0.0001984126984126984lf;
const EXP_C8: f64 = 2.48015873015873e-05lf;
const EXP_C9: f64 = 2.7557319223985893e-06lf;
const EXP_C10: f64 = 2.755731922398589e-07lf;
const EXP_C11: f64 = 2.505210838544172e-08lf;
const EXP_C12: f64 = 2.08767569878681e-09lf;
const EXP_C13: f64 = 1.6059043836821613e-10lf;

const LOG_C1: f64 = 0.3333333333333333lf;
const LOG_C2: f64 = 0.2lf;
const LOG_C3: f64 = 0.14285714285714285lf;
const LOG_C4: f64 = 0.1111111111111111lf;
const LOG_C5: f64 = 0.09090909090909091lf;
const LOG_C6: f64 = 0.07692307692307693lf;
const LOG_C7: f64 = 0.06666666666666667lf;
const LOG_C8: f64 = 0.058823529411764705lf;
const LOG_C9: f64 = 0.05263157894736842lf;
const LOG_C10: f64 = 0.047619047619047616lf;

const SIN_C1: f64 = -0.16666666666666666lf;
const SIN_C2: f64 = 0.008333333333333333lf;
const SIN_C3: f64 = -0.0001984126984126984lf;
const SIN_C4: f64 = 2.7557319223985893e-06lf;
const SIN_C5: f64 = -2.505210838544172e-08lf;
const SIN_C6: f64 = 1.6059043836821613e-10lf;
const SIN_C7: f64 = -7.647163731819816e-13lf;
const SIN_C8: f64 = 2.8114572543455206e-15lf;

const COS_C1: f64 = -0.5lf;
const COS_C2: f64 = 0.041666666666666664lf;
const COS_C3: f64 = -0.001388888888888889lf;
const COS_C4: f64 = 2.48015873015873e-05lf;
const COS_C5: f64 = -2.755731922398589e-07lf;
const COS_C6: f64 = 2.08767569878681e-09lf;
const COS_C7: f64 = -1.1470745597729725e-11lf;
const COS_C8: f64 = 4.779477332387385e-14lf;
const COS_C9: f64 = -1.5619206968586225e-16lf;

const SQRT3_HI_F64: f64 = 1.7320508075688772lf;
const SQRT3_LO_F64: f64 = 1.0035084221806903e-16lf;
const TAN_PI12_F64: f64 = 0.2679491924311227lf;
const PI_HI_F64: f64 = 3.141592653589793lf;
const PI_LO_F64: f64 = 1.2246467991473532e-16lf;
const PIO2_HI_F64: f64 = 1.5707963267948966lf;
const PIO2_LO_F64: f64 = 6.123233995736766e-17lf;
const PIO6_HI_F64: f64 = 0.5235987755982989lf;
const PIO6_LO_F64: f64 = -5.360408832255455e-17lf;

const ATAN_C1: f64 = -0.3333333333333333lf;
const ATAN_C2: f64 = 0.2lf;
const ATAN_C3: f64 = -0.14285714285714285lf;
const ATAN_C4: f64 = 0.1111111111111111lf;
const ATAN_C5: f64 = -0.09090909090909091lf;
const ATAN_C6: f64 = 0.07692307692307693lf;
const ATAN_C7: f64 = -0.06666666666666667lf;
const ATAN_C8: f64 = 0.058823529411764705lf;
const ATAN_C9: f64 = -0.05263157894736842lf;
const ATAN_C10: f64 = 0.047619047619047616lf;
const ATAN_C11: f64 = -0.043478260869565216lf;
const ATAN_C12: f64 = 0.04lf;
const ATAN_C13: f64 = -0.037037037037037035lf;
const ATAN_C14: f64 = 0.034482758620689655lf;

// Exact IEEE-754 scaling by 2^k for k in [-1074, 1023] without bitcast.
fn scale_pow2_f64(val_in: f64, k: i32) -> f64 {
    var v = val_in;
    if k >= 0 {
        let ku = u32(k);
        if (ku & 1u) != 0u { v = v * 2.0lf; }
        if (ku & 2u) != 0u { v = v * 4.0lf; }
        if (ku & 4u) != 0u { v = v * 16.0lf; }
        if (ku & 8u) != 0u { v = v * 256.0lf; }
        if (ku & 16u) != 0u { v = v * 65536.0lf; }
        if (ku & 32u) != 0u { v = v * 4294967296.0lf; }
        if (ku & 64u) != 0u { v = v * 1.8446744073709552e+19lf; }
        if (ku & 128u) != 0u { v = v * 3.402823669209385e+38lf; }
        if (ku & 256u) != 0u { v = v * 1.157920892373162e+77lf; }
        if (ku & 512u) != 0u { v = v * 1.3407807929942597e+154lf; }
        return v;
    }
    var neg_k = -k;
    let extra_sub = neg_k > 1022;
    if extra_sub {
        neg_k = neg_k - 54;
    }
    let nku = u32(neg_k);
    if (nku & 1u) != 0u { v = v * 0.5lf; }
    if (nku & 2u) != 0u { v = v * 0.25lf; }
    if (nku & 4u) != 0u { v = v * 0.0625lf; }
    if (nku & 8u) != 0u { v = v * 0.00390625lf; }
    if (nku & 16u) != 0u { v = v * 1.52587890625e-05lf; }
    if (nku & 32u) != 0u { v = v * 2.3283064365386963e-10lf; }
    if (nku & 64u) != 0u { v = v * 5.421010862427522e-20lf; }
    if (nku & 128u) != 0u { v = v * 2.938735877055719e-39lf; }
    if (nku & 256u) != 0u { v = v * 8.636168555094445e-78lf; }
    if (nku & 512u) != 0u { v = v * 7.458340731200207e-155lf; }
    if extra_sub {
        // Apply subnormal tail last so intermediate products stay in normal range.
        v = v * POW2_M54_F64;
    }
    return v;
}

fn exp_poly_f64(r: f64) -> f64 {
    var p = fma(r, EXP_C13, EXP_C12);
    p = fma(r, p, EXP_C11);
    p = fma(r, p, EXP_C10);
    p = fma(r, p, EXP_C9);
    p = fma(r, p, EXP_C8);
    p = fma(r, p, EXP_C7);
    p = fma(r, p, EXP_C6);
    p = fma(r, p, EXP_C5);
    p = fma(r, p, EXP_C4);
    p = fma(r, p, EXP_C3);
    p = fma(r, p, EXP_C2);
    p = fma(r * r, p, r);
    return 1.0lf + p;
}

fn exp_f64(x: f64) -> f64 {
    if x <= EXP_MIN_F64 {
        return 0.0lf;
    }
    if x >= EXP_MAX_F64 {
        return 1.7976931348623157e+308lf;
    }
    let kf = floor(fma(x, INV_LN2_F64, 0.5lf));
    let r = fma(-kf, LN2_2_F64, fma(-kf, LN2_1_F64, fma(-kf, LN2_0_F64, x)));
    return scale_pow2_f64(exp_poly_f64(r), i32(kf));
}

fn exp2_f64(x: f64) -> f64 {
    if x <= EXP2_MIN_F64 {
        return 0.0lf;
    }
    if x >= EXP2_MAX_F64 {
        return 1.7976931348623157e+308lf;
    }
    let kf = floor(x + 0.5lf);
    let d = x - kf;
    let r_hi = d * (LN2_0_F64 + LN2_1_F64);
    let r_lo = fma(d, LN2_2_F64, fma(d, LN2_1_F64, fma(d, LN2_0_F64, -r_hi)));
    let base = exp_poly_f64(r_hi);
    return scale_pow2_f64(fma(base, r_lo, base), i32(kf));
}

fn expm1_f64(x: f64) -> f64 {
    if abs(x) < 0.34lf {
        var p = fma(x, EXP_C13, EXP_C12);
        p = fma(x, p, EXP_C11);
        p = fma(x, p, EXP_C10);
        p = fma(x, p, EXP_C9);
        p = fma(x, p, EXP_C8);
        p = fma(x, p, EXP_C7);
        p = fma(x, p, EXP_C6);
        p = fma(x, p, EXP_C5);
        p = fma(x, p, EXP_C4);
        p = fma(x, p, EXP_C3);
        p = fma(x, p, EXP_C2);
        return fma(x * x, p, x);
    }
    return exp_f64(x) - 1.0lf;
}

fn log_series_u(u: f64) -> f64 {
    let u2 = u * u;
    var p = fma(u2, LOG_C10, LOG_C9);
    p = fma(u2, p, LOG_C8);
    p = fma(u2, p, LOG_C7);
    p = fma(u2, p, LOG_C6);
    p = fma(u2, p, LOG_C5);
    p = fma(u2, p, LOG_C4);
    p = fma(u2, p, LOG_C3);
    p = fma(u2, p, LOG_C2);
    p = fma(u2, p, LOG_C1);
    let two_u = 2.0lf * u;
    return fma(two_u, u2 * p, two_u);
}

// Normalizes x > 0 into vec2(m, f64(e)) with m in [sqrt(0.5), sqrt(2.0)] and x = m * 2^e.
fn norm_f64(x: f64) -> vec2<f64> {
    var m = x;
    var e: i32 = 0;
    if m < SUBNORM_MIN_F64 {
        m = m * POW2_54_F64;
        e = -54;
    }
    if m >= 2.0lf {
        if m >= 1.3407807929942597e+154lf { m = m * 7.458340731200207e-155lf; e = e + 512; }
        if m >= 1.157920892373162e+77lf   { m = m * 8.636168555094445e-78lf;  e = e + 256; }
        if m >= 3.402823669209385e+38lf   { m = m * 2.938735877055719e-39lf;  e = e + 128; }
        if m >= 1.8446744073709552e+19lf  { m = m * 5.421010862427522e-20lf;  e = e + 64; }
        if m >= 4294967296.0lf            { m = m * 2.3283064365386963e-10lf; e = e + 32; }
        if m >= 65536.0lf                 { m = m * 1.52587890625e-05lf;      e = e + 16; }
        if m >= 256.0lf                   { m = m * 0.00390625lf;             e = e + 8; }
        if m >= 16.0lf                    { m = m * 0.0625lf;                 e = e + 4; }
        if m >= 4.0lf                     { m = m * 0.25lf;                   e = e + 2; }
        if m >= 2.0lf                     { m = m * 0.5lf;                    e = e + 1; }
    } else if m < 1.0lf {
        if m < 1.4916681462400413e-154lf { m = m * 1.3407807929942597e+154lf; e = e - 512; }
        if m < 1.727233711018889e-77lf   { m = m * 1.157920892373162e+77lf;   e = e - 256; }
        if m < 5.877471754111438e-39lf   { m = m * 3.402823669209385e+38lf;   e = e - 128; }
        if m < 1.0842021724855044e-19lf  { m = m * 1.8446744073709552e+19lf;  e = e - 64; }
        if m < 4.656612873077393e-10lf   { m = m * 4294967296.0lf;            e = e - 32; }
        if m < 3.0517578125e-05lf        { m = m * 65536.0lf;                 e = e - 16; }
        if m < 0.0078125lf               { m = m * 256.0lf;                   e = e - 8; }
        if m < 0.125lf                   { m = m * 16.0lf;                    e = e - 4; }
        if m < 0.5lf                     { m = m * 4.0lf;                     e = e - 2; }
        if m < 1.0lf                     { m = m * 2.0lf;                     e = e - 1; }
    }
    if m > SQRT2_F64 {
        m = m * 0.5lf;
        e = e + 1;
    }
    return vec2<f64>(m, f64(e));
}

fn log_f64(x: f64) -> f64 {
    if x <= 0.0lf {
        return -1.7976931348623157e+308lf;
    }
    let me = norm_f64(x);
    let m = me.x;
    let ef = me.y;
    let u = (m - 1.0lf) / (m + 1.0lf);
    let ln_m = log_series_u(u);
    if ef == 0.0lf {
        return ln_m;
    }
    return fma(ef, LN2_0_F64, fma(ef, LN2_1_F64, fma(ef, LN2_2_F64, ln_m)));
}

fn log1p_f64(x: f64) -> f64 {
    if abs(x) <= 0.25lf {
        if x == 0.0lf {
            return 0.0lf;
        }
        return log_series_u(x / (2.0lf + x));
    }
    return log_f64(1.0lf + x);
}

fn pow_f64(base: f64, exponent: f64) -> f64 {
    if exponent == 0.0lf {
        return 1.0lf;
    }
    if base <= 0.0lf {
        return 0.0lf;
    }
    let me = norm_f64(base);
    let m = me.x;
    let ef = me.y;
    let ln_m = log_series_u((m - 1.0lf) / (m + 1.0lf));
    let log2_m = ln_m * INV_LN2_F64;
    let p0 = exponent * ef;
    let p0_lo = fma(exponent, ef, -p0);
    let est = p0 + fma(exponent, log2_m, p0_lo);
    if est <= EXP2_MIN_F64 {
        return 0.0lf;
    }
    if est >= EXP2_MAX_F64 {
        return 1.7976931348623157e+308lf;
    }
    let k0 = floor(p0 + 0.5lf);
    let f0 = p0 - k0;
    let total = f0 + fma(exponent, log2_m, p0_lo);
    let k1 = floor(total + 0.5lf);
    let d = total - k1;
    let r_hi = d * (LN2_0_F64 + LN2_1_F64);
    let r_lo = fma(d, LN2_2_F64, fma(d, LN2_1_F64, fma(d, LN2_0_F64, -r_hi)));
    let p = exp_poly_f64(r_hi);
    return scale_pow2_f64(fma(p, r_lo, p), i32(k0) + i32(k1));
}

fn sincos_core_f64(r: f64) -> vec2<f64> {
    let r2 = r * r;
    var sp = fma(r2, SIN_C8, SIN_C7);
    sp = fma(r2, sp, SIN_C6);
    sp = fma(r2, sp, SIN_C5);
    sp = fma(r2, sp, SIN_C4);
    sp = fma(r2, sp, SIN_C3);
    sp = fma(r2, sp, SIN_C2);
    sp = fma(r2, sp, SIN_C1);
    let s = fma(r * r2, sp, r);

    var cp = fma(r2, COS_C9, COS_C8);
    cp = fma(r2, cp, COS_C7);
    cp = fma(r2, cp, COS_C6);
    cp = fma(r2, cp, COS_C5);
    cp = fma(r2, cp, COS_C4);
    cp = fma(r2, cp, COS_C3);
    cp = fma(r2, cp, COS_C2);
    cp = fma(r2, cp, COS_C1);
    let c = fma(r2, cp, 1.0lf);
    return vec2<f64>(s, c);
}

fn quadrant_rotate_f64(sc: vec2<f64>, q: u32) -> vec2<f64> {
    let swap = (q & 1u) != 0u;
    var ts = select(sc.x, sc.y, swap);
    var tc = select(sc.y, sc.x, swap);
    if (q & 2u) != 0u {
        ts = -ts;
    }
    if ((q + 1u) & 2u) != 0u {
        tc = -tc;
    }
    return vec2<f64>(ts, tc);
}

// Returns vec2(sin(x), cos(x)) for |x| <= 6.7e7 radians at full f64 accuracy without NaN on larger inputs.
fn sincos_f64(x: f64) -> vec2<f64> {
    if abs(x) > 6.7e7lf {
        return sincos_2pi_f64(x * INV_TAU_F64);
    }
    let qf = floor(fma(x, INV_PIO2_F64, 0.5lf));
    let r0 = fma(-qf, PIO2_0_F64, x);
    let r1 = fma(-qf, PIO2_1_F64, r0);
    let r = fma(-qf, PIO2_2_F64, r1);
    let r_lo = fma(-qf, PIO2_2_F64, r1 - r);
    let sc = sincos_core_f64(r);
    let adj = vec2<f64>(fma(sc.y, r_lo, sc.x), fma(-sc.x, r_lo, sc.y));
    return quadrant_rotate_f64(adj, u32(i32(qf) & 3));
}

fn sin_f64(x: f64) -> f64 {
    return sincos_f64(x).x;
}

fn cos_f64(x: f64) -> f64 {
    return sincos_f64(x).y;
}

// Returns vec2(sin(2*pi*cycles), cos(2*pi*cycles)).
fn sincos_2pi_f64(cycles: f64) -> vec2<f64> {
    let f = cycles - floor(cycles);
    let qf = floor(fma(f, 4.0lf, 0.5lf));
    let rc = fma(qf, -0.25lf, f);
    let r_hi = rc * TAU_0_F64;
    let r_e = fma(rc, TAU_0_F64, -r_hi);
    let r = r_hi + fma(rc, TAU_1_F64 + TAU_2_F64, r_e);
    let r_lo = fma(rc, TAU_2_F64, fma(rc, TAU_1_F64, (r_hi - r) + r_e));
    let sc = sincos_core_f64(r);
    let adj = vec2<f64>(fma(sc.y, r_lo, sc.x), fma(-sc.x, r_lo, sc.y));
    return quadrant_rotate_f64(adj, u32(i32(qf) & 3));
}

fn sin_2pi_f64(cycles: f64) -> f64 {
    return sincos_2pi_f64(cycles).x;
}

fn cos_2pi_f64(cycles: f64) -> f64 {
    return sincos_2pi_f64(cycles).y;
}

// Evaluates atan(r) for r in [0.0, 1.0].
fn atan_unit_f64(r: f64) -> f64 {
    var u = r;
    var offset_hi = 0.0lf;
    var offset_lo = 0.0lf;
    if r > TAN_PI12_F64 {
        let num = fma(r, SQRT3_HI_F64, fma(r, SQRT3_LO_F64, -1.0lf));
        let den = SQRT3_HI_F64 + r;
        u = num / den;
        offset_hi = PIO6_HI_F64;
        offset_lo = PIO6_LO_F64;
    }
    let u2 = u * u;
    var p = fma(u2, ATAN_C14, ATAN_C13);
    p = fma(u2, p, ATAN_C12);
    p = fma(u2, p, ATAN_C11);
    p = fma(u2, p, ATAN_C10);
    p = fma(u2, p, ATAN_C9);
    p = fma(u2, p, ATAN_C8);
    p = fma(u2, p, ATAN_C7);
    p = fma(u2, p, ATAN_C6);
    p = fma(u2, p, ATAN_C5);
    p = fma(u2, p, ATAN_C4);
    p = fma(u2, p, ATAN_C3);
    p = fma(u2, p, ATAN_C2);
    p = fma(u2, p, ATAN_C1);
    let atan_u = fma(u * u2, p, u);
    return offset_hi + (atan_u + offset_lo);
}

fn atan_f64(x: f64) -> f64 {
    let ax = abs(x);
    var res = 0.0lf;
    if ax <= 1.0lf {
        res = atan_unit_f64(ax);
    } else {
        res = PIO2_HI_F64 - (atan_unit_f64(1.0lf / ax) - PIO2_LO_F64);
    }
    return select(res, -res, x < 0.0lf);
}

fn is_neg_f64(v: f64) -> bool {
    return v < 0.0lf || (v == 0.0lf && (1.0lf / v) < 0.0lf);
}

fn atan2_f64(y: f64, x: f64) -> f64 {
    let y_neg = is_neg_f64(y);
    if x == 0.0lf && y == 0.0lf {
        if is_neg_f64(x) {
            return select(PI_HI_F64 + PI_LO_F64, -PI_HI_F64 - PI_LO_F64, y_neg);
        }
        return select(0.0lf, -0.0lf, y_neg);
    }
    let ax = abs(x);
    let ay = abs(y);
    let x_dom = ax >= ay;
    let r = select(ax / ay, ay / ax, x_dom);
    var a = atan_unit_f64(r);
    if !x_dom {
        a = PIO2_HI_F64 - (a - PIO2_LO_F64);
    }
    if x < 0.0lf {
        return select(PI_HI_F64 - (a - PI_LO_F64), (a - PI_HI_F64) - PI_LO_F64, y_neg);
    }
    return select(a, -a, y_neg);
}
