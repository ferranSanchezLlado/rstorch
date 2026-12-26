// Scalar F32 arithmetic and window arithmetic shared by the F32 and F16 kernels:
// appended to both modules, which differ only in how they load and store an
// element.

const INFINITY_BITS: u32 = 0x7f800000u;
const NAN_BITS: u32 = 0x7fc00000u;

fn is_nan(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) > INFINITY_BITS; }
fn is_inf(x: f32) -> bool { return (bitcast<u32>(x) & 0x7fffffffu) == INFINITY_BITS; }
fn nan_max(x: f32, y: f32) -> f32 { return select(max(x, y), bitcast<f32>(NAN_BITS), is_nan(x) || is_nan(y)); }
fn nan_min(x: f32, y: f32) -> f32 { return select(min(x, y), bitcast<f32>(NAN_BITS), is_nan(x) || is_nan(y)); }
fn pool_better(candidate: f32, current: f32) -> bool {
    if (is_nan(candidate)) { return !is_nan(current); }
    return !is_nan(current) && candidate > current;
}
fn pool_equal(x: f32, y: f32) -> bool {
    return (is_nan(x) && is_nan(y)) || x == y;
}

fn erf(x: f32) -> f32 {
    let z = abs(x);
    if (z < 0.84375) {
        // The fit below is only absolutely accurate, which near zero leaves no
        // correct digits; this one (fdlibm's) is relatively accurate.
        let s = x * x;
        let r = 0.12837916613 + s * (-0.32504209876 + s * (-0.028481749818 + s * (-0.0057702702470 + s * -0.000023763017452)));
        let q = 1.0 + s * (0.39791721106 + s * (0.065022252500 + s * (0.0050813062117 + s * (0.00013249473704 + s * -0.0000039602282413))));
        return x + x * (r / q);
    }
    let t = 1.0 / (1.0 + 0.3275911 * z);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return select(-1.0, 1.0, x >= 0.0) * (1.0 - poly * exp(-(z * z)));
}

// `x^y` for positive, finite `x`. WGSL's `pow` goes through a logarithm and is
// inexact even where the answer is a small integer, so small whole exponents
// multiply instead, and one half is the square root it is everywhere else.
fn pow_positive(x: f32, y: f32) -> f32 {
    if (y == 0.5) { return sqrt(x); }
    let count = abs(y);
    if (count > 64.0 || floor(count) != count) { return pow(x, y); }
    var remaining = u32(count);
    var square = x;
    var product = 1.0;
    loop {
        if ((remaining & 1u) == 1u) { product *= square; }
        remaining >>= 1u;
        if (remaining == 0u) { break; }
        square *= square;
    }
    if (y > 0.0) { return product; }
    // The reciprocal of an overflowed or flushed product would be wrong where
    // the quotient itself is still in range.
    if (is_inf(product) || product < 1.17549435e-38) { return pow(x, y); }
    return 1.0 / product;
}

// IEEE `pow`. WGSL's own is undefined for a negative base and says nothing
// about zeros, infinities, or NaN.
fn pow_ieee(x: f32, y: f32) -> f32 {
    if (y == 0.0 || x == 1.0) { return 1.0; }
    if (is_nan(x) || is_nan(y)) { return bitcast<f32>(NAN_BITS); }
    let magnitude = abs(x);
    let infinity = bitcast<f32>(INFINITY_BITS);
    if (is_inf(y)) {
        if (magnitude == 1.0) { return 1.0; }
        return select(0.0, infinity, (magnitude > 1.0) == (y > 0.0));
    }
    // From 2^24 up every F32 is an even integer.
    let whole = abs(y) >= 16777216.0 || floor(y) == y;
    let odd = whole && abs(y) < 16777216.0 && (u32(abs(y)) & 1u) == 1u;
    var result = 0.0;
    if (magnitude == 0.0 || is_inf(x)) {
        result = select(0.0, infinity, (magnitude == 0.0) == (y < 0.0));
    } else if (x < 0.0 && !whole) {
        return bitcast<f32>(NAN_BITS);
    } else {
        result = pow_positive(magnitude, y);
    }
    let negative = odd && (bitcast<u32>(x) >> 31u) == 1u;
    return bitcast<f32>(bitcast<u32>(result) | select(0u, 0x80000000u, negative));
}

fn apply_binary(op: u32, x: f32, y: f32) -> f32 {
    switch op {
        case 0u: { return x + y; }
        case 1u: { return x - y; }
        case 2u: { return x * y; }
        case 3u: { return x / y; }
        case 4u: { return nan_max(x, y); }
        case 5u: { return nan_min(x, y); }
        default: { return pow_ieee(x, y); }
    }
}

// Some drivers divide two exponentials, which overflow long before infinity: on
// Metal `tanh` is 0 near 44 and NaN from 44.5. From 10 up it rounds to one.
fn tanh_saturating(x: f32) -> f32 {
    let magnitude = bitcast<u32>(x) & 0x7fffffffu;
    let saturated = magnitude >= bitcast<u32>(10.0) && magnitude <= INFINITY_BITS;
    return select(tanh(x), sign(x), saturated);
}

// `exp(x) - 1` and `ln(1 + x)`, by series where the plain forms cancel.
fn expm1(x: f32) -> f32 {
    if (!(abs(x) < 0.4)) { return exp(x) - 1.0; }
    let tail = 0.5 + x * (0.16666667 + x * (0.041666668 + x * (0.008333334 + x * (0.0013888889 + x * (0.0001984127 + x * 0.0000248015876)))));
    // The sum loses the sign of a negative zero.
    return select(x + x * x * tail, x, x == 0.0);
}
fn log1p(x: f32) -> f32 {
    if (!(abs(x) < 0.3)) { return log(1.0 + x); }
    // 2·atanh(s), with 2s = x - s·x.
    let s = x / (2.0 + x);
    let z = s * s;
    let tail = z * (0.6666667 + z * (0.4 + z * (0.2857143 + z * (0.22222222 + z * 0.18181819))));
    return x - s * (x - tail);
}

// The low and the high word of a product.
fn mul_wide(x: u32, y: u32) -> vec2<u32> {
    let low = (x & 0xffffu) * (y & 0xffffu);
    let left = (x >> 16u) * (y & 0xffffu) + (low >> 16u);
    let right = (x & 0xffffu) * (y >> 16u) + (left & 0xffffu);
    return vec2<u32>((right << 16u) | (low & 0xffffu), (x >> 16u) * (y >> 16u) + (left >> 16u) + (right >> 16u));
}

// The sine of `x`, or its cosine for a `turn` of 1, which is the sine a quarter
// turn later.
//
// WGSL's own are no use: they are specified to an absolute error of 2^-11
// between -pi and pi and not at all beyond, where drivers return 0 from some
// angle on, and for NaN. So the angle is reduced to at most pi/4 away from a
// quarter turn, and a polynomial gives the rest. The reduction is done in
// integers, which no compiler rounds: it multiplies the mantissa by those bits
// of 2/pi that matter at the exponent of `x` (Payne and Hanek's method).
fn circular(x: f32, turn: u32) -> f32 {
    let magnitude = bitcast<u32>(x) & 0x7fffffffu;
    if (magnitude >= INFINITY_BITS) { return bitcast<f32>(NAN_BITS); }
    var quarter = turn;
    var angle = abs(x);
    if (magnitude > bitcast<u32>(0.7853981)) {
        // A zero word, and the first bits of 2/pi after the point.
        var table = array<u32, 8>(0u, 0xa2f9836eu, 0x4e441529u, 0xfc2757d1u, 0xf534ddc0u, 0xdb629599u, 0x3c439041u, 0xfe5163abu);
        // |x| = mantissa * 2^(exponent - 150). The bits left out in front would
        // add whole turns.
        let mantissa = (magnitude & 0x7fffffu) | 0x800000u;
        let first = (magnitude >> 23u) - 120u;
        let word = first / 32u;
        let shift = first % 32u;
        var bits = vec3<u32>(table[word], table[word + 1u], table[word + 2u]);
        if (shift != 0u) {
            let next = vec3<u32>(bits.y, bits.z, table[word + 3u]);
            bits = (bits << vec3<u32>(shift)) | (next >> vec3<u32>(32u - shift));
        }
        // The product in quarter turns: two bits before the point, 94 after.
        let low = mul_wide(mantissa, bits.z);
        let middle = mul_wide(mantissa, bits.y);
        let mid = low.y + middle.x;
        let high = mantissa * bits.x + middle.y + select(0u, 1u, mid < low.y);
        quarter += high >> 30u;
        var fraction = vec2<u32>((high << 2u) | (mid >> 30u), (mid << 2u) | (low.x >> 30u));
        let beyond = (fraction.x >> 31u) == 1u;
        if (beyond) {
            quarter += 1u;
            fraction = vec2<u32>(~fraction.x, ~fraction.y);
        }
        // Times pi/2 with the leading zeros shifted out, so that the angle is
        // rounded once. No F32 is close enough to a quarter turn for more than
        // 31 of them.
        let zeros = countLeadingZeros(fraction.x) & 31u;
        let leading = (fraction.x << zeros) | ((fraction.y >> 1u) >> (31u - zeros));
        angle = f32(mul_wide(leading, 0xc90fdaa2u).y) * bitcast<f32>((96u - zeros) << 23u);
        if (beyond) { angle = -angle; }
    }
    let z = angle * angle;
    let sine = angle + angle * z * (-0.16666654611 + z * (0.0083321608736 + z * -0.00019515295891));
    let cosine = 1.0 - 0.5 * z + z * z * (0.04166664568298827 + z * (-0.001388731625493765 + z * 0.00002443315711809948));
    let value = select(sine, cosine, (quarter & 1u) == 1u);
    let mirrored = select(0u, bitcast<u32>(x) & 0x80000000u, turn == 0u);
    return bitcast<f32>(bitcast<u32>(value) ^ mirrored ^ ((quarter & 2u) << 30u));
}

fn apply_unary(op: u32, x: f32) -> f32 {
    switch op {
        case 0u: { return nan_max(x, 0.0); }
        case 1u: { return 0.5 * x * (1.0 + erf(x * 0.7071067811865476)); }
        case 2u: { return exp(x); }
        case 3u: { return log(x); }
        case 4u: { return sqrt(x); }
        case 5u: { return tanh_saturating(x); }
        case 6u: { return 1.0 / (1.0 + exp(-x)); }
        case 7u: { return -x; }
        case 8u: { return abs(x); }
        case 9u: { return select(select(0.0, 1.0, x > 0.0) - select(0.0, 1.0, x < 0.0), x, is_nan(x)); }
        case 10u: { return 1.0 / x; }
        case 11u: { return floor(x); }
        case 12u: { return ceil(x); }
        case 13u: { return round(x); }
        case 15u: { return expm1(x); }
        case 16u: { return log1p(x); }
        case 17u: { return circular(x, 0u); }
        case 18u: { return circular(x, 1u); }
        default: { return erf(x); }
    }
}

// Reductions, by code: 0 sum, 1 mean (divided by the caller), 2 max, 3 min,
// 4 product.
fn reduce_identity(op: u32) -> f32 {
    switch op {
        case 2u: { return bitcast<f32>(0xff800000u); }
        case 3u: { return bitcast<f32>(INFINITY_BITS); }
        case 4u: { return 1.0; }
        default: { return 0.0; }
    }
}
fn reduce_combine(op: u32, x: f32, y: f32) -> f32 {
    switch op {
        case 2u: { return nan_max(x, y); }
        case 3u: { return nan_min(x, y); }
        case 4u: { return x * y; }
        default: { return x + y; }
    }
}

// Backward windows. A gradient kernel asks which windows cover its input
// position instead of trying every output position, so its cost per position is
// the kernel's footprint and not the image.

const NO_WINDOW: u32 = 0xffffffffu;
// The output position whose window reads input position `at` at `tap`.
fn window_pos(at: u32, tap: u32, stride: u32, dilation: u32, pad: u32, out_size: u32) -> u32 {
    let shifted = at + pad;
    let reach = tap * dilation;
    if (shifted < reach || (shifted - reach) % stride != 0u) { return NO_WINDOW; }
    let pos = (shifted - reach) / stride;
    return select(NO_WINDOW, pos, pos < out_size);
}
// The first output position whose undilated window covers `at`, and the one
// after the last.
fn windows_over(at: u32, stride: u32, pad: u32, extent: u32, out_size: u32) -> vec2<u32> {
    let shifted = at + pad;
    let first = select(0u, 1u + (shifted - extent) / stride, shifted >= extent);
    return vec2<u32>(first, min(shifted / stride + 1u, out_size));
}
