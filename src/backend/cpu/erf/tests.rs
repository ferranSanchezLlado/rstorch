use super::*;

#[test]
fn erf_matches_known_values() {
    // Reference values from a high-precision erf.
    let cases = [
        (0.0, 0.0),
        (0.5, 0.520_499_877_813_046_5),
        (1.0, 0.842_700_792_949_714_9),
        (2.0, 0.995_322_265_018_952_7),
        (-1.0, -0.842_700_792_949_714_9),
        (3.0, 0.999_977_909_503_001_4),
    ];
    for (x, want) in cases {
        assert!(
            (erf(x) - want).abs() < 1e-12,
            "erf({x}) = {} != {want}",
            erf(x)
        );
    }
    // Saturation and NaN.
    assert_eq!(erf(10.0), 1.0);
    assert_eq!(erf(-10.0), -1.0);
    assert!(erf(f64::NAN).is_nan());
}

/// `x·Φ(x)` from 130-digit arithmetic, where `1 + erf` has cancelled.
const LOWER_TAIL: [(f64, f64); 9] = [
    (-3.25, -1.875_331_387_769_992_8e-3),
    (-4.0, -1.266_849_673_324_797e-4),
    (-5.5, -1.044_425_935_623_824_5e-7),
    (-7.0, -8.958_687_807_200_846e-12),
    (-8.25, -6.533_774_209_580_044e-16),
    (-8.5, -8.057_604_598_872_82e-17),
    (-10.0, -7.619_853_024_160_526e-23),
    (-13.0, -7.952_313_719_414_843e-38),
    (-14.0, -1.091_095_154_686_992e-43),
];

/// The formula [`gelu`] keeps above -3, over the whole line.
fn cancelling(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x * FRAC_1_SQRT_2))
}

/// Every `STEP`-th `f32` bit pattern: all exponents, both signs, infinities and
/// NaNs.
fn sweep() -> impl Iterator<Item = f32> {
    const STEP: usize = 521;
    (0..=u32::MAX).step_by(STEP).map(f32::from_bits)
}

#[test]
fn gelu_keeps_its_digits_in_the_lower_tail() {
    for (x, want) in LOWER_TAIL {
        let off = |got: f64| (got / want - 1.0).abs();
        assert!(off(gelu(x)) < 1e-13, "gelu({x}) = {:e}", gelu(x));
        assert!(off(gelu_narrow(x)) < 1e-9, "{x}: {:e}", gelu_narrow(x));
    }
    // -7.9e-324, whose `exp(-x²/2)` has underflowed most of the way.
    assert_eq!(gelu(-38.55), -f64::from_bits(2));
    assert_eq!(gelu_narrow(-40.0) as f32, 0.0);
    assert!(gelu(f64::NEG_INFINITY).is_nan(), "0 · ∞");
    assert_eq!(gelu_narrow(f64::INFINITY), f64::INFINITY);
    assert!(gelu_narrow(f64::NAN).is_nan());
}

#[test]
fn the_table_changes_no_f32() {
    // Among these are the six values the table alone rounds the other way.
    let edges = [
        0.0,
        -0.0,
        f32::MIN_POSITIVE,
        1e-20,
        1.0,
        -3.0,
        8.485_281,
        -2.105_740_5e-5,
        -2.748_242,
        0.006_683_667,
        -0.006_683_667,
        0.015_418_678,
        -0.015_418_678,
    ];
    let near = edges
        .iter()
        .flat_map(|v| (v.to_bits().saturating_sub(300)..v.to_bits() + 300).map(f32::from_bits));
    for x in sweep().chain(near) {
        let wide = f64::from(x);
        let same = |got: f64, want: f64, what: &str| {
            let (got, want) = (got as f32, want as f32);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "{what}({x:e}): {got:e} {want:e}"
            );
        };
        same(erf_narrow(wide), erf(wide), "erf");
        if x < -3.0 {
            continue;
        }
        same(gelu_narrow(wide), cancelling(wide), "gelu");
    }
}

/// How many units in the last place of an `f32` `got` is from `want`.
fn ulps(got: f32, want: f64) -> f64 {
    let place = f64::from((want as f32).abs().next_up()) - f64::from((want as f32).abs());
    (f64::from(got) - want).abs() / place
}

#[test]
fn f32_gelu_is_the_definition_rounded_in_the_lower_tail() {
    let (mut worst, mut worst_cancelling) = (0.0f64, 0.0f64);
    // The bit patterns of -3 and -16 bound the tail; past it the result is -0.
    let sampled = ((-3.0f32).to_bits()..(-16.0f32).to_bits()).step_by(211);
    // Where polynomials this short, stretched to -10.5, rounded the wrong way.
    for bits in sampled.chain([0xc129_a482]) {
        let x = f32::from_bits(bits);
        let want = gelu(f64::from(x));
        let got = gelu_narrow(f64::from(x)) as f32;
        assert_eq!(got.to_bits(), (want as f32).to_bits(), "gelu({x})");
        worst = worst.max(ulps(got, want));
        worst_cancelling = worst_cancelling.max(ulps(cancelling(f64::from(x)) as f32, want));
    }
    assert!(worst <= 0.5 && worst_cancelling > 1e6);
    // From 85-digit arithmetic.
    let x = f64::from(f32::from_bits(0xc129_a482));
    assert_eq!((gelu_narrow(x) as f32).to_bits(), 0x963e_10d5);
}

/// The lazy executor evaluates the reduced dtypes with the `f64` definitions.
#[test]
fn the_table_changes_no_f16_or_bf16() {
    for bits in 0..=u16::MAX {
        let half = half::f16::from_bits(bits);
        let brain = half::bf16::from_bits(bits);
        for (narrow, wide) in [
            (gelu_narrow as fn(f64) -> f64, gelu as fn(f64) -> f64),
            (erf_narrow, erf),
        ] {
            let round = |v: f64| half::f16::from_f64(v).to_bits();
            assert_eq!(
                round(narrow(half.to_f64())),
                round(wide(half.to_f64())),
                "{half}"
            );
            let round = |v: f64| half::bf16::from_f64(v).to_bits();
            assert_eq!(
                round(narrow(brain.to_f64())),
                round(wide(brain.to_f64())),
                "{brain}"
            );
        }
    }
}
