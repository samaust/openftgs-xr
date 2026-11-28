// SPDX-License-Identifier: Apache-2.0

//! U-13 (E8's CPU keys, §2.1 `sort_key` and `sort_key16`, D-33; `cpu` lane): on 10⁵ random
//! positive depths ascending k̄ is descending depth, strictly except at equal depths;
//! `Depth16`'s k̄₁₆ fits in 16 bits and never reverses k̄'s order on depths in [`near`,
//! `far`], and every depth ≥ 128 m has key 0; a depth ≤ 0 is never keyed. Exact.

use ftgsxr_core::{sort_key, sort_key16};

/// E6's default near and far planes (0.01, 10¹⁰).
const NEAR: f32 = 0.01;
const FAR: f32 = 1e10;
use proptest::prelude::*;

/// SplitMix64, a small deterministic generator for the row's 10⁵ draws.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform value in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Checks the row's order properties on `depths`, all finite and positive: k̄'s on all of
/// them, k̄₁₆'s (with E6's default planes) on those in [`NEAR`, `FAR`].
fn check_order(depths: &[f32]) -> Result<(), TestCaseError> {
    let keyed: Vec<(u32, f32)> = depths
        .iter()
        .map(|d| (sort_key(*d).expect("a positive depth is keyed"), *d))
        .collect();
    let mut sorted = keyed.clone();
    sorted.sort_by_key(|(k, _)| *k);
    for pair in sorted.windows(2) {
        let ((k0, d0), (k1, d1)) = (pair[0], pair[1]);
        // Ascending k̄ is descending depth; equal keys exactly at equal depths.
        prop_assert!(d0 >= d1, "k̄ {k0} < {k1} but depth {d0} < {d1}");
        prop_assert_eq!(k0 == k1, d0 == d1);
    }
    // k̄₁₆ on the depths inside the planes, in k̄'s order: it never decreases, so it never
    // reverses k̄'s order (it may tie). A value that did not fit in 16 bits would wrap and
    // fall below its far neighbour's somewhere among 10⁵ depths over the whole range.
    let mut planes: Vec<(u32, f32)> = sorted
        .into_iter()
        .filter(|(_, d)| (NEAR..=FAR).contains(d))
        .collect();
    planes.dedup();
    for pair in planes.windows(2) {
        let ((_, d0), (_, d1)) = (pair[0], pair[1]);
        let (a, b) = (key16(d0), key16(d1));
        prop_assert!(
            a <= b,
            "k̄₁₆ {a} at depth {d0} > {b} at the nearer depth {d1}"
        );
    }
    // Every depth at or beyond 128 m, inside the planes or beyond `FAR`, has key 0.
    for (_, d) in &keyed {
        if *d >= 128.0 {
            prop_assert_eq!(key16(*d), 0, "depth {}", d);
        }
    }
    Ok(())
}

/// k̄₁₆ with E6's default planes, for a depth that has one.
fn key16(depth: f32) -> u16 {
    sort_key16(depth, NEAR, FAR).expect("a positive depth is keyed")
}

#[test]
fn u13_key_of_depth_1_by_hand() {
    // bits(1.0) = 0x3F80_0000, k̄ = 0xFFFF_FFFF − 0x3F80_0000 = 0xC07F_FFFF.
    assert_eq!(sort_key(1.0), Some(0xC07F_FFFF));
    // bits(2.0) = 0x4000_0000: the farther primitive has the smaller key.
    assert_eq!(sort_key(2.0), Some(0xBFFF_FFFF));
}

#[test]
fn u13_key16_by_hand_with_the_default_planes() {
    // f = min(10¹⁰, 128) = 128, bits(128) = 0x4300_0000; bits(0.01) = 0x3C23_D70A. The range
    // 0x4300_0000 − 0x3C23_D70A = 0x06DC_28F6 needs 27 bits, so s = 11 (E8: "11 with E6's
    // defaults"); 0x06DC_28F6 >> 10 = 0x1_B70A would not fit.
    assert_eq!(u32::from(key16(NEAR)), 0x06DC_28F6 >> 11);
    assert_eq!(key16(NEAR), 0xDB85);
    // bits(1.0) = 0x3F80_0000: (0x4300_0000 − 0x3F80_0000) >> 11 = 0x0380_0000 >> 11.
    assert_eq!(key16(1.0), 0x7000);
    // bits(2.0) = 0x4000_0000: farther, smaller.
    assert_eq!(key16(2.0), 0x6000);
    // At and beyond f, key 0; below near, the clamp gives near's key (D-4's shared depths).
    assert_eq!(key16(128.0), 0);
    assert_eq!(key16(1000.0), 0);
    assert_eq!(key16(FAR), 0);
    assert_eq!(key16(0.001), 0xDB85);
    // One step of k̄₁₆ is 2¹¹ ulps of float32: 2⁻¹² relative just above 1 m, where
    // 1 + 2⁻¹³ (2¹⁰ ulps) still truncates to the farther key, and 2⁻¹³ just below, where
    // the ulp halves and 1 − 2⁻¹³ is the next key nearer.
    assert_eq!(key16(1.0 + 2f32.powi(-13)), 0x7000 - 1);
    assert_eq!(key16(1.0 + 2f32.powi(-12)), 0x7000 - 1);
    assert_eq!(key16(1.0 + 2f32.powi(-11)), 0x7000 - 2);
    assert_eq!(key16(1.0 - 2f32.powi(-13)), 0x7001);
}

#[test]
fn u13_key16_takes_the_planes_it_is_given() {
    // A far plane nearer than 128 m is f itself: bits(64) = 0x4280_0000, so the range from
    // 0.01 is 0x065C_28F6, 27 bits again, s = 11.
    assert_eq!(sort_key16(64.0, NEAR, 64.0), Some(0));
    assert_eq!(
        sort_key16(NEAR, NEAR, 64.0),
        Some((0x065C_28F6 >> 11) as u16)
    );
    // A range that fits in 16 bits has s = 0: near = 1, far = 1 + 2⁻⁸ spans 2¹⁵ ulps.
    let far = 1.0 + 2f32.powi(-8);
    assert_eq!(sort_key16(1.0, 1.0, far), Some(0x8000));
    assert_eq!(sort_key16(far, 1.0, far), Some(0));
    // Q-474's empty or crossed ranges. A near plane ≤ 0 reads as lo = 0: the range from 0
    // to bits(128) = 0x4300_0000 needs 31 bits, s = 15. The smallest positive float32 (bits
    // 1) keys (0x4300_0000 − 1) >> 15, and 1 m (0x4300_0000 − 0x3F80_0000) >> 15.
    let tiny = f32::from_bits(1);
    assert_eq!(sort_key16(tiny, 0.0, FAR), Some(0x85FF));
    assert_eq!(sort_key16(tiny, -1.0, FAR), Some(0x85FF));
    assert_eq!(sort_key16(1.0, 0.0, FAR), Some(0x0700));
    // A near plane beyond f, or a far plane ≤ 0, leaves an empty range: every depth is 0.
    for (near, far) in [(200.0, FAR), (0.01, -5.0), (0.01, 0.0)] {
        for d in [1e-6, 0.01, 1.0, 150.0, 1e9] {
            assert_eq!(
                sort_key16(d, near, far),
                Some(0),
                "depth {d}, planes {near}, {far}"
            );
        }
    }
}

#[test]
fn u13_ascending_key_is_descending_depth_on_100000_random_depths() {
    let mut rng = SplitMix64(0x5EED_0013);
    let mut depths = Vec::with_capacity(100_000);
    while depths.len() < 100_000 {
        let d = match rng.next() % 4 {
            // Room scale, where E8 meets most depths.
            0 => (0.01 + 20.0 * rng.unit()) as f32,
            // Log-uniform over the near and far planes' range.
            1 => 10f64.powf(-2.0 + 12.0 * rng.unit()) as f32,
            // Any positive finite float32 bit pattern, subnormals included.
            2 => f32::from_bits((rng.next() as u32) % 0x7F80_0000),
            // A repeat of an earlier depth, so that equal depths occur.
            _ => match depths.len() {
                0 => 1.0,
                n => depths[(rng.next() % n as u64) as usize],
            },
        };
        if d > 0.0 && d.is_finite() {
            depths.push(d);
        }
    }
    check_order(&depths).unwrap();
}

#[test]
fn u13_depth_at_or_below_0_or_not_finite_is_never_keyed() {
    for d in [
        0.0,
        -0.0,
        -1e-30,
        -1.0,
        -1e10,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::INFINITY,
    ] {
        assert_eq!(sort_key(d), None, "depth {d}");
        assert_eq!(sort_key16(d, NEAR, FAR), None, "depth {d}");
    }
    // The smallest positive float32 is keyed.
    assert_eq!(sort_key(f32::from_bits(1)), Some(u32::MAX - 1));
}

proptest! {
    #[test]
    fn u13_proptest_key_order(depths in prop::collection::vec(
        prop_oneof![
            0.01f32..1e3,
            prop::num::f32::POSITIVE.prop_filter("finite, > 0", |d| d.is_finite() && *d > 0.0),
        ],
        1..2000,
    )) {
        check_order(&depths)?;
    }

    #[test]
    fn u13_proptest_non_positive_depth_is_never_keyed(d in prop::num::f32::ANY) {
        prop_assert_eq!(sort_key(d).is_some(), d > 0.0 && d.is_finite());
        prop_assert_eq!(sort_key16(d, NEAR, FAR).is_some(), d > 0.0 && d.is_finite());
    }
}
