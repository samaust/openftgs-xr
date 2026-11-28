// SPDX-License-Identifier: Apache-2.0

//! R-4, the sort (§3.2; §1.4 stages 3 and 4, E8, D-33): 10⁶ random keys with payloads
//! sorted on the GPU against a stable CPU sort; stability on repeated keys; `Depth16`
//! agrees on k̄₁₆; the sizing pass's dispatch arguments equal ⌈count / block⌉. The sort is
//! reached through `encode_prepare` and `FrameBuffers::read_back` (Q-69): each slot's key
//! is recomputed from its record's depth with `sort_key` (`sort_key16` with the model's
//! planes for `Depth16`, D-33), and `sorted` must equal the slots stably sorted by that
//! key.
//!
//! The depths are log-uniform over [`Z_MIN`, `Z_MAX`], inside the default `near` and `far`
//! (Q-69), so every digit of k̄, the most significant included, is well spread: a positive
//! float32's top byte changes once per factor of 4 in depth, so the 26 octaves give about
//! 20 of its values, where a narrow range would give two.

use crate::cull_support;

use cull_support::{Rng, draw, look_at, passes, prepare, sort_pose, upload, view};
use ftgsxr_core::{Camera, Model, Pose, Quat, UVec2, Vec3, sort_key, sort_key16};

/// E6's default planes, the random model's (`random_model`).
const NEAR: f32 = 0.01;
const FAR: f32 = 1e10;
use ftgsxr_render::{FrameBuffers, FrameContents, QualityTier, RenderMode, SortKey};
use ftgsxr_testkit::{gpu_context, layer_messages, random_model};

/// R-4's size.
const N: usize = 1_000_000;
/// The keys one workgroup of the sort's count pass takes (Q-85).
const SORT_BLOCK: u32 = 1024;
/// The frame's time: every row's time center, so every row is fully opaque in time.
const TAU: f64 = 0.95;

/// The nearest and farthest depths drawn, inside the default near (0.01) and far (10¹⁰).
const Z_MIN: f64 = 0.02;
const Z_MAX: f64 = 5.0e9;
/// The distinct top bytes of k̄ the random keys must fill (E8's layout: one value per
/// factor of 4 in depth, about 20 over [`Z_MIN`, `Z_MAX`]).
const MIN_TOP_BYTES: usize = 16;

/// The depth at `u` ∈ [0, 1] of the log-uniform range [`Z_MIN`, `Z_MAX`].
fn log_depth(u: f64) -> f32 {
    (Z_MIN * (Z_MAX / Z_MIN).powf(u)) as f32
}

/// A depth drawn log-uniformly over [`Z_MIN`, `Z_MAX`].
fn random_depth(rng: &mut Rng) -> f32 {
    log_depth(rng.range(0.0, 1.0))
}

/// Asserts the keys fill at least [`MIN_TOP_BYTES`] values of the top digit, so the most
/// significant radix pass sorts into many bins.
fn assert_top_digit_spread(keys: &[u32], shift: u32) {
    let mut top: Vec<u32> = keys.iter().map(|k| k >> shift).collect();
    top.sort_unstable();
    top.dedup();
    assert!(
        top.len() >= MIN_TOP_BYTES,
        "the keys fill {} values of the top digit",
        top.len()
    );
}

/// A camera at the origin looking along +z, 800 × 800 px, f = 400 px.
fn camera() -> Camera {
    look_at(
        Vec3::ZERO,
        Vec3::Z,
        400.0,
        UVec2::new(800, 800),
        [400.0, 400.0],
    )
}

/// `N` small, opaque, static rows in front of `camera()`, each at a depth from `depth`
/// and inside the image (|x|, |y| ≤ 0.4 z), so every row is visible; the scale grows with
/// the depth (0.0003 z, 0.12 px at f = 400 px), so near and far rows are alike on screen.
fn model(seed: u64, mut depth: impl FnMut(&mut Rng) -> f32) -> Model {
    let mut m = random_model(seed, N, 0);
    let mut rng = Rng(seed);
    for i in 0..N {
        let z = depth(&mut rng);
        let x = rng.range(-0.4, 0.4) as f32 * z;
        let y = rng.range(-0.4, 0.4) as f32 * z;
        m.position[i] = [x, y, z];
        m.velocity[i] = [0.0; 3];
        m.scale[i] = [0.0003 * z; 3];
        m.opacity[i] = 0.9;
        m.time_center[i] = TAU;
        m.duration[i] = 100.0;
    }
    m
}

fn identity_pose() -> Pose {
    Pose {
        translation: Vec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: 1.0,
    }
}

/// One frame of `model` under `tier`, every row visible.
fn frame(model: &Model, tier: &QualityTier) -> FrameContents {
    let dev = gpu_context();
    let gpu_model = upload(&dev, model, tier);
    let passes = passes(&dev, tier);
    let frame = FrameBuffers::new(&dev, tier, N as u32);
    let cam = camera();
    let draws = [draw(&gpu_model, identity_pose(), TAU, RenderMode::Splats)];
    let got = prepare(
        &dev,
        &passes,
        &frame,
        &draws,
        &sort_pose(&cam),
        &[view(cam)],
    );
    assert!(dev.take_validation_messages().is_empty());
    got
}

/// Each slot's key from its record's depth by `key` (E8, D-33).
fn keys(got: &FrameContents, key: impl Fn(f32) -> Option<u32>) -> Vec<u32> {
    got.records
        .iter()
        .map(|r| key(r.depth).expect("a visible record has z_c > 0"))
        .collect()
}

/// The slots 0, 1, … stably sorted by `keys` (Rust's `sort_by_key` is stable).
fn stable_order(keys: &[u32]) -> Vec<u32> {
    let mut order: Vec<u32> = (0..keys.len() as u32).collect();
    order.sort_by_key(|&slot| keys[slot as usize]);
    order
}

fn assert_sorted(got: &FrameContents, keys: &[u32]) {
    assert_eq!(got.visible_splats as usize, N, "every row is visible");
    assert!(!got.overflow);
    // Q-85: the blocks of 1024 keys.
    assert_eq!(
        got.sort_dispatch,
        [got.visible_splats.div_ceil(SORT_BLOCK), 1, 1]
    );
    assert_eq!(got.sorted.len(), N);
    let expected = stable_order(keys);
    let first = got.sorted.iter().zip(&expected).position(|(a, b)| a != b);
    assert_eq!(
        first, None,
        "the GPU order departs from the stable CPU sort"
    );
}

#[test]
#[ignore = "gpu"]
fn gpu_r04_sort_orders_a_million_random_keys_like_a_stable_cpu_sort() {
    let _layer = layer_messages(); // R-16, Q-105
    let m = model(0x4_01, random_depth);
    let got = frame(&m, &QualityTier::conformance());
    let k = keys(&got, sort_key);
    assert_top_digit_spread(&k, 24);
    assert_sorted(&got, &k);
}

#[test]
#[ignore = "gpu"]
fn gpu_r04_sort_is_stable_on_repeated_keys() {
    let _layer = layer_messages(); // R-16, Q-105
    // 1000 distinct depths over 10⁶ rows: every key repeats about 1000 times.
    let m = model(0x4_02, |rng| {
        log_depth((rng.next_u64() % 1000) as f64 / 999.0)
    });
    let got = frame(&m, &QualityTier::conformance());
    let k = keys(&got, sort_key);
    let mut distinct = k.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert!(distinct.len() <= 1000, "{} distinct keys", distinct.len());
    assert_top_digit_spread(&k, 24);
    assert_sorted(&got, &k);
}

#[test]
#[ignore = "gpu"]
fn gpu_r04_depth16_agrees_on_k16() {
    let _layer = layer_messages(); // R-16, Q-105
    let tier = QualityTier {
        sort_key: SortKey::Depth16,
        ..QualityTier::conformance()
    };
    let m = model(0x4_03, random_depth);
    assert_eq!(
        (m.conventions.near, m.conventions.far),
        (NEAR, FAR),
        "E6's default planes"
    );
    let got = frame(&m, &tier);
    let k = keys(&got, |d| sort_key16(d, NEAR, FAR).map(u32::from));
    // The depths beyond 128 m (two thirds of the log range) tie at key 0, in record order;
    // those nearer spread over k̄₁₆'s top byte.
    assert!(k.iter().filter(|&&k| k == 0).count() > N / 2);
    assert_top_digit_spread(&k, 8);
    assert_sorted(&got, &k);
}
