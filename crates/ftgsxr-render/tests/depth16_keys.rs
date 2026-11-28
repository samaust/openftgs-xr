// SPDX-License-Identifier: Apache-2.0

//! `Depth16`'s key k̄₁₆ in a frame (E8, §1.4 stages 1, 2 and 4, D-33): with several
//! instances the frame keys every record on one range, the smallest `near` and the largest
//! f = min(`far`, 128 m) of its instances (D-5, Q-474), and the sort orders the slots
//! stably by it; in shared-center mode the record's key is k̄₁₆ of its forward depth at the
//! sort pose, in the key's low 16 bits (D-4), and the sort orders by it. Each check runs
//! through `encode_prepare` and `FrameBuffers::read_back` (Q-69), against
//! `ftgsxr_core::sort_key16`.

use crate::cull_support;

use cull_support::{Rng, draw, look_at, passes, prepare, sort_pose, upload, view};
use ftgsxr_core::{Camera, Model, Pose, UVec2, Vec3, sort_key16};
use ftgsxr_render::{FrameBuffers, QualityTier, RenderMode, SortKey, SortMode, SortPose};
use ftgsxr_testkit::{gpu_context, layer_messages, random_model};

/// The frame's time: every row's time center, so every row is fully opaque in time.
const TAU: f64 = 0.95;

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

/// `n` small, opaque, static rows in front of `camera()` at depths log-uniform over
/// [`z0`, `z1`], inside the image, on the side of x that `side` gives (so the test can
/// tell the instances' records apart), under the planes `near` and `far`.
fn model(seed: u64, n: usize, (z0, z1): (f64, f64), side: f32, (near, far): (f32, f32)) -> Model {
    let mut m = random_model(seed, n, 0);
    m.conventions.near = near;
    m.conventions.far = far;
    let mut rng = Rng(seed);
    for i in 0..n {
        let z = (z0 * (z1 / z0).powf(rng.range(0.0, 1.0))) as f32;
        let x = side * rng.range(0.02, 0.4) as f32 * z;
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

/// The slots 0, 1, … stably sorted by `keys`.
fn stable_order(keys: &[u32]) -> Vec<u32> {
    let mut order: Vec<u32> = (0..keys.len() as u32).collect();
    order.sort_by_key(|&slot| keys[slot as usize]);
    order
}

/// Two instances in one `Depth16` frame, the first under the planes (0.01, 50 m) and the
/// second under (2 m, 10¹⁰), their depths interleaved: the frame's range is (0.01, 128 m)
/// (D-5), whose s is 11 where the second instance's own would be 10, and whose f is above
/// the first's 50 m. `sorted` is the slots stably sorted by k̄₁₆ on that range, which an
/// instance's own range would not give.
// Q-474
#[test]
#[ignore = "gpu"]
fn gpu_depth16_two_instances_key_on_the_frame_range() {
    let _layer = layer_messages(); // R-16, Q-105
    let dev = gpu_context();
    let tier = QualityTier {
        sort_key: SortKey::Depth16,
        ..QualityTier::conformance()
    };
    let a = model(0x0866_000a, 20_000, (1.0, 45.0), 1.0, (0.01, 50.0));
    let b = model(0x0866_000b, 20_000, (2.5, 120.0), -1.0, (2.0, 1e10));
    let (ga, gb) = (upload(&dev, &a, &tier), upload(&dev, &b, &tier));
    let frame = FrameBuffers::new(&dev, &tier, (a.len() + b.len()) as u32);
    let cam = camera();
    let got = prepare(
        &dev,
        &passes(&dev, &tier),
        &frame,
        &[
            draw(&ga, Pose::IDENTITY, TAU, RenderMode::Splats),
            draw(&gb, Pose::IDENTITY, TAU, RenderMode::Splats),
        ],
        &sort_pose(&cam),
        &[view(cam)],
    );
    assert!(dev.take_validation_messages().is_empty());
    assert_eq!(
        got.visible_splats as usize,
        a.len() + b.len(),
        "every row is visible"
    );
    assert!(!got.overflow);
    let keys: Vec<u32> = got
        .records
        .iter()
        .map(|r| u32::from(sort_key16(r.depth, 0.01, 1e10).expect("z_c > 0")))
        .collect();
    let expected = stable_order(&keys);
    let first = got.sorted.iter().zip(&expected).position(|(x, y)| x != y);
    assert_eq!(
        first, None,
        "the order departs from k̄₁₆ on the frame's range"
    );

    // Each instance keyed on its own planes would order the slots otherwise, so the check
    // above tells the two apart. A record's instance is its side of x: `look_at`'s image x
    // is the stage's −x here, so the first instance's centers lie left of the principal
    // point.
    let own: Vec<u32> = got
        .records
        .iter()
        .map(|r| {
            let (near, far) = if r.mean_px.x < 400.0 {
                (0.01, 50.0)
            } else {
                (2.0, 1e10)
            };
            u32::from(sort_key16(r.depth, near, far).expect("z_c > 0"))
        })
        .collect();
    assert_ne!(stable_order(&own), expected);
}

/// A shared-center `Depth16` frame (D-4), in both record layouts: every record's key is
/// k̄₁₆ of its forward depth at the sort pose, in the low 16 bits with the high 16 bits
/// clear, equal to `sort_key16` of the depth along the sort pose's axis (here μ^S's z,
/// exactly, as the sort pose is the origin looking along +z), every depth beyond 128 m
/// at key 0, and `sorted` is the slots stably sorted by the records' keys.
#[test]
#[ignore = "gpu"]
fn gpu_depth16_shared_center_records_hold_k16_and_sort_on_it() {
    let _layer = layer_messages(); // R-16, Q-105
    let dev = gpu_context();
    let m = model(0x0866_000c, 20_000, (0.5, 200.0), 1.0, (0.01, 1e10));
    let eye = |dx: f32| {
        look_at(
            Vec3::X * dx,
            Vec3::X * dx + Vec3::Z,
            400.0,
            UVec2::new(800, 800),
            [400.0, 400.0],
        )
    };
    let (left, right) = (eye(-0.032), eye(0.032));
    let sort = SortPose {
        origin: Vec3::ZERO,
        forward: Vec3::Z,
    };
    for half_records in [false, true] {
        let tier = QualityTier {
            sort_key: SortKey::Depth16,
            sort_mode: SortMode::SharedCenter,
            half_records,
            ..QualityTier::conformance()
        };
        let gpu_model = upload(&dev, &m, &tier);
        let frame = FrameBuffers::new(&dev, &tier, m.len() as u32);
        let got = prepare(
            &dev,
            &passes(&dev, &tier),
            &frame,
            &[draw(&gpu_model, Pose::IDENTITY, TAU, RenderMode::Splats)],
            &sort,
            &[view(left), view(right)],
        );
        assert!(dev.take_validation_messages().is_empty());
        assert!(got.shared.len() > m.len() / 2, "half Σ^S: {half_records}");
        assert!(!got.overflow);
        let mut beyond = 0;
        for r in &got.shared {
            assert_eq!(r.key >> 16, 0, "k̄₁₆ in the low 16 bits");
            // The sort pose is the origin looking along +z: the forward depth is μ^S's z.
            let depth = r.mean_stage.z;
            let want = u32::from(sort_key16(depth, 0.01, 1e10).expect("z > 0"));
            assert_eq!(r.key, want, "depth {depth}");
            if depth >= 128.0 {
                assert_eq!(r.key, 0, "depth {depth} beyond f");
                beyond += 1;
            }
        }
        assert!(beyond > 0, "some records lie beyond 128 m");
        let keys: Vec<u32> = got.shared.iter().map(|r| r.key).collect();
        let expected = stable_order(&keys);
        let first = got.sorted.iter().zip(&expected).position(|(x, y)| x != y);
        assert_eq!(first, None, "half Σ^S: {half_records}");
    }
}
