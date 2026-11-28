// SPDX-License-Identifier: Apache-2.0

//! R-22, `Depth16`'s bound (§3.2, §1.12, E8, D-37; `ds` lane): the 1 M-primitive `kitchen`
//! model (`kitchen_1m.safetensors`, §1.12 P-1's model, Q-410) in `quest-low`, rendered with
//! `Depth32` and twice with `Depth16` by the headless `render`, which sorts per view
//! (Q-109), from the benchmarks' orbit about the model's content box (72 cameras at 5°
//! steps, Q-102, Q-407) and from the same directions at 1 m and 0.5 m from the box's center
//! (Q-476). Per camera: PSNR ≥ 40 dB (calibrated) of each `Depth16` render against
//! `Depth32` and between the two `Depth16` renders, s_α = 0 in each comparison, and no
//! render overflows, read from the same frame's statistics through `encode_prepare`
//! (Q-476). Every camera's figures go to standard error.
//!
//! Without `$OPENFTGS_DATASETS`, or without the file, the test fails with the reason: running
//! the `ds` lane is the request for the dataset's models (§2.7 Lanes).

use crate::cull_support;

use std::path::PathBuf;

use cull_support::{draw, passes, prepare, sort_pose, upload, view};
use ftgsxr_core::{Camera, Fov, Mat3, Model, Pose, Quat, RenderImage, Vec3, open_model};
use ftgsxr_render::{
    Capacity, FrameBuffers, HeadlessRenderer, ModelId, QualityTier, RenderMode, SortKey, SortMode,
};
use ftgsxr_testkit::{layer_messages, metrics};

/// §1.12's calibrated bound on the PSNR of a `Depth16` render (R-22).
const MIN_PSNR: f64 = 40.0;
/// Q-102's orbit: cameras, field of view and image size.
const ORBIT: usize = 72;
const FOV_DEG: f32 = 60.0;
const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;

/// `$OPENFTGS_DATASETS/xr-fixtures/kitchen_1m.safetensors`.
///
/// # Panics
///
/// When the variable is unset or the file is absent, with the reason (§2.7 Lanes).
fn kitchen_1m() -> PathBuf {
    let root = std::env::var_os("OPENFTGS_DATASETS").unwrap_or_else(|| {
        panic!(
            "R-22: $OPENFTGS_DATASETS is unset; the ds lane reads \
             xr-fixtures/kitchen_1m.safetensors"
        )
    });
    let path = PathBuf::from(root).join("xr-fixtures/kitchen_1m.safetensors");
    assert!(
        path.is_file(),
        "R-22: {} is absent; run tools/fixtures/train_tiny.sh kitchen_1m to write it",
        path.display()
    );
    path
}

/// The stage-space rotation of a camera (looking along −z with y up) that looks along
/// `forward` with y up.
fn look_rotation(forward: Vec3) -> Quat {
    let back = -forward.normalize();
    let right = Vec3::Y.cross(back).normalize();
    let up = back.cross(right);
    Quat::from_mat3(&Mat3::from_cols(right, up, back))
}

/// One of R-22's cameras: its set and step, and the view at its τ.
struct Shot {
    set: &'static str,
    k: usize,
    camera: Camera,
    tau: f64,
}

/// R-22's 216 cameras about `model`'s content box B_c (Q-102, Q-407, Q-476): orbit camera k
/// at 5k° on a horizontal circle about B_c's center of radius twice its half-diagonal, a
/// quarter of the radius above it, looking at the center, at τ₀ + k/71 (τ₁ − τ₀); then
/// the same directions and times with the eye 1 m and 0.5 m from the center.
// Q-476
fn shots(model: &Model) -> Vec<Shot> {
    let b = model.content_bounds();
    let center = (b.min + b.max) / 2.0;
    let radius = (b.max - b.min).length().max(1e-3);
    let (tau0, tau1) = (model.time.tau0, model.time.tau1);
    let mut shots = Vec::new();
    for (set, distance) in [("orbit", None), ("1 m", Some(1.0)), ("0.5 m", Some(0.5))] {
        for k in 0..ORBIT {
            let angle = (k as f32 * 5.0).to_radians();
            let offset = radius * Vec3::new(angle.cos(), 0.25, angle.sin());
            let eye = center + distance.map_or(offset, |d| d * offset.normalize());
            let camera = Camera::from_stage_pose(
                eye,
                look_rotation(center - eye),
                Fov::Vertical {
                    radians: FOV_DEG.to_radians(),
                },
                WIDTH,
                HEIGHT,
            );
            let f = k as f64 / (ORBIT - 1) as f64;
            shots.push(Shot {
                set,
                k,
                camera,
                tau: tau0 * (1.0 - f) + tau1 * f,
            });
        }
    }
    shots
}

/// A headless renderer of `quest-low` with `key`, the model loaded.
fn renderer(model: &Model, key: SortKey) -> (HeadlessRenderer, ModelId) {
    let mut r = HeadlessRenderer::new(QualityTier {
        sort_key: key,
        ..QualityTier::quest_low()
    })
    .expect("an adapter");
    let id = r
        .load(model, None)
        .expect("the model fits quest-low's budget");
    (r, id)
}

/// `shot`'s render by `r` over black (Q-476).
fn render(r: &mut (HeadlessRenderer, ModelId), shot: &Shot) -> RenderImage {
    r.0.render(&[(r.1, Pose::IDENTITY)], &shot.camera, shot.tau, [0.0; 3])
        .unwrap_or_else(|e| panic!("{} {}: {e}", shot.set, shot.k))
}

#[test]
#[ignore = "ds"]
fn ds_r22_depth16_within_40_db_of_depth32_and_of_itself() {
    let _layer = layer_messages(); // R-16, Q-105
    let path = kitchen_1m();
    let model = open_model(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut d32 = renderer(&model, SortKey::Depth32);
    let mut d16 = renderer(&model, SortKey::Depth16);

    // Q-476: the overflow flag of each camera's frame, through `encode_prepare` with the
    // render's own frame (§1.4 stages 1–3 in `quest-low`, per view as `render` sorts,
    // Q-109, at the tier's capacity C). The count does not depend on the key.
    let tier = QualityTier {
        sort_mode: SortMode::PerView,
        ..QualityTier::quest_low()
    };
    let Capacity::Fixed(capacity) = tier.capacity else {
        panic!("quest-low has a fixed capacity (§1.12)");
    };
    let dev = ftgsxr_testkit::gpu_context();
    let gpu_model = upload(&dev, &model, &tier);
    let passes = passes(&dev, &tier);
    let frame = FrameBuffers::new(&dev, &tier, capacity);

    let mut failures = Vec::new();
    for shot in shots(&model) {
        let stats = prepare(
            &dev,
            &passes,
            &frame,
            &[draw(
                &gpu_model,
                Pose::IDENTITY,
                shot.tau,
                RenderMode::Splats,
            )],
            &sort_pose(&shot.camera),
            &[view(shot.camera)],
        );
        let reference = render(&mut d32, &shot);
        let first = render(&mut d16, &shot);
        let second = render(&mut d16, &shot);
        let pairs = [
            ("Depth16 against Depth32", metrics(&reference, &first)),
            (
                "second Depth16 against Depth32",
                metrics(&reference, &second),
            ),
            ("Depth16 against Depth16", metrics(&first, &second)),
        ];
        let figures: Vec<String> = pairs
            .iter()
            .map(|(_, m)| format!("{:.2} dB s_α {:.6}", m.psnr, m.alpha))
            .collect();
        eprintln!(
            "R-22 {} {:2} τ {:.4}: {} visible, overflow {}; {}",
            shot.set,
            shot.k,
            shot.tau,
            stats.visible_splats,
            stats.overflow,
            figures.join("; ")
        );
        if stats.overflow {
            failures.push(format!(
                "{} {}: overflow ({} visible, C = {capacity})",
                shot.set, shot.k, stats.visible_splats
            ));
        }
        for (label, m) in pairs {
            // A NaN fails; an infinite PSNR (identical renders) passes.
            if m.psnr.is_nan() || m.psnr < MIN_PSNR || m.alpha != 0.0 {
                failures.push(format!(
                    "{} {}: {label}: PSNR {:.2} dB, s_α {:.6}",
                    shot.set, shot.k, m.psnr, m.alpha
                ));
            }
        }
    }
    assert!(dev.take_validation_messages().is_empty());
    assert!(
        failures.is_empty(),
        "R-22: {} failures:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
