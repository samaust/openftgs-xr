// SPDX-License-Identifier: Apache-2.0

//! R-23 and R-24, a skinned clip (§3.2; E19, D-59, D-65): the committed clip of two
//! objects drawn by the cull's second entry point, against openftgs's reference renders of
//! its Gaussians posed by `tools/fixtures/make_clip_renders.py`, alone and overlapping a
//! probe in one frame. Also two instances of it at two times in one frame (§1.4 stage 1),
//! and its static bytes on the GPU (§1.12, Q-23). E15's tier for the renders.

use crate::cull_support;
use crate::display_support;
use crate::probe_support;

use cull_support::upload;
use display_support::{Run, probe_camera, render};
use ftgsxr_core::{GpuLayoutOptions, HalfFields, Model, Pose, Vec3, memory_estimate, open_model};
use ftgsxr_render::{GpuModel, HeadlessRenderer, ModelDraw, QualityTier, RenderMode};
use ftgsxr_testkit::{fixtures_dir, gpu_context, layer_messages, reference_render};
use probe_support::{check_items, probe, render_items, render_request};

fn clip() -> Model {
    open_model(&fixtures_dir().join("clip/two.safetensors")).expect("the clip fixture")
}

/// R-23: three times on frames, between them, and past the last one.
#[test]
#[ignore = "gpu"]
fn gpu_r23_the_clip_against_its_posed_gaussians() {
    let _layer = layer_messages(); // R-16, Q-105
    let (_, request) = probe("R23_clip");
    let items = render_items("R23_clip", &clip(), &request, &reference_render("R23_clip"));
    check_items("R23_clip", &items, true);
}

/// R-24: the clip and `R2_overlap_deg3`, one record buffer, one count and one sort.
#[test]
#[ignore = "gpu"]
fn gpu_r24_the_clip_overlapping_a_probe() {
    let _layer = layer_messages(); // R-16, Q-105
    let name = "R24_clip_and_probe";
    let (_, request) = probe(name);
    let mut renderer = HeadlessRenderer::new(QualityTier::conformance()).expect("an adapter");
    let instances = [clip(), probe("R2_overlap_deg3").0].map(|m| {
        let id = renderer.load(&m, request.sh_degree).expect("it loads");
        (id, Pose::IDENTITY)
    });
    let items = render_request(&mut renderer, &instances, name);
    check_items(name, &items, true);
}

fn draw<'a>(model: &'a GpuModel, x: f32, tau: f64) -> ModelDraw<'a> {
    let pose = Pose {
        translation: Vec3::new(x, 0.0, 0.0),
        scale: 0.4,
        ..Pose::IDENTITY
    };
    cull_support::draw(model, pose, tau, RenderMode::Splats)
}

/// Two instances of one clip in one frame, each with its own bones at its own time
/// (§1.4 stage 1): side by side, the layer is each one's own where it draws alone.
#[test]
#[ignore = "gpu"]
fn gpu_two_instances_of_a_clip_at_two_times() {
    let _layer = layer_messages(); // R-16, Q-105
    let dev = gpu_context();
    let clip = clip();
    let model = upload(&dev, &clip, &QualityTier::conformance());
    let cam = probe_camera();
    let run = Run {
        resolve: None,
        depth: false,
    };
    let frame = |draws: &[ModelDraw]| -> Vec<[f32; 4]> { render(&dev, draws, &cam, &run).layer };
    let (t0, t1) = (clip.time.tau0, clip.time.tau1);
    let (left, right) = (draw(&model, -1.0, t0), draw(&model, 1.0, t1));
    let (a, b) = (frame(&[left]), frame(&[right]));
    let both = frame(&[left, right]);
    let (mut lefts, mut rights) = (0, 0);
    for ((a, b), both) in a.iter().zip(&b).zip(&both) {
        assert!(a[3] == 0.0 || b[3] == 0.0, "the instances overlap");
        let alone = if a[3] > 0.0 { a } else { b };
        assert_eq!(alone, both);
        lefts += usize::from(a[3] > 0.0);
        rights += usize::from(b[3] > 0.0);
    }
    assert!(lefts > 50 && rights > 50, "{lefts} and {rights} pixels");
    // The control: the times differ on the image.
    assert_ne!(a, frame(&[draw(&model, -1.0, t1)]));
    assert_eq!(dev.take_validation_messages(), Vec::<String>::new());
}

/// §1.12, Q-23: a clip's static bytes are `memory_estimate`'s, in float32 and in half
/// precision.
#[test]
#[ignore = "gpu"]
fn gpu_a_clips_static_bytes_are_the_estimate() {
    let _layer = layer_messages(); // R-16, Q-105
    let dev = gpu_context();
    let clip = clip();
    let n = clip.len() as u64;
    let half = HalfFields {
        velocity: true,
        scale: true,
        rotation: true,
        opacity: true,
        sh: true,
    };
    for (half, per_row) in [(HalfFields::default(), 68), (half, 46)] {
        let tier = QualityTier {
            layout: GpuLayoutOptions { half, sh_cap: None },
            ..QualityTier::conformance()
        };
        let model = upload(&dev, &clip, &tier);
        let estimate = memory_estimate(n, clip.sh_degree, &tier.layout, false, true);
        assert_eq!(model.memory_bytes(), estimate.static_bytes);
        assert_eq!(model.memory_bytes(), n * per_row);
    }
    assert_eq!(dev.take_validation_messages(), Vec::<String>::new());
}
