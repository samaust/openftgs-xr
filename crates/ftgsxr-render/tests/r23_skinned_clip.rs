// SPDX-License-Identifier: Apache-2.0

//! R-23, R-24 and R-25, a skinned clip (§3.2; E19, D-59, D-65): the committed clip of two
//! objects drawn by the cull's second entry point, against openftgs's reference renders of
//! its primitives posed by `tools/fixtures/make_clip_renders.py`, alone and overlapping a
//! probe in one frame; and its two objects against the same objects as separate clips
//! (§1.5, D-64). Also its centers and trim (§1.4 stages 2 and 6, E17), two instances of it
//! at two times in one frame (§1.4 stage 1), and its static bytes on the GPU (§1.12, Q-23).
//! E15's tier for the renders.

use crate::cull_support;
use crate::display_support;
use crate::probe_support;

use cull_support::{look_at, passes, prepare, sort_pose, upload, view};
use display_support::{Run, probe_camera, render};
use ftgsxr_core::{
    ClipObject, GpuLayoutOptions, HalfFields, Model, Pose, Quat, Skin, Trim, TrimMode, UVec2, Vec3,
    bones_at, memory_estimate, open_model, skinned,
};
use ftgsxr_render::{
    Colormap, FrameBuffers, GpuModel, HeadlessRenderer, ModelDraw, ModelId, QualityTier, RenderMode,
};
use ftgsxr_testkit::{fixtures_dir, gpu_context, layer_messages, reference_render};
use probe_support::{check_items, probe, render_items, render_request};

fn clip() -> Model {
    open_model(&fixtures_dir().join("clip/two.safetensors")).expect("the clip fixture")
}

/// R-23: three times on frames, between them, and past the last one.
#[test]
#[ignore = "gpu"]
fn gpu_r23_the_clip_against_its_posed_primitives() {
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

/// Object `o` of `clip` as a clip of its own: its rows, its bones and their motion.
fn alone(clip: &Model, o: usize) -> Model {
    let skin = clip.skin.as_ref().expect("a clip");
    let before = |f: fn(&ClipObject) -> u32| skin.objects[..o].iter().map(f).sum::<u32>() as usize;
    let object = skin.objects[o].clone();
    let (row, bone) = (before(|o| o.gaussians), before(|o| o.bones));
    let rows = row..row + object.gaussians as usize;
    let bones = bone..bone + object.bones as usize;
    let (b, count) = (skin.center.len(), skin.objects.len());
    let mut one = clip.clone();
    one.position = clip.position[rows.clone()].to_vec();
    one.time_center = clip.time_center[rows.clone()].to_vec();
    one.duration = clip.duration[rows.clone()].to_vec();
    one.velocity = clip.velocity[rows.clone()].to_vec();
    one.scale = clip.scale[rows.clone()].to_vec();
    one.rotation = clip.rotation[rows.clone()].to_vec();
    one.opacity = clip.opacity[rows.clone()].to_vec();
    assert_eq!(clip.sh_degree, 0);
    one.sh = clip.sh[3 * rows.start..3 * rows.end].to_vec();
    one.skin = Some(Skin {
        objects: vec![object],
        center: skin.center[bones.clone()].to_vec(),
        position: skin
            .position
            .chunks(b)
            .flat_map(|f| f[bones.clone()].to_vec())
            .collect(),
        rotation: skin
            .rotation
            .chunks(b)
            .flat_map(|f| f[bones.clone()].to_vec())
            .collect(),
        object_scale: skin.object_scale.chunks(count).map(|f| f[o]).collect(),
        bones: skin.bones[rows.clone()]
            .iter()
            .zip(&skin.weights[rows.clone()])
            // An unused slot may name any bone.
            .map(|(b, w)| [0, 1, 2, 3].map(|j| if w[j] == 0 { 0 } else { b[j] - bone as u16 }))
            .collect(),
        weights: skin.weights[rows].to_vec(),
        ..*skin
    });
    one.validate().expect("a valid clip");
    one
}

/// R-25: the clip of two objects moved, turned and scaled as one instance, against its
/// objects as separate clips at the same pose (§1.5, D-64).
#[test]
#[ignore = "gpu"]
fn gpu_r25_a_group_against_its_objects_at_the_same_pose() {
    let _layer = layer_messages(); // R-16, Q-105
    let group = clip();
    let mut renderer = HeadlessRenderer::new(QualityTier::conformance()).expect("an adapter");
    let mut load = |m: &Model| renderer.load(m, None).expect("it loads");
    let whole = load(&group);
    let parts = [0, 1].map(|o| load(&alone(&group, o)));
    let pose = cull_support::test_pose();
    let middle = pose.rotation * (group.bounds().center() * pose.scale) + pose.translation;
    let eye = middle + Vec3::new(1.0, 0.5, 3.0) * group.bounds().size().max_element();
    let camera = look_at(eye, middle, 160.0, UVec2::new(96, 72), [48.0, 36.0]);
    let mut items = Vec::new();
    let mut touching = 0;
    for frame in [0.0, 2.5, 4.0, 8.0] {
        let tau = group.time.tau0 + frame / 8.0;
        let mut image = |instances: &[(ModelId, Pose)]| {
            renderer
                .render(instances, &camera, tau, [0.2, 0.3, 0.4])
                .expect("a render")
        };
        let ours = image(&[(whole, pose)]);
        let separate = image(&parts.map(|id| (id, pose)));
        let [walker, ball] = parts.map(|id| image(&[(id, pose)]).alpha);
        touching += walker
            .iter()
            .zip(&ball)
            .filter(|(a, b)| **a > 0.1 && **b > 0.1)
            .count();
        items.push((format!("frame {frame}"), ours, separate));
    }
    assert!(touching > 10, "the objects share {touching} pixels");
    check_items("R-25", &items, true);
}

/// §1.4 stage 6: a clip's time-center and speed colormaps show the DC color, and its
/// centers lie at E19's positions; E17: the trim tests those positions, in both modes.
#[test]
#[ignore = "gpu"]
fn gpu_a_clips_centers_colormaps_and_trim() {
    let _layer = layer_messages(); // R-16, Q-105
    let dev = gpu_context();
    let clip = clip();
    let model = upload(&dev, &clip, &QualityTier::conformance());
    // Depth-tested, so that the nearest disc shows whatever order they are drawn in.
    let run = Run {
        resolve: None,
        depth: true,
    };
    let cam = probe_camera();
    let centers = |colormap| RenderMode::Centers {
        pixel_radius: 3.0,
        colormap,
    };
    let tau = 2.2;
    let layer = |mode| {
        let draw = cull_support::draw(&model, Pose::IDENTITY, tau, mode);
        render(&dev, &[draw], &cam, &run).layer
    };
    let dc = layer(centers(Colormap::Dc));
    assert!(dc.iter().any(|p| p[3] > 0.0));
    assert!(
        layer(centers(Colormap::TimeCenter)) == dc,
        "the time center"
    );
    assert!(layer(centers(Colormap::Speed)) == dc, "the speed");
    assert!(layer(centers(Colormap::Opacity)) != dc, "the opacity");

    // The rows on the left of the clip's middle at τ, counted on the CPU.
    let skin = clip.skin.as_ref().expect("a clip");
    let bones = bones_at(skin, clip.time.tau0, tau);
    let moved: Vec<Vec3> = (0..clip.len())
        .map(|i| skinned(skin, i, clip.position[i].into(), Quat::IDENTITY, &bones).0)
        .collect();
    let middle = moved.iter().map(|p| p.x).sum::<f32>() / moved.len() as f32;
    let trim = Trim {
        mode: TrimMode::Box,
        box_min: Vec3::splat(-100.0),
        box_max: Vec3::new(middle, 100.0, 100.0),
        ..Trim::default()
    };
    let drawn = |i: &usize| clip.opacity[*i] > clip.conventions.alpha_skip;
    let active = (0..clip.len()).filter(drawn).count();
    let inside = (0..clip.len())
        .filter(drawn)
        .filter(|&i| moved[i].x <= middle)
        .count();
    assert!(
        (50..active - 50).contains(&inside),
        "{inside} of {active} rows inside"
    );
    // A camera that sees all of them.
    let center = clip.bounds().center();
    let cam = look_at(
        center + Vec3::Z * 8.0,
        center,
        60.0,
        UVec2::new(96, 72),
        [48.0, 36.0],
    );
    let tier = QualityTier::conformance();
    let passes = passes(&dev, &tier);
    let frame = FrameBuffers::new(&dev, &tier, 400);
    for mode in [RenderMode::Splats, centers(Colormap::Dc)] {
        let draw = ModelDraw {
            trim,
            ..cull_support::draw(&model, Pose::IDENTITY, tau, mode)
        };
        let got = prepare(
            &dev,
            &passes,
            &frame,
            &[draw],
            &sort_pose(&cam),
            &[view(cam)],
        );
        let visible = got.visible_splats + got.visible_centers;
        assert_eq!(
            (got.active_rows as usize, visible as usize),
            (active, inside),
            "{mode:?}"
        );
    }
    assert_eq!(dev.take_validation_messages(), Vec::<String>::new());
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
    assert!(
        a != frame(&[draw(&model, -1.0, t1)]),
        "one pose at two times"
    );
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
