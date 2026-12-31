// SPDX-License-Identifier: Apache-2.0

//! U-23's skinned clip, and E17's trimmed boxes of one (`cpu` lane; §1.2 load options,
//! §1.12 Memory, E10, E17, E19, D-13, Q-22, Q-478): the committed clip packed, and a
//! hand-worked clip of one turning bone.

use std::f32::consts::FRAC_1_SQRT_2;
use std::fs;

use ftgsxr_core::{
    Aabb, ClipObject, GpuArrays, GpuLayoutOptions, HalfFields, Model, ModelKind, RenderConventions,
    Skin, TimeSpan, Trim, TrimMode, Vec3, binding_row_cap, memory_estimate, pack_for_gpu,
    read_clip, reduce_to_budget, trimmed_bounds,
};
use ftgsxr_testkit::fixtures_dir;

const HALF: HalfFields = HalfFields {
    velocity: true,
    scale: true,
    rotation: true,
    opacity: true,
    sh: true,
};

fn clip() -> Model {
    read_clip(&fs::read(fixtures_dir().join("clip/two.safetensors")).unwrap()).unwrap()
}

fn options(half: HalfFields) -> GpuLayoutOptions {
    GpuLayoutOptions { half, sh_cap: None }
}

/// The bytes the arrays take on the GPU.
fn packed_bytes(a: &GpuArrays) -> usize {
    let floats = a.position.len() + a.time_center.len() + a.duration.len();
    let words = a.skin.as_ref().map_or(0, Vec::len);
    4 * (floats + words)
        + a.velocity.len()
        + a.scale.len()
        + a.rotation.len()
        + a.opacity.len()
        + a.sh.len()
}

/// Row `k`'s bones and weights, unpacked from Q-22's description of the words.
fn row_skin(a: &GpuArrays, k: usize) -> ([u16; 4], [u8; 4]) {
    let words = &a.skin.as_ref().unwrap()[3 * k..3 * k + 3];
    let bone = |j: usize| (words[j / 2] >> (16 * (j % 2)) & 0xffff) as u16;
    let weight = |j: usize| (words[2] >> (8 * j) & 0xff) as u8;
    (std::array::from_fn(bone), std::array::from_fn(weight))
}

#[test]
fn u23_a_clips_rows_are_packed_with_their_bones() {
    let m = clip();
    let skin = m.skin.as_ref().unwrap();
    // Backwards, and without the first ten rows: an order no index gives.
    let order: Vec<u32> = (10..m.len() as u32).rev().collect();
    let a = pack_for_gpu(&m, &order, &options(HalfFields::default()));
    assert_eq!((a.n as usize, a.sh_degree), (m.len() - 10, 0));
    assert_eq!((a.tau0, a.tau1, a.single), (1.5, 2.5, false));
    assert!(a.time_center.is_empty() && a.duration.is_empty() && a.velocity.is_empty());
    for (k, &row) in order.iter().enumerate() {
        let row = row as usize;
        assert_eq!(a.position[3 * k..3 * k + 3], m.position[row]);
        assert_eq!(row_skin(&a, k), (skin.bones[row], skin.weights[row]));
    }
    // The motion is the file's; the rows' bones are held once (Q-478).
    let motion = a.motion.unwrap();
    assert!(motion.bones.is_empty() && motion.weights.is_empty());
    let expected = Skin {
        bones: vec![],
        weights: vec![],
        ..skin.clone()
    };
    assert_eq!(motion, expected);
}

#[test]
fn u23_another_model_has_no_skin() {
    let (m, _) = ftgsxr_testkit::probe("P5");
    let order: Vec<u32> = (0..m.len() as u32).collect();
    let a = pack_for_gpu(&m, &order, &options(HALF));
    assert_eq!((a.skin, a.motion), (None, None));
}

#[test]
fn u23_a_clips_static_bytes() {
    let m = clip();
    let order: Vec<u32> = (0..m.len() as u32).collect();
    // §1.12: 68 bytes per primitive in float32 storage and 46 in half precision.
    for (half, per) in [(HalfFields::default(), 68), (HALF, 46)] {
        let opts = options(half);
        let estimate = memory_estimate(400, 0, &opts, false, true);
        assert_eq!(estimate.static_bytes, 400 * per);
        assert_eq!(
            packed_bytes(&pack_for_gpu(&m, &order, &opts)) as u64,
            400 * per
        );
        // The frame buffers are any model's.
        let other = memory_estimate(400, 0, &opts, false, false);
        assert_eq!(estimate.per_capacity_bytes, other.per_capacity_bytes);
        assert_eq!(estimate.layer_bytes_per_pixel, other.layer_bytes_per_pixel);
        // The cap that every field's binding fits also fits the 12 bytes of bones and weights.
        assert!(binding_row_cap(0, &opts, 1 << 27, 1 << 28) * 12 <= 1 << 27);
    }
}

#[test]
fn u23_reduced_rows_keep_their_own_bones() {
    let m = clip();
    let skin = m.skin.as_ref().unwrap();
    let rows = reduce_to_budget(&m, 37);
    assert_eq!(rows.len(), 37);
    let a = pack_for_gpu(&m, &rows, &options(HALF));
    for (k, &row) in rows.iter().enumerate() {
        let row = row as usize;
        assert_eq!(row_skin(&a, k), (skin.bones[row], skin.weights[row]));
    }
    assert_eq!(a.motion.unwrap().objects, skin.objects);
}

/// One bone at the origin that turns by a quarter about z per frame, over three frames, and
/// whose object is twice as large at the middle one; its row rests at (1, 0, 0) with scale
/// 0.01. A second row, of opacity below α_skip, rests at (9, 0, 0). So the first is at
/// (1, 0, 0), (0, 2, 0) and (−1, 0, 0), with margins 0.03, 0.06 and 0.03.
fn turning() -> Model {
    let whole = Aabb {
        min: Vec3::NEG_ONE,
        max: Vec3::ONE,
    };
    let c = (FRAC_1_SQRT_2 * 32767.0).round() as i16;
    Model {
        position: vec![[1.0, 0.0, 0.0], [9.0, 0.0, 0.0]],
        time_center: vec![0.0; 2],
        duration: vec![1.0; 2],
        velocity: vec![[0.0; 3]; 2],
        scale: vec![[0.004, 0.01, 0.002]; 2],
        rotation: vec![[1.0, 0.0, 0.0, 0.0]; 2],
        opacity: vec![0.5, 1e-7],
        sh: vec![0.0; 6],
        sh_degree: 0,
        time: TimeSpan {
            tau0: 0.0,
            tau1: 1.0,
            time_unit: "s".to_owned(),
        },
        conventions: RenderConventions::default(),
        producer: String::new(),
        identity: [0; 32],
        kind: ModelKind::Clip {
            frame_rate: 2.0,
            frames: 3,
        },
        skin: Some(Skin {
            objects: vec![ClipObject {
                name: "one".to_owned(),
                gaussians: 2,
                bones: 1,
            }],
            bones: vec![[0; 4]; 2],
            weights: vec![[255, 0, 0, 0]; 2],
            center: vec![[0.0; 3]],
            position: vec![[0; 3]; 3],
            rotation: vec![[32767, 0, 0, 0], [c, 0, 0, c], [0, 0, 0, 32767]],
            object_scale: vec![1.0, 2.0, 1.0],
            position_bounds: [[0.0, 1.0]; 3],
            model_bounds: whole,
            content_bounds: whole,
            frame_rate: 2.0,
            frames: 3,
        }),
    }
}

fn trimmed(trim: &Trim) -> Option<(Aabb, Aabb)> {
    let a = pack_for_gpu(&turning(), &[1, 0], &options(HalfFields::default()));
    trimmed_bounds(&a, 1.0 / 255.0, trim)
}

fn boxed(min: [f32; 3], max: [f32; 3]) -> Trim {
    Trim {
        mode: TrimMode::Box,
        box_min: Vec3::from_array(min),
        box_max: Vec3::from_array(max),
        ..Trim::default()
    }
}

#[track_caller]
fn assert_box(b: Aabb, min: [f32; 3], max: [f32; 3]) {
    let far = (b.min - Vec3::from_array(min))
        .abs()
        .max((b.max - Vec3::from_array(max)).abs());
    assert!(far.max_element() <= 1e-6, "{b:?} ≠ {min:?} – {max:?}");
}

#[test]
fn u40_a_turning_bones_positions_inside_the_trim() {
    // Everything: the counted row at its three frames.
    let (whole, content) = trimmed(&boxed([-10.0; 3], [10.0; 3])).unwrap();
    assert_box(whole, [-1.03, -0.03, -0.06], [1.03, 2.06, 0.06]);
    assert_box(content, [-1.0, 0.0, 0.0], [1.0, 2.0, 0.0]);
    // x ≥ −0.5 leaves the first two frames.
    let (whole, content) = trimmed(&boxed([-0.5, -10.0, -10.0], [10.0; 3])).unwrap();
    assert_box(whole, [-0.06, -0.03, -0.06], [1.03, 2.06, 0.06]);
    assert_box(content, [0.0, 0.0, 0.0], [1.0, 2.0, 0.0]);
    // A sphere around the middle frame's position leaves one point: B_c is B_m.
    let sphere = Trim {
        mode: TrimMode::Sphere,
        center: Vec3::new(0.0, 2.0, 0.0),
        radius: 0.5,
        ..Trim::default()
    };
    let (whole, content) = trimmed(&sphere).unwrap();
    assert_box(whole, [-0.06, 1.94, -0.06], [0.06, 2.06, 0.06]);
    assert_eq!(content, whole);
}

#[test]
fn u40_a_clip_trimmed_away_or_not_trimmed() {
    // Between two frames' positions, where E17 looks at no frame.
    let gap = boxed([0.6, 0.8, -0.1], [0.9, 1.2, 0.1]);
    assert_eq!(trimmed(&gap), None);
    assert_eq!(trimmed(&Trim::default()), None);
}

/// With no row above α_skip, every row counts (E10).
#[test]
fn u40_a_clip_whose_rows_are_all_faint() {
    let mut m = turning();
    m.opacity[0] = 1e-7;
    let a = pack_for_gpu(&m, &[0, 1], &options(HalfFields::default()));
    let trim = boxed([-20.0; 3], [20.0; 3]);
    let (whole, _) = trimmed_bounds(&a, 1.0 / 255.0, &trim).unwrap();
    assert_box(whole, [-9.03, -0.03, -0.06], [9.03, 18.06, 0.06]);
}
