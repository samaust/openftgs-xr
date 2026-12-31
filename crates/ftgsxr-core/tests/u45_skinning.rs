// SPDX-License-Identifier: Apache-2.0

//! U-45 (E19, D-59, D-65, `cpu` lane): `bones_at` and `skinned` against closed forms: one
//! bone turning, two bones blended, an object that grows, times between and outside frames,
//! opposite quaternion signs. Every model here is about 1 unit large, so the row's 10⁻⁵ of
//! the model's size is 10⁻⁵.

use std::f32::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, PI};

use ftgsxr_core::{
    Aabb, BonePose, ClipObject, Quat, Skin, Vec3, bones_at, open_model, quat_from_wxyz, skinned,
};
use ftgsxr_testkit::{fixtures_dir, probe};

const TOL: f32 = 1e-5;
/// The stored value of a component of 1.
const ONE: i16 = 32767;
/// The bone positions' bounds: k over \[−1, 1\], so 0 stands for −1 and 65535 for 1.
const BOUNDS: [[f32; 2]; 3] = [[-1.0, 1.0]; 3];
const STILL: [i16; 4] = [ONE, 0, 0, 0];

/// A quarter turn about z, stored.
fn quarter_z() -> [i16; 4] {
    let c = (FRAC_1_SQRT_2 * f32::from(ONE)).round() as i16;
    [c, 0, 0, c]
}

/// One frame: each bone's stored position and rotation, and the object's size factor.
type Frame<'a> = (&'a [[u16; 3]], &'a [[i16; 4]], f32);

/// A skin of one object: `rows` as (bones, weights), `centers` and `frames`, at 10
/// frames per second.
fn skin(rows: &[([u16; 4], [u8; 4])], centers: &[[f32; 3]], frames: &[Frame]) -> Skin {
    let whole = Aabb {
        min: Vec3::NEG_ONE,
        max: Vec3::ONE,
    };
    Skin {
        objects: vec![ClipObject {
            name: "one".to_owned(),
            gaussians: rows.len() as u32,
            bones: centers.len() as u32,
        }],
        bones: rows.iter().map(|r| r.0).collect(),
        weights: rows.iter().map(|r| r.1).collect(),
        center: centers.to_vec(),
        position: frames.iter().flat_map(|f| f.0.to_vec()).collect(),
        rotation: frames.iter().flat_map(|f| f.1.to_vec()).collect(),
        object_scale: frames.iter().map(|f| f.2).collect(),
        position_bounds: BOUNDS,
        model_bounds: whole,
        content_bounds: whole,
        frame_rate: 10.0,
        frames: frames.len() as u32,
    }
}

#[track_caller]
fn assert_vec(a: Vec3, b: Vec3) {
    assert!((a - b).abs().max_element() <= TOL, "{a} ≠ {b}");
}

/// The same rotation, either sign.
#[track_caller]
fn assert_turn(a: Quat, b: Quat) {
    assert!((a.length() - 1.0).abs() <= TOL, "norm of {a}");
    let b = if a.dot(b) < 0.0 { -b } else { b };
    let apart = (a - b).to_array();
    assert!(apart.iter().all(|x| x.abs() <= TOL), "{a} ≠ {b}");
}

/// Row 0 at τ, from τ₀ = 3.
fn at(s: &Skin, tau: f64, rest: Vec3, q: Quat) -> (Vec3, Quat, Vec<BonePose>) {
    let bones = bones_at(s, 3.0, tau);
    let (p, r) = skinned(s, 0, rest, q, &bones);
    (p, r, bones)
}

/// One bone centered at (1, 0, 0) that goes to the frame corner (1, 1, −1) while it turns
/// by 90° about z: the primitive at (1.5, 0, 0) is carried from the bone's right side to
/// its upper side, and its own rotation follows.
#[test]
fn u45_one_bone_turning() {
    let s = skin(
        &[([0; 4], [255, 0, 0, 0])],
        &[[1.0, 0.0, 0.0]],
        &[
            (&[[65535, 0, 0]], &[STILL], 1.0),
            (&[[65535, 65535, 0]], &[quarter_z()], 1.0),
        ],
    );
    let rest = Vec3::new(1.5, 0.0, 0.0);
    let q = Quat::from_rotation_x(0.7);
    let (p, r, bones) = at(&s, 3.0, rest, q);
    assert_eq!(bones.len(), 1);
    assert_vec(p, Vec3::new(1.5, -1.0, -1.0));
    assert_turn(r, q);
    let (p, r, bones) = at(&s, 3.1, rest, q);
    assert_vec(bones[0].position, Vec3::new(1.0, 1.0, -1.0));
    assert_turn(bones[0].rotation, Quat::from_rotation_z(FRAC_PI_2));
    assert_vec(p, Vec3::new(1.0, 1.5, -1.0));
    assert_turn(r, Quat::from_rotation_z(FRAC_PI_2) * q);
    // Halfway the blend of the two quaternions is, by symmetry, the 45° turn.
    let (p, r, _) = at(&s, 3.05, rest, q);
    let h = 0.5 * FRAC_1_SQRT_2;
    assert_vec(p, Vec3::new(1.0 + h, h, -1.0));
    assert_turn(r, Quat::from_rotation_z(FRAC_PI_4) * q);
}

/// A quarter of the way the normalized blend lies at the angle whose half has the tangent
/// f sin 45° / (1 − f + f cos 45°), not at a quarter of the turn.
#[test]
fn u45_between_frames_the_rotation_is_the_normalized_blend() {
    let s = skin(
        &[([0; 4], [255, 0, 0, 0])],
        &[[0.0; 3]],
        &[
            (&[[0, 0, 0]], &[STILL], 1.0),
            (&[[65535, 0, 0]], &[quarter_z()], 1.0),
        ],
    );
    let (_, r, bones) = at(&s, 3.025, Vec3::ZERO, Quat::IDENTITY);
    // atan(0.25 · 0.70710678 / (0.75 + 0.25 · 0.70710678)) = 0.188_479_51
    assert_turn(r, Quat::from_rotation_z(2.0 * 0.188_479_51));
    assert_vec(bones[0].position, Vec3::new(-0.5, -1.0, -1.0));
}

/// Two bones of weights 153/255 = 0.6 and 102/255 = 0.4, one still and one a quarter turn
/// about z: the positions blend linearly, the rotations as normalized quaternions.
#[test]
fn u45_two_bones_blended() {
    let frame: (&[[u16; 3]], &[[i16; 4]], f32) =
        (&[[65535, 0, 0], [0, 65535, 0]], &[STILL, quarter_z()], 1.0);
    let s = skin(
        &[([0, 1, 0, 0], [153, 102, 0, 0])],
        &[[1.0, -1.0, -1.0], [0.0, 0.0, -1.0]],
        &[frame, frame],
    );
    let (p, r, _) = at(&s, 3.0, Vec3::new(1.0, 0.0, -1.0), Quat::IDENTITY);
    // Bone 0: (0, 1, 0) + (1, −1, −1) = (1, 0, −1). Bone 1: R(1, 0, 0) + (−1, 1, −1) =
    // (0, 1, 0) + (−1, 1, −1) = (−1, 2, −1).
    assert_vec(p, Vec3::new(0.6 - 0.4, 0.8, -1.0));
    // atan(0.4 · 0.70710678 / (0.6 + 0.4 · 0.70710678)) = 0.310_045_1
    assert_turn(r, Quat::from_rotation_z(2.0 * 0.310_045_1));
}

/// An object that grows from 1 to 1.5 about the model's origin, not about its bone; the
/// factor is interpolated and given with the bone, for the primitive's scale.
#[test]
fn u45_an_object_that_grows() {
    let s = skin(
        &[([0; 4], [255, 0, 0, 0])],
        &[[0.5, 0.0, 0.0]],
        &[
            (&[[65535, 65535, 65535]], &[STILL], 1.0),
            (&[[65535, 65535, 65535]], &[STILL], 1.5),
        ],
    );
    let rest = Vec3::new(0.25, 0.0, 0.0); // 0.25 left of the center, so at (0.75, 1, 1)
    for (tau, grown) in [(3.0, 1.0), (3.05, 1.25), (3.1, 1.5)] {
        let (p, _, bones) = at(&s, tau, rest, Quat::IDENTITY);
        assert!((bones[0].scale - grown).abs() <= TOL);
        assert_vec(p, Vec3::new(0.75, 1.0, 1.0) * grown);
    }
}

/// Two objects keep their own size factors: each bone carries its object's.
#[test]
fn u45_each_bone_has_its_own_objects_factor() {
    let mut s = skin(
        &[([0; 4], [255, 0, 0, 0]), ([1, 2, 1, 1], [100, 155, 0, 0])],
        &[[0.0; 3]; 3],
        &[
            (&[[65535; 3]; 3], &[STILL; 3], 1.0),
            (&[[65535; 3]; 3], &[STILL; 3], 1.0),
        ],
    );
    let object = |name: &str, bones| ClipObject {
        name: name.to_owned(),
        gaussians: 1,
        bones,
    };
    s.objects = vec![object("a", 1), object("b", 2)];
    s.object_scale = vec![1.0, 2.0, 3.0, 4.0];
    let bones = bones_at(&s, 0.0, 0.05);
    let scales: Vec<f32> = bones.iter().map(|b| b.scale).collect();
    assert_eq!(scales.len(), 3);
    for (found, expected) in scales.iter().zip([2.0, 3.0, 3.0]) {
        assert!((found - expected).abs() <= TOL, "{scales:?}");
    }
    let (p, _) = skinned(&s, 1, Vec3::ZERO, Quat::IDENTITY, &bones);
    assert_vec(p, Vec3::splat(3.0));
}

/// Three frames: a time in the second interval uses its own two frames, and a time before
/// τ₀ or after τ₁ gives the first or last frame.
#[test]
fn u45_times_outside_the_frames_are_clamped() {
    let s = skin(
        &[([0; 4], [255, 0, 0, 0])],
        &[[0.0; 3]],
        &[
            (&[[0, 0, 0]], &[STILL], 1.0),
            (&[[65535, 0, 0]], &[STILL], 1.0),
            (&[[65535, 65535, 0]], &[STILL], 1.0),
        ],
    );
    let x = |tau: f64| at(&s, tau, Vec3::ZERO, Quat::IDENTITY).0;
    assert_vec(x(3.175), Vec3::new(1.0, 0.5, -1.0));
    let first = Vec3::NEG_ONE;
    let last = Vec3::new(1.0, 1.0, -1.0);
    for tau in [-1e9, 2.9, 3.0] {
        assert_vec(x(tau), first);
    }
    for tau in [3.2, 3.3, 1e9] {
        assert_vec(x(tau), last);
    }
}

/// q and −q are one rotation: a bone whose stored sign flips between two frames, and a row
/// whose two bones have opposite signs, move as if the signs agreed.
#[test]
fn u45_opposite_quaternion_signs() {
    let negated = |q: [i16; 4]| q.map(|c| -c);
    let q = Quat::from_rotation_y(0.3);
    let rest = Vec3::new(0.5, 0.0, 0.0);
    let frames = |second: [i16; 4]| {
        skin(
            &[([0; 4], [255, 0, 0, 0])],
            &[[0.0; 3]],
            &[
                (&[[65535; 3]], &[STILL], 1.0),
                (&[[65535; 3]], &[second], 1.0),
            ],
        )
    };
    let (p, r, _) = at(&frames(negated(quarter_z())), 3.05, rest, q);
    let h = 0.5 * FRAC_1_SQRT_2;
    assert_vec(p, Vec3::new(1.0 + h, 1.0 + h, 1.0));
    assert_turn(r, Quat::from_rotation_z(FRAC_PI_4) * q);

    let frame: (&[[u16; 3]], &[[i16; 4]], f32) =
        (&[[65535; 3]; 2], &[STILL, negated(quarter_z())], 1.0);
    let s = skin(
        &[([0, 1, 0, 0], [153, 102, 0, 0])],
        &[[0.0; 3]; 2],
        &[frame, frame],
    );
    let (_, r, _) = at(&s, 3.0, rest, q);
    assert_turn(r, Quat::from_rotation_z(2.0 * 0.310_045_1) * q);
}

/// Three bones that weigh a third each, half turns about axes 120° apart, blend to no
/// quaternion at all; the first bone's rotation is used, though it weighs nothing.
#[test]
fn u45_a_blend_that_vanishes_takes_the_first_bone() {
    // 18817/10864 is √3 to 4 · 10⁻⁹, so the three unit quaternions sum to about 10⁻⁹.
    let (m, n) = (10864, 18817);
    let turns = [quarter_z(), [0, 2 * m, 0, 0], [0, -m, n, 0], [0, -m, -n, 0]];
    let frame: (&[[u16; 3]], &[[i16; 4]], f32) = (&[[65535; 3]; 4], &turns, 1.0);
    let s = skin(
        &[([0, 1, 2, 3], [0, 85, 85, 85])],
        &[[0.0; 3]; 4],
        &[frame, frame],
    );
    let q = Quat::from_rotation_x(PI / 5.0);
    let (_, r, _) = at(&s, 3.0, Vec3::ZERO, q);
    assert_turn(r, Quat::from_rotation_z(FRAC_PI_2) * q);
}

/// The committed clip at the times of R-23, between frames and past the last one too, against
/// the primitives `tools/fixtures/make_clip_renders.py` posed for openftgs from E19's text.
#[test]
fn u45_the_committed_clip_as_the_script_poses_it() {
    let clip = open_model(&fixtures_dir().join("clip/two.safetensors")).unwrap();
    let skin = clip.skin.as_ref().unwrap();
    let (posed, request) = probe("R23_clip");
    let n = clip.len();
    assert_eq!(posed.len(), n * request.items.len());
    for (k, item) in request.items.iter().enumerate() {
        let bones = bones_at(skin, clip.time.tau0, item.timestamp);
        for row in 0..n {
            let there = k * n + row;
            assert_eq!(posed.time_center[there], item.timestamp);
            let rest = Vec3::from_array(clip.position[row]);
            let (p, q) = skinned(skin, row, rest, quat_from_wxyz(clip.rotation[row]), &bones);
            assert_vec(p, Vec3::from_array(posed.position[there]));
            assert_turn(q, quat_from_wxyz(posed.rotation[there]));
            let size = bones[usize::from(skin.bones[row][0])].scale;
            let scale = Vec3::from_array(clip.scale[row]) * size;
            assert_vec(scale, Vec3::from_array(posed.scale[there]));
        }
    }
}
