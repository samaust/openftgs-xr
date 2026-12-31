// SPDX-License-Identifier: Apache-2.0

//! E19: a skinned clip's bones at a time, and a primitive moved by them (§2.1
//! `ftgsxr_core::skin`; D-59, D-65).

use glam::{DQuat, DVec3, Quat, Vec3};

use crate::types::skin::ROTATION_ONE;
use crate::types::{BonePose, Skin};

/// The norm under which a blended quaternion gives no rotation (E19).
const MIN_BLEND: f64 = 1e-6;

/// The bones at time `tau` of a clip whose first frame is at `tau0` (E19): B poses, each
/// interpolated between the two frames around `tau`, rotations by the shorter way, with
/// its object's size factor. A time outside the frames gives the first or the last one.
///
/// Computed in float64 and rounded once.
///
/// # Panics
///
/// When the skin breaks §1.2's reader rules (`Model::validate`): fewer than two frames,
/// or arrays shorter than its counts say.
pub fn bones_at(skin: &Skin, tau0: f64, tau: f64) -> Vec<BonePose> {
    let last = (skin.frames - 1) as usize;
    // max, then min: a NaN τ gives the first frame.
    let x = ((tau - tau0) * skin.frame_rate).max(0.0).min(last as f64);
    let k = (x.floor() as usize).min(last - 1);
    let f = x - k as f64;
    let lerp = |a: f64, b: f64| (1.0 - f) * a + f * b;
    let (b, o) = (skin.center.len(), skin.objects.len());
    let owners = skin
        .objects
        .iter()
        .enumerate()
        .flat_map(|(i, object)| std::iter::repeat_n(i, object.bones as usize));
    owners
        .take(b)
        .enumerate()
        .map(|(j, owner)| {
            let position = |k: usize| bone_position(skin, k * b + j);
            let rotation = |k: usize| stored_rotation(skin.rotation[k * b + j]);
            let factor = |k: usize| f64::from(skin.object_scale[k * o + owner]);
            let (r0, r1) = (rotation(k), rotation(k + 1));
            BonePose {
                rotation: (r0 * (1.0 - f) + aligned(r0, r1) * f).normalize().as_quat(),
                position: position(k).lerp(position(k + 1), f).as_vec3(),
                scale: lerp(factor(k), factor(k + 1)) as f32,
            }
        })
        .collect()
}

/// Row `row`'s position μx(τ) and rotation q(τ) under `bones` = `bones_at(…, τ)` (E19),
/// from its rest position and rotation. Its scale(τ) is its rest scale times the size
/// factor `scale` of any of its bones.
///
/// # Panics
///
/// When `row` is not one of the skin's, or names a bone `bones` doesn't hold.
pub fn skinned(
    skin: &Skin,
    row: usize,
    rest: Vec3,
    rotation: Quat,
    bones: &[BonePose],
) -> (Vec3, Quat) {
    let own = skin.bones[row].map(|j| &bones[usize::from(j)]);
    let weight = skin.weights[row].map(|w| f64::from(w) / 255.0);
    let first = own[0].rotation.as_dquat();
    let mut position = DVec3::ZERO;
    let mut turn = DQuat::from_xyzw(0.0, 0.0, 0.0, 0.0);
    for ((bone, w), j) in own.iter().zip(weight).zip(skin.bones[row]) {
        let r = bone.rotation.as_dquat();
        let center = Vec3::from_array(skin.center[usize::from(j)]).as_dvec3();
        position += (r * (rest.as_dvec3() - center) + bone.position.as_dvec3()) * w;
        turn += aligned(first, r) * w;
    }
    let turn = if turn.length() < MIN_BLEND {
        first
    } else {
        turn.normalize()
    };
    (
        (position * f64::from(own[0].scale)).as_vec3(),
        (turn * rotation.as_dquat()).normalize().as_quat(),
    )
}

/// `q`, or −q when it lies on the other side of `to`: E19's sgn(to · q) q, sgn(0) = 1.
fn aligned(to: DQuat, q: DQuat) -> DQuat {
    if to.dot(q) < 0.0 { -q } else { q }
}

/// A stored `bone_rotation` (w, x, y, z) as a quaternion, not normalized (§1.2).
fn stored_rotation(q: [i16; 4]) -> DQuat {
    let [w, x, y, z] = q.map(|c| f64::from(c) / ROTATION_ONE);
    DQuat::from_xyzw(x, y, z, w)
}

/// Entry `i` of `bone_position`, over the file's bounds (§1.2).
fn bone_position(skin: &Skin, i: usize) -> DVec3 {
    let k = skin.position[i];
    DVec3::from_array(std::array::from_fn(|a| {
        let [lo, hi] = skin.position_bounds[a].map(f64::from);
        lo + (hi - lo) * f64::from(k[a]) / 65535.0
    }))
}
