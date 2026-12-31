// SPDX-License-Identifier: Apache-2.0

//! E19: a skinned clip's bones at a time, a primitive moved by them, and the clip's boxes
//! (§2.1 `ftgsxr_core::skin`; D-59, D-65).

use glam::{DAffine3, DQuat, DVec3, Quat, Vec3};
use rayon::prelude::*;

use crate::types::model::percentile_box;
use crate::types::skin::{ROTATION_ONE, U16_MAX};
use crate::types::{Aabb, BonePose, Skin, Trim};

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
    bones_at_frame(skin, (tau - tau0) * skin.frame_rate)
}

/// `bones_at` at E19's frame position `x`, clamped here to the clip's frames.
fn bones_at_frame(skin: &Skin, x: f64) -> Vec<BonePose> {
    let last = (skin.frames - 1) as usize;
    // max, then min: a NaN gives the first frame.
    let x = x.max(0.0).min(last as f64);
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

/// The most frames a clip's boxes look at (E10 as E19 reads it).
const BOX_FRAMES: u32 = 64;

/// What a clip's boxes take of one row, at rest.
pub(crate) struct BoxRow {
    pub(crate) position: Vec3,
    /// Its own largest scale.
    pub(crate) scale: f32,
    pub(crate) opacity: f32,
    pub(crate) bones: [u16; 4],
    pub(crate) weights: [u8; 4],
}

/// A clip's boxes (B_m, B_c) in model space, E10 as E19 reads it: the positions, at up to
/// 64 evenly spaced frames, of the rows with opacity above `alpha_skip` (of every row when
/// there is none) that lie inside `trim` (E17; every position when it is off). B_m keeps
/// each position's margin of 3 times the row's largest scale(τ); B_c is the percentile box
/// over all those positions, or B_m when its longest side is 0. `None` when no position is
/// left. The skin's own rows are not read: `row` gives them, `n` of them.
// Q-485
pub(crate) fn clip_boxes(
    skin: &Skin,
    alpha_skip: f32,
    trim: &Trim,
    n: usize,
    row: impl Fn(usize) -> BoxRow + Sync,
) -> Option<(Aabb, Aabb)> {
    let counted: Vec<usize> = (0..n).filter(|&i| row(i).opacity > alpha_skip).collect();
    let rows = if counted.is_empty() {
        (0..n).collect()
    } else {
        counted
    };
    // Each bone's map from rest to one frame, its object's size factor included.
    let frames: Vec<Vec<DAffine3>> = box_frames(skin.frames)
        .map(|k| {
            let bones = bones_at_frame(skin, f64::from(k));
            bones
                .iter()
                .zip(&skin.center)
                .map(|(b, c)| {
                    let (s, r) = (f64::from(b.scale), b.rotation.as_dquat());
                    let center = Vec3::from_array(*c).as_dvec3();
                    let offset = (b.position.as_dvec3() - r * center) * s;
                    DAffine3::from_scale_rotation_translation(DVec3::splat(s), r, offset)
                })
                .collect()
        })
        .collect();
    let kept: Vec<(Vec3, f32)> = rows
        .par_iter()
        .flat_map_iter(|&i| {
            let r = row(i);
            frames.iter().filter_map(move |maps| {
                let mut p = DVec3::ZERO;
                for (&j, &w) in r.bones.iter().zip(&r.weights) {
                    p += maps[usize::from(j)].transform_point3(r.position.as_dvec3())
                        * (f64::from(w) / 255.0);
                }
                let p = p.as_vec3();
                let size = maps[usize::from(r.bones[0])].matrix3.x_axis.length() as f32;
                trim.contains(p).then_some((p, 3.0 * size * r.scale))
            })
        })
        .collect();
    if kept.is_empty() {
        return None;
    }
    let (min, max) = kept.iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(lo, hi), &(p, margin)| (lo.min(p - margin), hi.max(p + margin)),
    );
    let whole = Aabb { min, max };
    let points: Vec<Vec3> = kept.into_iter().map(|(p, _)| p).collect();
    let content = percentile_box(&points)
        .filter(|b| b.size().max_element() > 0.0)
        .unwrap_or(whole);
    Some((whole, content))
}

/// The frames a clip's boxes look at: every one, or 64 evenly spaced over a longer clip,
/// each to the nearest frame, the first and the last included.
// Q-485
fn box_frames(frames: u32) -> impl Iterator<Item = u32> {
    let count = frames.min(BOX_FRAMES);
    let (last, steps) = (u64::from(frames - 1), u64::from(count - 1));
    (0..count).map(move |i| ((u64::from(i) * last + steps / 2) / steps) as u32)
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
        lo + (hi - lo) * f64::from(k[a]) / U16_MAX
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_frames_are_even_and_hold_both_ends() {
        assert_eq!(box_frames(2).collect::<Vec<_>>(), [0, 1]);
        assert_eq!(
            box_frames(64).collect::<Vec<_>>(),
            (0..64).collect::<Vec<_>>()
        );
        let many: Vec<u32> = box_frames(1000).collect();
        assert_eq!((many.len(), many[0], many[63]), (64, 0, 999));
        assert!(many.windows(2).all(|w| (15..=16).contains(&(w[1] - w[0]))));
    }
}
