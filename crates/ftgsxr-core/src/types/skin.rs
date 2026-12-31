// SPDX-License-Identifier: Apache-2.0

//! A skinned clip's objects, bones and motion in memory (§1.2, E19; D-59, D-64, D-65).

use glam::{Quat, Vec3};

use super::{Aabb, CoreError};

/// The most objects a clip holds (§1.2).
pub(crate) const MAX_OBJECTS: usize = 64;
/// The most bones an object holds (§1.2).
pub(crate) const MAX_BONES: u32 = 256;
/// The integer a `bone_rotation` component of 1 is stored as (§1.2).
pub(crate) const ROTATION_ONE: f64 = 32767.0;
/// The largest 16-bit code of a position: an unsigned value k over [lo, hi] means
/// lo + (hi − lo)·k/65535 (§1.2).
pub(crate) const U16_MAX: f64 = 65535.0;

/// One separately animated part of a skinned clip (§1.2, D-64): its primitives and its
/// bones follow those of the objects before it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClipObject {
    /// The object's name, which the scene panel lists (§1.5).
    pub name: String,
    /// How many of the model's rows are the object's.
    pub gaussians: u32,
    /// How many of the clip's bones are the object's, 1 to 256.
    pub bones: u32,
}

/// A skinned clip's bones and motion (§1.2), as in the file: B bones and O objects over F
/// frames, moving the N rows of the `Model` that holds it by E19.
#[derive(Clone, Debug, PartialEq)]
pub struct Skin {
    /// \[O\] the objects, in the order of the rows and of the bones.
    pub objects: Vec<ClipObject>,
    /// \[N\] each row's four bones, counted over all objects.
    pub bones: Vec<[u16; 4]>,
    /// \[N\] the four weights times 255; they sum to 255.
    pub weights: Vec<[u8; 4]>,
    /// \[B\] each bone center's rest position, model units.
    pub center: Vec<[f32; 3]>,
    /// \[F · B\], frame by frame: the bone center's position, over `position_bounds`.
    pub position: Vec<[u16; 3]>,
    /// \[F · B\], frame by frame: the rotation from rest, (w, x, y, z) times 32767.
    pub rotation: Vec<[i16; 4]>,
    /// \[F · O\], frame by frame: each object's size factor, > 0 (D-65).
    pub object_scale: Vec<f32>,
    /// The file's `bone_position_bounds`, \[lo, hi\] per axis.
    pub position_bounds: [[f32; 2]; 3],
    /// The file's B_m (E10 as E19 reads it).
    pub model_bounds: Aabb,
    /// The file's B_c (E10 as E19 reads it).
    pub content_bounds: Aabb,
    /// Frames per second, > 0.
    pub frame_rate: f64,
    /// F ≥ 2.
    pub frames: u32,
}

/// One bone at one time (E19), as the GPU takes it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BonePose {
    /// r_b, the rotation from rest.
    pub rotation: Quat,
    /// t_b, the bone center's position, before the object's size factor.
    pub position: Vec3,
    /// s_o, the size factor of the bone's object.
    pub scale: f32,
}

impl Skin {
    /// §1.2's reader rules on a clip's arrays in memory, for a model of `n` rows: the
    /// lengths (E-FILE-SHAPE), then the frame rate, the bounds, the objects' counts, the
    /// centers, the bone indices, the weights, the bone rotations and the size factors
    /// (E-FILE-VALUE).
    pub(crate) fn validate(&self, n: usize) -> Result<(), CoreError> {
        let value = |text: String| Err(CoreError::Value(text));
        let (f, b, o) = (self.frames as usize, self.center.len(), self.objects.len());
        if self.frames < 2 {
            return Err(CoreError::Shape(format!(
                "bone_position has {f} frames, expected F ≥ 2"
            )));
        }
        let lengths = [
            ("bones", self.bones.len(), n),
            ("weights", self.weights.len(), n),
            ("bone_position", self.position.len(), f * b),
            ("bone_rotation", self.rotation.len(), f * b),
            ("object_scale", self.object_scale.len(), f * o),
        ];
        for (key, len, expected) in lengths {
            if len != expected {
                return Err(CoreError::Shape(format!(
                    "{key} has {len} rows, expected {expected}"
                )));
            }
        }
        if !(self.frame_rate.is_finite() && self.frame_rate > 0.0) {
            return value(format!("frame_rate = {}", self.frame_rate));
        }
        for (key, bounds) in [
            ("bone_position_bounds", self.position_bounds),
            ("model_bounds", pairs(&self.model_bounds)),
            ("content_bounds", pairs(&self.content_bounds)),
        ] {
            check_bounds(key, &bounds)?;
        }
        check_objects(&self.objects, n, b)?;
        if let Some(i) = self
            .center
            .iter()
            .position(|c| c.iter().any(|x| !x.is_finite()))
        {
            return value(format!("bone_center[{i}] = {:?}", self.center[i]));
        }
        let (mut row, mut bone) = (0usize, 0u32);
        for object in &self.objects {
            let end = row + object.gaussians as usize;
            let bones = bone..bone + object.bones;
            if let Some(i) = self.bones[row..end]
                .iter()
                .position(|r| r.iter().any(|&j| !bones.contains(&u32::from(j))))
            {
                return value(format!(
                    "bones[{}] = {:?} outside {:?}'s {} bones",
                    row + i,
                    self.bones[row + i],
                    object.name,
                    object.bones
                ));
            }
            (row, bone) = (end, bones.end);
        }
        if let Some(i) = self
            .weights
            .iter()
            .position(|w| w.iter().map(|&x| u32::from(x)).sum::<u32>() != 255)
        {
            return value(format!("weights[{i}] = {:?}", self.weights[i]));
        }
        if let Some(i) = self.rotation.iter().position(|q| {
            q.iter()
                .map(|&x| (f64::from(x) / ROTATION_ONE).powi(2))
                .sum::<f64>()
                .sqrt()
                <= 0.5
        }) {
            return value(format!("bone_rotation[{i}] = {:?}", self.rotation[i]));
        }
        if let Some(i) = self
            .object_scale
            .iter()
            .position(|&s| !(s.is_finite() && s > 0.0))
        {
            return value(format!("object_scale[{i}] = {}", self.object_scale[i]));
        }
        Ok(())
    }
}

/// The objects' rules (§1.2): 1 to 64 of them, 1 to 256 bones each, their counts adding up
/// to the `n` rows and `b` bones (E-FILE-VALUE).
pub(crate) fn check_objects(objects: &[ClipObject], n: usize, b: usize) -> Result<(), CoreError> {
    let value = |text: String| Err(CoreError::Value(text));
    if !(1..=MAX_OBJECTS).contains(&objects.len()) {
        return value(format!("objects: {} of them", objects.len()));
    }
    if let Some(o) = objects.iter().find(|o| !(1..=MAX_BONES).contains(&o.bones)) {
        return value(format!("objects: {:?} has {} bones", o.name, o.bones));
    }
    let sum = |count: fn(&ClipObject) -> u32| -> u64 {
        objects.iter().map(|o| u64::from(count(o))).sum()
    };
    for (key, found, expected) in [
        ("gaussians", sum(|o| o.gaussians), n),
        ("bones", sum(|o| o.bones), b),
    ] {
        if found != expected as u64 {
            return value(format!("objects: {found} {key} in all, not {expected},"));
        }
    }
    Ok(())
}

/// A box as a file's three \[lo, hi\] pairs (§1.2).
pub(crate) fn pairs(b: &Aabb) -> [[f32; 2]; 3] {
    std::array::from_fn(|a| [b.min[a], b.max[a]])
}

/// §1.2's rule on a clip's bounds: finite, lo ≤ hi on every axis (E-FILE-VALUE).
pub(crate) fn check_bounds(key: &str, bounds: &[[f32; 2]; 3]) -> Result<(), CoreError> {
    if bounds
        .iter()
        .all(|[lo, hi]| lo.is_finite() && hi.is_finite() && lo <= hi)
    {
        Ok(())
    } else {
        Err(CoreError::Value(format!("{key} = {bounds:?}")))
    }
}
