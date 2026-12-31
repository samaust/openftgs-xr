// SPDX-License-Identifier: Apache-2.0

//! PLY frames to a skinned clip (§1.7 Importing frames; D-61, D-65): one folder of frames
//! per object, checked, merged down when asked to, turned into bones and weights, and written
//! as an `ftgsxr-clip`.
//!
//! The frames are read one at a time, in three passes: the checks and the sample, the
//! weights, and the errors of the clip as written.

mod bones;
mod frames;
mod math;
mod merge;
mod neighbours;

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use bevy::math::{DQuat, DVec3};
use ftgsxr_core::{
    Aabb, BonePose, ClipObject, Model, ModelKind, Skin, TimeSpan, bones_at, quat_from_wxyz,
    read_safetensors, skinned, write_clip,
};

use self::bones::{Bones, Influence, SAMPLE, SEED, Weights};
use self::math::{Rng, par_map};
use self::merge::{Merge, merge, shares};
use crate::capture::write_atomic;
use crate::headless_error::{HeadlessError, core_input};

/// The most objects a clip holds, and the most bones an object does (§1.2), checked before
/// any frame is read; `ftgsxr-core`'s reader and writer hold every clip to the same.
const MAX_OBJECTS: usize = 64;
const MAX_BONES: u16 = 256;

/// One object of the clip to make (§1.7 `--object`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportObject {
    /// The object's name in the clip.
    pub name: String,
    /// Its folder of PLY frames.
    pub dir: PathBuf,
    /// Its bones, 1 to 256; an object with fewer primitives gets one per primitive.
    pub bones: u16,
}

/// What `import_frames` makes of the frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImportOptions {
    /// Frames per second, > 0.
    pub fps: f64,
    /// The most primitives of the whole clip (§1.7 step 2); `None` keeps them all.
    pub max_gaussians: Option<usize>,
}

/// How close an object of the clip stays to its frames (§1.7 step 5): the distances between
/// the clip as written and the frames, over every primitive and frame, as shares of the
/// object's height.
#[derive(Clone, Debug, PartialEq)]
pub struct ImportReport {
    /// The object's name.
    pub name: String,
    /// Its primitives in the clip.
    pub n: usize,
    /// The clip's frames.
    pub frames: u32,
    /// The median error.
    pub median: f32,
    /// The 99th percentile.
    pub p99: f32,
    /// The largest.
    pub max: f32,
}

/// Makes a skinned clip at `out` from one folder of PLY frames per object (§1.7 Importing
/// frames): the folders hold the same number of frames, in the order of the last number in
/// their names, and share one coordinate system, which can't be checked. The clip starts at
/// τ₀ = 0 s. Returns one report per object. The same frames give the same bytes.
///
/// Color above degree 0 is dropped, with a warning on standard error.
///
/// # Errors
///
/// `Input`, with no file written: an argument out of its limits, before any frame is read;
/// frames that don't hold the same primitives, fewer than two of them, or folders with
/// different counts (E-IMPORT-FRAMES); a frame that can't be read (its own code and path).
// Q-484
pub fn import_frames(
    objects: &[ImportObject],
    out: &Path,
    opts: &ImportOptions,
) -> Result<Vec<ImportReport>, HeadlessError> {
    check_arguments(objects, opts)?;
    let mut folders = Vec::new();
    for object in objects {
        folders.push(frames::frame_paths(&object.dir)?);
    }
    let count = folders[0].len();
    for (object, paths) in objects.iter().zip(&folders) {
        if paths.len() != count {
            let detail = format!("{} frames, not the {count} of the first", paths.len());
            return Err(frames::not_the_same(&object.dir, &detail));
        }
    }

    let mut ends = Vec::new();
    for paths in &folders {
        ends.push(Ends::read(paths)?);
    }
    let counts: Vec<usize> = ends.iter().map(|e| e.rest.len()).collect();
    let kept = match opts.max_gaussians {
        Some(most) => shares(&counts, most),
        None => counts,
    };
    let mut parts = Vec::new();
    for (((object, paths), ends), kept) in objects.iter().zip(folders).zip(ends).zip(kept) {
        parts.push(Part::read(object, paths, ends, kept)?);
    }
    let mut fitted = Vec::new();
    for part in &parts {
        fitted.push(part.fit()?);
    }
    let bytes = write_clip(&clip(&parts, &fitted, opts.fps)).map_err(|e| core_input(out, &e))?;
    drop(fitted);

    let clip = read_safetensors(&bytes).map_err(|e| core_input(out, &e))?;
    let mut reports = Vec::new();
    let mut first = 0;
    for part in &parts {
        reports.push(part.report(&clip, first)?);
        first += part.rest.len();
    }
    write_atomic(out, &bytes).map_err(|e| core_input(out, &e.into()))?;
    Ok(reports)
}

/// §1.2's limits on a clip's objects and rate.
// Q-484
fn check_arguments(objects: &[ImportObject], opts: &ImportOptions) -> Result<(), HeadlessError> {
    let fail = |text: String| Err(HeadlessError::Input(text));
    if !(1..=MAX_OBJECTS).contains(&objects.len()) {
        let n = objects.len();
        return fail(format!("a clip takes 1 to {MAX_OBJECTS} objects, not {n}"));
    }
    let mut names = HashSet::new();
    for o in objects {
        if o.name.is_empty() {
            return fail(format!("{} has no object name", o.dir.display()));
        }
        if !names.insert(&o.name) {
            return fail(format!("two objects are named {:?}", o.name));
        }
        if !(1..=MAX_BONES).contains(&o.bones) {
            let (name, bones) = (&o.name, o.bones);
            return fail(format!(
                "{name:?} takes 1 to {MAX_BONES} bones, not {bones}"
            ));
        }
    }
    if !(opts.fps.is_finite() && opts.fps > 0.0) {
        return fail(format!("the frame rate must be above 0, not {}", opts.fps));
    }
    if let Some(most) = opts.max_gaussians.filter(|&most| most < objects.len()) {
        let n = objects.len();
        return fail(format!("{most} primitives can't hold {n} objects"));
    }
    Ok(())
}

/// An object's first and rest frames.
struct Ends {
    first: Model,
    /// The middle frame (§1.7 step 2), whose values are the clip's rest values.
    rest: Model,
}

impl Ends {
    fn read(paths: &[PathBuf]) -> Result<Ends, HeadlessError> {
        let path = &paths[rest_frame(paths)];
        let first = frames::read_frame(&paths[0])?;
        let rest = frames::read_frame(path)?;
        frames::check_frame(path, &rest, &first, &rest)?;
        Ok(Ends { first, rest })
    }
}

fn rest_frame(paths: &[PathBuf]) -> usize {
    paths.len() / 2
}

/// One object's frames, checked and merged (§1.7 steps 1 and 2).
struct Part {
    name: String,
    bones: u16,
    paths: Vec<PathBuf>,
    /// The primitives at rest, merged when there is a merge.
    rest: Model,
    merge: Option<Merge>,
    /// The object's height, before any merge.
    height: f64,
    /// The size factor of each frame, 1 at the rest frame.
    factors: Vec<f64>,
    /// The positions by frame of the primitives the bones are fitted on, the size factor
    /// divided out.
    track: Vec<Vec<DVec3>>,
}

/// An object's bones, with every primitive's four.
struct Fitted {
    bones: Bones,
    influences: Vec<Influence>,
}

impl Part {
    /// Checks the frames, one at a time, and keeps `kept` primitives.
    fn read(
        object: &ImportObject,
        paths: Vec<PathBuf>,
        ends: Ends,
        kept: usize,
    ) -> Result<Part, HeadlessError> {
        let Ends { first, rest: whole } = ends;
        let merged = (kept < whole.len()).then(|| merge(&whole, kept));
        let (rest, merge) = match merged {
            Some((rest, merge)) => (Some(rest), Some(merge)),
            None => (None, None),
        };
        let n = rest.as_ref().unwrap_or(&whole).len();
        let sample = Rng::new(SEED).sample(n, SAMPLE);
        let (mut factors, mut track) = (Vec::new(), Vec::new());
        for path in &paths {
            let frame = frames::read_frame(path)?;
            let factor = frames::check_frame(path, &frame, &first, &whole)?;
            let placed = placed(&frame, merge.as_ref());
            track.push(sample.iter().map(|&i| placed[i] / factor).collect());
            factors.push(factor);
        }
        if whole.sh_degree > 0 {
            let dir = object.dir.display();
            eprintln!("ftgsxr: warning: {dir}: color above degree 0 is dropped");
        }
        Ok(Part {
            name: object.name.clone(),
            bones: object.bones,
            paths,
            height: height(&whole),
            rest: rest.unwrap_or(whole),
            merge,
            factors,
            track,
        })
    }

    /// The primitives' positions in frame `t`.
    fn positions(&self, t: usize) -> Result<Vec<DVec3>, HeadlessError> {
        let frame = frames::read_frame(&self.paths[t])?;
        Ok(placed(&frame, self.merge.as_ref()))
    }

    /// Steps 3 and 4.
    fn fit(&self) -> Result<Fitted, HeadlessError> {
        let bones = bones::fit(
            &self.track,
            rest_frame(&self.paths),
            usize::from(self.bones),
        );
        let at_rest = rows(&self.rest);
        let mut weights = Weights::new(&bones, &at_rest);
        for t in bones::weight_frames(self.paths.len()) {
            let mut goals = self.positions(t)?;
            goals.iter_mut().for_each(|p| *p /= self.factors[t]);
            weights.add(t, &goals);
        }
        let influences = weights.solve();
        Ok(Fitted { bones, influences })
    }

    /// Step 5's errors: the object's rows of the clip as written, from row `first`, against
    /// every frame.
    // Q-483
    fn report(&self, clip: &Model, first: usize) -> Result<ImportReport, HeadlessError> {
        let skin = clip.skin.as_ref().expect("invariant: a clip has bones");
        let mut errors = Errors::default();
        for t in 0..self.paths.len() {
            let goals = self.positions(t)?;
            let poses: Vec<BonePose> = bones_at(skin, 0.0, t as f64 / skin.frame_rate);
            let distances = par_map(goals.len(), |i| {
                let row = first + i;
                let rest = clip.position[row].into();
                let turn = quat_from_wxyz(clip.rotation[row]);
                let (p, _) = skinned(skin, row, rest, turn, &poses);
                (goals[i].distance(p.as_dvec3()) / self.height) as f32
            });
            distances.into_iter().for_each(|e| errors.add(e));
        }
        Ok(ImportReport {
            name: self.name.clone(),
            n: self.rest.len(),
            frames: skin.frames,
            median: errors.percentile(0.5),
            p99: errors.percentile(0.99),
            max: errors.max,
        })
    }
}

/// Where a frame puts the object's primitives, merged when there is a merge.
fn placed(frame: &Model, merge: Option<&Merge>) -> Vec<DVec3> {
    let rows = rows(frame);
    match merge {
        Some(merge) => merge.positions(&rows),
        None => rows,
    }
}

fn rows(model: &Model) -> Vec<DVec3> {
    let rows = model.position.iter();
    rows.map(|p| DVec3::from(p.map(f64::from))).collect()
}

/// An object's height: the longest side of its box at rest, taken between the 0.2nd and the
/// 99.8th percentiles of each axis; its largest primitive's own size when that is 0.
// Q-483
fn height(rest: &Model) -> f64 {
    let n = rest.len();
    let side = |a: usize| {
        let mut values: Vec<f32> = rest.position.iter().map(|p| p[a]).collect();
        values.sort_unstable_by(f32::total_cmp);
        let at = |q: f64| f64::from(values[((q * n as f64).ceil() as usize).max(1) - 1]);
        at(0.998) - at(0.002)
    };
    let longest = (0..3).map(side).fold(0.0, f64::max);
    if longest > 0.0 {
        return longest;
    }
    let scales = rest.scale.as_flattened().iter().copied();
    6.0 * f64::from(scales.fold(0.0, f32::max))
}

// Q-483
/// Errors counted by their leading bits, so that a long clip's take no more memory than a
/// short one's: a percentile is right to 1 part in 2048.
struct Errors {
    counts: Vec<u64>,
    total: u64,
    max: f32,
}

/// The mantissa bits a count leaves out.
const DROPPED_BITS: u32 = 12;

impl Default for Errors {
    fn default() -> Self {
        Errors {
            counts: vec![0; (f32::MAX.to_bits() >> DROPPED_BITS) as usize + 1],
            total: 0,
            max: 0.0,
        }
    }
}

impl Errors {
    fn add(&mut self, e: f32) {
        let e = e.clamp(0.0, f32::MAX);
        self.counts[(e.to_bits() >> DROPPED_BITS) as usize] += 1;
        self.total += 1;
        self.max = self.max.max(e);
    }

    /// The nearest-rank percentile, at its count's upper end.
    fn percentile(&self, q: f64) -> f32 {
        let rank = (q * self.total as f64).ceil() as u64;
        let mut seen = 0;
        for (i, count) in self.counts.iter().enumerate() {
            seen += count;
            if *count > 0 && seen >= rank {
                let upper = ((i as u32 + 1) << DROPPED_BITS) - 1;
                return f32::from_bits(upper).min(self.max);
            }
        }
        self.max
    }
}

/// The clip of §1.2 in memory: the rest values and the bones of every object, one after the
/// other.
fn clip(parts: &[Part], fitted: &[Fitted], fps: f64) -> Model {
    let frames = parts[0].paths.len();
    let n = parts.iter().map(|p| p.rest.len()).sum();
    // Each bone's center and rotation in every frame.
    let placed: Vec<Vec<(DVec3, DQuat)>> = (0..frames)
        .map(|t| {
            let bones = fitted.iter().flat_map(|f| {
                let maps = f.bones.motion[t].iter().zip(&f.bones.centers);
                maps.map(|(map, &c)| (map.apply(c), DQuat::from_mat3(&map.turn)))
            });
            bones.collect()
        })
        .collect();
    let at = |p: DVec3| p.as_vec3().to_array();
    let mut position_bounds = [[f32::INFINITY, f32::NEG_INFINITY]; 3];
    for (p, _) in placed.iter().flatten() {
        for (b, x) in position_bounds.iter_mut().zip(at(*p)) {
            *b = [b[0].min(x), b[1].max(x)];
        }
    }
    let (mut position, mut rotation) = (Vec::new(), Vec::new());
    for (t, frame) in placed.iter().enumerate() {
        for (j, (p, turn)) in frame.iter().enumerate() {
            position.push(position_code(at(*p), &position_bounds));
            // The sign nearest the frame before: E19 takes the shorter way either sign.
            let before = placed[t.saturating_sub(1)][j].1;
            rotation.push(rotation_code(if before.dot(*turn) < 0.0 {
                -*turn
            } else {
                *turn
            }));
        }
    }
    let (mut objects, mut bones, mut weights) = (Vec::new(), Vec::new(), Vec::new());
    let mut center = Vec::new();
    for (part, f) in parts.iter().zip(fitted) {
        let first = center.len();
        for influence in &f.influences {
            // At most 64 objects of 256 bones: every index fits.
            bones.push(influence.map(|(b, _)| (first + b) as u16));
            weights.push(weight_codes(influence));
        }
        center.extend(f.bones.centers.iter().map(|&c| at(c)));
        objects.push(ClipObject {
            name: part.name.clone(),
            gaussians: part.rest.len() as u32,
            bones: f.bones.centers.len() as u32,
        });
    }
    let factors = (0..frames).flat_map(|t| parts.iter().map(move |p| p.factors[t] as f32));
    // `write_clip` computes the boxes from what it writes.
    let bounds = Aabb {
        min: ftgsxr_core::Vec3::ZERO,
        max: ftgsxr_core::Vec3::ZERO,
    };
    let kind = ModelKind::Clip {
        frame_rate: fps,
        frames: frames as u32,
    };
    let rest = |field: fn(&Model) -> &Vec<[f32; 3]>| -> Vec<[f32; 3]> {
        parts.iter().flat_map(|p| field(&p.rest)).copied().collect()
    };
    let base_colors = |p: &Part| -> Vec<f32> {
        let per_row = p.rest.sh.len() / p.rest.len();
        let rows = p.rest.sh.chunks_exact(per_row);
        rows.flat_map(|c| [c[0], c[1], c[2]]).collect()
    };
    Model {
        position: rest(|m| &m.position),
        time_center: vec![0.0; n],
        duration: vec![1.0; n],
        velocity: vec![[0.0; 3]; n],
        scale: rest(|m| &m.scale),
        rotation: parts
            .iter()
            .flat_map(|p| p.rest.rotation.iter().copied())
            .collect(),
        opacity: parts
            .iter()
            .flat_map(|p| p.rest.opacity.iter().copied())
            .collect(),
        sh: parts.iter().flat_map(base_colors).collect(),
        sh_degree: 0,
        time: TimeSpan {
            tau0: 0.0, // Q-484
            tau1: (frames - 1) as f64 / fps,
            time_unit: "s".to_owned(),
        },
        conventions: parts[0].rest.conventions.clone(),
        producer: format!("openftgs-xr {}", env!("CARGO_PKG_VERSION")),
        identity: [0; 32],
        kind,
        skin: Some(Skin {
            objects,
            bones,
            weights,
            center,
            position,
            rotation,
            object_scale: factors.collect(),
            position_bounds,
            model_bounds: bounds,
            content_bounds: bounds,
            frame_rate: fps,
            frames: frames as u32,
        }),
    }
}

/// A bone position's code over the bounds (§1.2).
fn position_code(p: [f32; 3], bounds: &[[f32; 2]; 3]) -> [u16; 3] {
    std::array::from_fn(|a| {
        let [lo, hi] = bounds[a].map(f64::from);
        if hi > lo {
            ((f64::from(p[a]) - lo) / (hi - lo) * 65535.0).round() as u16
        } else {
            0
        }
    })
}

/// A bone rotation's code, (w, x, y, z) times 32767 (§1.2).
fn rotation_code(q: DQuat) -> [i16; 4] {
    [q.w, q.x, q.y, q.z].map(|x| (x * 32767.0).round() as i16)
}

/// Four weights times 255, which sum to 255: the largest, the first, takes the rounding's
/// rest.
fn weight_codes(influence: &Influence) -> [u8; 4] {
    let mut codes = influence.map(|(_, w)| (w * 255.0).round() as i32);
    codes[0] += 255 - codes.iter().sum::<i32>();
    codes.map(|k| k as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_are_right_to_their_counts_width() {
        let mut errors = Errors::default();
        (1..=1000).rev().for_each(|i| errors.add(i as f32 * 1e-5));
        for (q, want) in [(0.5, 500e-5), (0.99, 990e-5)] {
            let got = errors.percentile(q);
            assert!((want..=want * 1.0005).contains(&got), "{q}: {got}");
        }
        assert_eq!((errors.max, errors.percentile(1.0)), (0.01, 0.01));
        let mut none = Errors::default();
        none.add(0.0);
        assert_eq!((none.percentile(0.99), none.max), (0.0, 0.0));
    }

    #[test]
    fn weight_codes_sum_to_255() {
        let codes = |w: [f64; 4]| weight_codes(&w.map(|w| (0, w)));
        assert_eq!(codes([1.0, 0.0, 0.0, 0.0]), [255, 0, 0, 0]);
        assert_eq!(codes([0.25; 4]), [63, 64, 64, 64]);
        let third = codes([0.5, 0.3, 0.1, 0.1]).map(u32::from);
        assert_eq!(third.iter().sum::<u32>(), 255);
    }
}
