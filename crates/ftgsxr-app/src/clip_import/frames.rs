// SPDX-License-Identifier: Apache-2.0

//! One object's folder of PLY frames (§1.7 Importing frames): which files, in which order,
//! read one at a time, and step 1's check that each holds the same primitives.

use std::path::{Path, PathBuf};

use ftgsxr_core::{CoreError, Model, read_ply};

use super::math::par_map;
use crate::headless_error::{HeadlessError, core_input};

/// Step 1's tolerance on a stored color coefficient, on an opacity's logit and on a scale's
/// logarithm.
// Q-480
const TOLERANCE: f64 = 1e-3;

/// E-IMPORT-FRAMES for `path`, a frame or a folder, with what differs.
pub(super) fn not_the_same(path: &Path, detail: &str) -> HeadlessError {
    HeadlessError::Input(format!(
        "E-IMPORT-FRAMES: These frames are not the same Gaussians ({}): {detail}",
        path.display()
    ))
}

/// The PLY files of `dir`, ordered by the last number in their names, then by name.
/// E-IMPORT-FRAMES for fewer than two: a clip has at least two frames.
// Q-484
pub(super) fn frame_paths(dir: &Path) -> Result<Vec<PathBuf>, HeadlessError> {
    let io = |e| core_input(dir, &CoreError::Io(e));
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(io)? {
        let entry = entry.map_err(io)?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let path = entry.path();
        let ply = path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("ply"));
        if ply && !name.starts_with('.') && path.is_file() {
            files.push((last_number(&name[..name.len() - 4]), name, path));
        }
    }
    files.sort();
    if files.len() < 2 {
        let detail = format!("a clip takes at least 2 PLY files, not {}", files.len());
        return Err(not_the_same(dir, &detail));
    }
    Ok(files.into_iter().map(|(_, _, path)| path).collect())
}

/// The last run of digits in `name`, as a key that sorts by value, whatever its length:
/// the digits' count without leading zeros, then the digits. `None` sorts first.
fn last_number(name: &str) -> Option<(usize, String)> {
    let end = name.rfind(|c: char| c.is_ascii_digit())? + 1;
    let start = name[..end]
        .rfind(|c: char| !c.is_ascii_digit())
        .map_or(0, |i| {
            i + name[i..].chars().next().map_or(1, char::len_utf8)
        });
    let digits = name[start..end].trim_start_matches('0');
    Some((digits.len(), digits.to_owned()))
}

/// The frame at `path`; its own E-FILE or E-IO code, with its path, when it can't be read.
pub(super) fn read_frame(path: &Path) -> Result<Model, HeadlessError> {
    std::fs::read(path)
        .map_err(CoreError::Io)
        .and_then(|bytes| read_ply(&bytes))
        .map_err(|e| core_input(path, &e))
}

/// Checks the frame at `path` (step 1): the count, colors and opacities of `first`, and the
/// scales of `rest` after one factor, its size factor, which is returned. The colors are
/// those of degree 0, which the clip keeps.
// Q-480
pub(super) fn check_frame(
    path: &Path,
    frame: &Model,
    first: &Model,
    rest: &Model,
) -> Result<f64, HeadlessError> {
    let n = first.len();
    let fail = |detail: String| Err(not_the_same(path, &detail));
    if frame.len() != n {
        return fail(format!("{} primitives, not {n}", frame.len()));
    }
    if frame.sh_degree != first.sh_degree {
        return fail(format!(
            "color of degree {}, not {}",
            frame.sh_degree, first.sh_degree
        ));
    }
    let far = |a: f32, b: f32| (f64::from(a) - f64::from(b)).abs() > TOLERANCE;
    let stored = frame.sh.len() / n;
    let changed =
        |i: &usize| (0..3).any(|c| far(frame.sh[i * stored + c], first.sh[i * stored + c]));
    if let Some(i) = (0..n).find(changed) {
        return fail(format!("the color of primitive {i} changed"));
    }
    if let Some(i) = (0..n).position(|i| logits_differ(frame.opacity[i], first.opacity[i])) {
        return fail(format!("the opacity of primitive {i} changed"));
    }
    let growth: Vec<[f64; 3]> = par_map(n, |i| {
        std::array::from_fn(|a| (f64::from(frame.scale[i][a]) / f64::from(rest.scale[i][a])).ln())
    });
    let mut all = growth.as_flattened().to_vec();
    let middle = (all.len() - 1) / 2;
    let factor = *all.select_nth_unstable_by(middle, f64::total_cmp).1;
    let own = |g: &[f64; 3]| g.iter().any(|x| (x - factor).abs() > TOLERANCE);
    if let Some(i) = growth.iter().position(own) {
        return fail(format!(
            "the size of primitive {i} changed by {:.3?}, the object's by {:.3}",
            growth[i].map(f64::exp),
            factor.exp()
        ));
    }
    Ok(factor.exp())
}

/// Whether two opacities' logits lie farther apart than the tolerance. The models hold the
/// opacities themselves, whose logit loses precision near 1: a difference under two float32
/// steps is none.
fn logits_differ(a: f32, b: f32) -> bool {
    let (a, b) = (f64::from(a), f64::from(b));
    let logit = |x: f64| (x / (1.0 - x)).ln();
    (a - b).abs() > 2.0 * f64::from(f32::EPSILON) * a.max(b)
        && (logit(a) - logit(b)).abs() > TOLERANCE
}

#[cfg(test)]
mod tests {
    use super::*;

    // Q-484: the last number in the name orders the frames, then the name.
    #[test]
    fn frames_are_ordered_by_their_last_number() {
        let mut names = [
            "v2_frame_10",
            "v2_frame_9",
            "b",
            "v2_frame_009",
            "é3",
            "99999999999999999999999999",
            "v2_frame_0",
        ];
        names.sort_by_key(|n| (last_number(n), *n));
        let want = [
            "b",
            "v2_frame_0",
            "é3",
            "v2_frame_009",
            "v2_frame_9",
            "v2_frame_10",
            "99999999999999999999999999",
        ];
        assert_eq!(names, want);
    }

    #[test]
    fn logits_are_compared_as_far_as_float32_tells_them_apart() {
        let sigma = |x: f64| (1.0 / (1.0 + (-x).exp())) as f32;
        assert!(!logits_differ(sigma(2.0), sigma(2.0009)));
        assert!(logits_differ(sigma(2.0), sigma(2.002)));
        assert!(!logits_differ(sigma(14.0), sigma(14.0009)));
        assert!(logits_differ(sigma(-14.0), sigma(-14.002)));
    }
}
