// SPDX-License-Identifier: Apache-2.0

//! U-46 (`cpu`; source of truth §1.7 Importing frames, §1.15 E-IMPORT-FRAMES, D-61, D-65;
//! Q-480, Q-482 to Q-484): the synthetic frames of `clip/walker` (three bones, a changing
//! size) and `clip/ball` (one bone) become a clip within 0.2 % of the object's height;
//! frames with another count, color or single scale are refused and nothing is written; the
//! same frames give the same bytes; frames whose values were rounded are the same Gaussians.

use std::path::{Path, PathBuf};

use crate::support::scratch;
use ftgsxr_app::{
    HeadlessError, ImportObject, ImportOptions, ImportReport, exit_code, import_frames,
};
use ftgsxr_core::{Model, ModelKind, bones_at, open_model, quat_from_wxyz, read_ply, skinned};
use ftgsxr_testkit::fixtures_dir;

const OPTIONS: ImportOptions = ImportOptions {
    fps: 8.0,
    max_gaussians: None,
};

fn object(name: &str, dir: PathBuf, bones: u16) -> ImportObject {
    ImportObject {
        name: name.to_owned(),
        dir,
        bones,
    }
}

fn walker() -> ImportObject {
    object("walker", fixtures_dir().join("clip/walker"), 3)
}

fn ball() -> ImportObject {
    object("ball", fixtures_dir().join("clip/ball"), 1)
}

/// A new scratch directory.
#[track_caller]
fn fresh(name: &str) -> PathBuf {
    let dir = scratch(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The walker's frames copied to `dir`, each through `change(frame, bytes)`.
fn copied(dir: &Path, change: impl Fn(usize, &mut Vec<u8>)) -> ImportObject {
    let frames = dir.join("frames");
    std::fs::create_dir_all(&frames).unwrap();
    for t in 0..9 {
        let name = format!("frame_{t:03}.ply");
        let mut bytes = std::fs::read(walker().dir.join(&name)).unwrap();
        change(t, &mut bytes);
        std::fs::write(frames.join(&name), bytes).unwrap();
    }
    object("walker", frames, 3)
}

/// Changes `property` of Gaussian `row` in a PLY of float32 properties.
fn edit(bytes: &mut [u8], property: &str, row: usize, f: impl Fn(f32) -> f32) {
    let end = b"end_header\n";
    let body = bytes.windows(end.len()).position(|w| w == end).unwrap() + end.len();
    let header = String::from_utf8(bytes[..body].to_vec()).unwrap();
    let names: Vec<&str> = header
        .lines()
        .filter_map(|l| l.strip_prefix("property float "))
        .collect();
    let column = names.iter().position(|n| *n == property).unwrap();
    let at = body + 4 * (row * names.len() + column);
    let value = f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    bytes[at..at + 4].copy_from_slice(&f(value).to_le_bytes());
}

/// The largest distance between the clip's rows from `first` and the frames of `dir`, and
/// the longest side of the frames' box in the middle one.
fn worst(clip: &Model, first: usize, dir: &Path) -> (f32, f32) {
    let skin = clip.skin.as_ref().unwrap();
    let (mut worst, mut height) = (0.0f32, 0.0f32);
    for t in 0..9 {
        let bytes = std::fs::read(dir.join(format!("frame_{t:03}.ply"))).unwrap();
        let frame = read_ply(&bytes).unwrap();
        let bones = bones_at(skin, clip.time.tau0, clip.time.tau0 + f64::from(t) / 8.0);
        for (i, goal) in frame.position.iter().enumerate() {
            let q = quat_from_wxyz(clip.rotation[first + i]);
            let rest = clip.position[first + i].into();
            let (p, _) = skinned(skin, first + i, rest, q, &bones);
            worst = worst.max((p - ftgsxr_core::Vec3::from(*goal)).length());
        }
        if t == 4 {
            for a in 0..3 {
                let side = frame.position.iter().map(|p| p[a]);
                let (lo, hi) = side.fold((f32::MAX, f32::MIN), |(l, h), x| (l.min(x), h.max(x)));
                height = height.max(hi - lo);
            }
        }
    }
    (worst, height)
}

fn assert_close(r: &ImportReport) {
    assert!(r.p99 <= 0.002, "{r:?}: over 0.2 % of the height");
    assert!(r.median <= r.p99 && r.p99 <= r.max, "{r:?}");
}

/// `result` is E-IMPORT-FRAMES (exit 2) naming `path`, and `out` was not written.
fn assert_refused(result: Result<Vec<ImportReport>, HeadlessError>, path: &Path, out: &Path) {
    let e = result.expect_err("refused");
    assert_eq!((e.code(), exit_code(&e)), ("E-IMPORT-FRAMES", 2), "{e}");
    let text = format!(
        "These frames are not the same Gaussians ({})",
        path.display()
    );
    assert!(e.user_text().starts_with(&text), "{e}");
    assert!(!out.exists(), "no file is written");
}

#[test]
fn u46_the_synthetic_frames_become_a_clip() {
    let out = fresh("u46_two").join("two.safetensors");
    let reports = import_frames(&[walker(), ball()], &out, &OPTIONS).unwrap();
    let summary: Vec<_> = reports
        .iter()
        .map(|r| (r.name.as_str(), r.n, r.frames))
        .collect();
    assert_eq!(summary, [("walker", 300, 9), ("ball", 100, 9)]);
    reports.iter().for_each(assert_close);

    let clip = open_model(&out).unwrap();
    let kind = ModelKind::Clip {
        frame_rate: 8.0,
        frames: 9,
    };
    assert_eq!((clip.kind, clip.len()), (kind, 400));
    assert_eq!((clip.time.tau0, clip.time.tau1), (0.0, 1.0));
    let skin = clip.skin.as_ref().unwrap();
    let objects: Vec<_> = skin
        .objects
        .iter()
        .map(|o| (o.gaussians, o.bones))
        .collect();
    assert_eq!(objects, [(300, 3), (100, 1)]);
    // The size factors are the frames' own: 1 at the rest frame, and the walker's change.
    let sizes: Vec<f32> = skin.object_scale.iter().step_by(2).copied().collect();
    assert_eq!(sizes[4], 1.0);
    assert!(sizes.iter().any(|s| (s - 1.0).abs() > 0.02), "{sizes:?}");
    let made = open_model(&fixtures_dir().join("clip/two.safetensors")).unwrap();
    let known = &made.skin.as_ref().unwrap().object_scale;
    for (got, want) in skin.object_scale.iter().zip(known) {
        assert!((got / want - 1.0).abs() < 1e-3, "{got} against {want}");
    }
    // The report says what the file holds.
    for (r, (first, o)) in reports.iter().zip([(0, walker()), (300, ball())]) {
        let (worst, height) = worst(&clip, first, &o.dir);
        assert!(worst / height <= r.max * 1.001 && r.max < 0.01, "{r:?}");
        assert!(worst / height > r.max * 0.5, "{r:?}: {}", worst / height);
    }
}

#[test]
fn u46_two_imports_give_the_same_bytes() {
    let dir = fresh("u46_same");
    let bytes = ["a", "b"].map(|name| {
        let out = dir.join(name);
        import_frames(&[walker(), ball()], &out, &OPTIONS).unwrap();
        std::fs::read(out).unwrap()
    });
    assert!(bytes[0] == bytes[1]);
}

#[test]
fn u46_a_changed_count_color_or_single_scale_is_refused() {
    for (name, property, by) in [
        ("color", "f_dc_1", 0.002),
        ("opacity", "opacity", 0.002),
        ("scale", "scale_2", 0.002),
    ] {
        let dir = fresh(&format!("u46_{name}"));
        let o = copied(&dir, |t, bytes| {
            if t == 7 {
                edit(bytes, property, 123, |x| x + by);
            }
        });
        let out = dir.join("out.safetensors");
        let frame = o.dir.join("frame_007.ply");
        assert_refused(import_frames(&[o], &out, &OPTIONS), &frame, &out);
    }
    let dir = fresh("u46_count");
    let o = copied(&dir, |_, _| {});
    let frame = o.dir.join("frame_002.ply");
    std::fs::copy(ball().dir.join("frame_002.ply"), &frame).unwrap();
    let out = dir.join("out.safetensors");
    assert_refused(import_frames(&[o], &out, &OPTIONS), &frame, &out);
}

// Q-480: a writer that rounds its values changes nothing the check looks at.
#[test]
fn u46_rounded_colors_and_opacities_are_accepted() {
    let dir = fresh("u46_rounded");
    let o = copied(&dir, |t, bytes| {
        if t % 2 == 1 {
            for row in 0..300 {
                for property in ["f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0"] {
                    edit(bytes, property, row, |x| (x * 1000.0).round() / 1000.0);
                }
            }
        }
    });
    let reports = import_frames(&[o], &dir.join("out.safetensors"), &OPTIONS).unwrap();
    reports.iter().for_each(assert_close);
}
