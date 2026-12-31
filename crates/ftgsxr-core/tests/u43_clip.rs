// SPDX-License-Identifier: Apache-2.0

//! U-43 (§1.2, §1.5; D-40, D-59 to D-62, `cpu` lane): the committed clip of two objects, made
//! by `tools/fixtures/make_clip.py` from §1.2's table, loads with the values its frames were
//! posed from; written and read again it is the same model; its header alone gives the
//! library's information.

use std::fs;

use ftgsxr_core::{
    Aabb, Model, ModelKind, Quat, Vec3, bones_at, header_len, open_model, quat_from_wxyz,
    read_clip, read_exchange, read_info, read_ply, sha256, skinned, write_clip,
};
use ftgsxr_testkit::{fixtures_dir, probe, scratch_dir};

const FRAMES: usize = 9;

fn clip_bytes() -> Vec<u8> {
    fs::read(fixtures_dir().join("clip/two.safetensors")).unwrap()
}

/// The largest difference between two boxes' corners.
fn apart(a: &Aabb, b: &Aabb) -> f32 {
    let far = |a: Vec3, b: Vec3| (a - b).abs().max_element();
    far(a.min, b.min).max(far(a.max, b.max))
}

#[test]
fn u43_the_committed_clip_loads() {
    let bytes = clip_bytes();
    let m = read_clip(&bytes).unwrap();
    assert_eq!(m.validate().map_err(|e| e.to_string()), Ok(()));
    assert_eq!((m.len(), m.sh_degree), (400, 0));
    assert_eq!(
        m.kind,
        ModelKind::Clip {
            frame_rate: 8.0,
            frames: 9
        }
    );
    assert_eq!((m.time.tau0, m.time.tau1), (1.5, 2.5));
    assert_eq!(m.time.time_unit, "s");
    assert_eq!(m.producer, "openftgs-xr tools/fixtures");
    assert_eq!(m.identity, sha256(&bytes));
    // In memory (§1.2): the rows never move or fade by E1 and E2.
    assert!(m.time_center.iter().all(|&t| t == 1.5));
    assert!(m.duration.iter().all(|&d| d == 1.0));
    assert!(m.velocity.iter().all(|&v| v == [0.0; 3]));
    let skin = m.skin.as_ref().unwrap();
    let objects: Vec<_> = skin
        .objects
        .iter()
        .map(|o| (o.name.as_str(), o.gaussians, o.bones))
        .collect();
    assert_eq!(objects, [("walker", 300, 3), ("ball", 100, 1)]);
    // The ball's own bone 0 is the clip's bone 3.
    assert!(skin.bones[300..].iter().all(|b| *b == [3; 4]));
    assert_eq!(m.bounds(), skin.model_bounds);
    assert_eq!(m.content_bounds(), skin.content_bounds);
    // Opacity 0 is stored, and clamped when read.
    assert_eq!(m.opacity[0], 1e-7);
}

/// The script posed the frames from the values it wrote, with its own E19: so a row's
/// values decoded wrongly here, or a bone index off by an object, would show in some frame.
#[test]
fn u43_the_clip_holds_its_frames() {
    let m = read_clip(&clip_bytes()).unwrap();
    let skin = m.skin.as_ref().unwrap();
    let mut first = 0usize;
    for object in ["walker", "ball"] {
        let mut rows = 0;
        for frame in 0..FRAMES {
            let path = fixtures_dir().join(format!("clip/{object}/frame_{frame:03}.ply"));
            let ply = read_ply(&fs::read(path).unwrap()).unwrap();
            let bones = bones_at(skin, 1.5, 1.5 + frame as f64 / 8.0);
            rows = ply.len();
            for (i, row) in (first..first + rows).enumerate() {
                let (p, q) = skinned(
                    skin,
                    row,
                    Vec3::from_array(m.position[row]),
                    quat_from_wxyz(m.rotation[row]),
                    &bones,
                );
                let name = format!("{object}, frame {frame}, row {i}");
                let far = (p - Vec3::from_array(ply.position[i])).abs().max_element();
                assert!(far <= 1e-5, "{name}: {far}");
                let other: Quat = quat_from_wxyz(ply.rotation[i]);
                assert!(q.dot(other).abs() >= 1.0 - 1e-6, "{name}: {q} ≠ {other}");
                let size = bones[usize::from(skin.bones[row][0])].scale;
                for a in 0..3 {
                    let (s, t) = (m.scale[row][a] * size, ply.scale[i][a]);
                    assert!((s / t - 1.0).abs() <= 1e-5, "{name}: scale {s} ≠ {t}");
                    let (c, d) = (m.sh[3 * row + a], ply.sh[3 * i + a]);
                    assert!((c - d).abs() <= 1e-6, "{name}: color {c} ≠ {d}");
                }
                let (a, b) = (m.opacity[row], ply.opacity[i]);
                assert!((a - b).abs() <= 1e-6, "{name}: opacity {a} ≠ {b}");
            }
        }
        first += rows;
    }
    assert_eq!(first, m.len());
}

/// U-43's tolerances between a model and what the file made from it gives back.
#[track_caller]
fn assert_written(a: &Model, b: &Model) {
    let (sa, sb) = (a.skin.as_ref().unwrap(), b.skin.as_ref().unwrap());
    // The bones and the motion, exactly.
    assert_eq!(sa.objects, sb.objects);
    assert_eq!((&sa.bones, &sa.weights), (&sb.bones, &sb.weights));
    assert_eq!((&sa.center, &sa.position), (&sb.center, &sb.position));
    assert_eq!(sa.rotation, sb.rotation);
    assert_eq!(sa.object_scale, sb.object_scale);
    assert_eq!(sa.position_bounds, sb.position_bounds);
    assert_eq!((sa.frame_rate, sa.frames), (sb.frame_rate, sb.frames));
    assert_eq!((&a.time, a.kind), (&b.time, b.kind));
    assert_eq!((&a.producer, &a.conventions), (&b.producer, &b.conventions));
    assert_eq!((&a.time_center, &a.duration), (&b.time_center, &b.duration));
    // The rest within one step of each code: the positions' extent is under 2, the log
    // scales' under 1.
    for (p, q) in a
        .position
        .as_flattened()
        .iter()
        .zip(b.position.as_flattened())
    {
        assert!((p - q).abs() <= 2.0 / 65535.0, "position {p} ≠ {q}");
    }
    for (p, q) in a.scale.as_flattened().iter().zip(b.scale.as_flattened()) {
        assert!((p / q).ln().abs() <= 1.0 / 255.0, "scale {p} ≠ {q}");
    }
    for (p, q) in a.sh.iter().zip(&b.sh) {
        assert!((p - q).abs() <= 3.6 / 255.0, "color {p} ≠ {q}");
    }
    for (p, q) in a.opacity.iter().zip(&b.opacity) {
        assert!((p - q).abs() <= 1.0 / 255.0, "opacity {p} ≠ {q}");
    }
    for (p, q) in a.rotation.iter().zip(&b.rotation) {
        // One 10-bit step, √2/1023, per component; q and −q are one rotation.
        let dot: f32 = p.iter().zip(q).map(|(x, y)| x * y).sum();
        for (x, y) in p.iter().zip(q) {
            let far = (x - dot.signum() * y).abs();
            assert!(
                far <= std::f32::consts::SQRT_2 / 1023.0,
                "rotation {p:?} ≠ {q:?}"
            );
        }
    }
    // The boxes follow the positions and the scales.
    assert!(apart(&sa.model_bounds, &sb.model_bounds) <= 2e-3);
    assert!(apart(&sa.content_bounds, &sb.content_bounds) <= 1e-4);
}

#[test]
fn u43_written_and_read_again_it_is_the_same() {
    let m = read_clip(&clip_bytes()).unwrap();
    let bytes = write_clip(&m).unwrap();
    let again = read_clip(&bytes).unwrap();
    assert_written(&m, &again);
    assert_eq!(
        write_clip(&m).unwrap(),
        bytes,
        "the bytes depend on the model alone"
    );
}

/// The boxes are the writer's own, not the skin's: the script's E10 (as E19 reads it) and
/// the player's agree, on the row at opacity 0 too, which neither counts.
#[test]
fn u43_the_writer_computes_the_boxes() {
    let m = read_clip(&clip_bytes()).unwrap();
    let mut stale = m.clone();
    let zero = Aabb {
        min: Vec3::ZERO,
        max: Vec3::ZERO,
    };
    let skin = stale.skin.as_mut().unwrap();
    (skin.model_bounds, skin.content_bounds) = (zero, zero);
    let again = read_clip(&write_clip(&stale).unwrap()).unwrap();
    assert!(apart(&m.bounds(), &again.bounds()) <= 2e-3);
    assert!(apart(&m.content_bounds(), &again.content_bounds()) <= 1e-4);
}

#[test]
fn u43_a_model_without_bones_is_not_written() {
    let (m, _) = probe("P1");
    assert_eq!(write_clip(&m).unwrap_err().code(), "E-FILE-FORMAT");
}

/// `open_model` goes by the file's `format`, whatever its name (§1.2, Q-477).
#[test]
fn u43_open_model_reads_by_format() {
    let clip = clip_bytes();
    let dir = scratch_dir(
        env!("CARGO_TARGET_TMPDIR"),
        crate::test_file_stem(),
        "by_format",
    );
    let path = dir.join("scene.safetensors");
    fs::write(&path, &clip).unwrap();
    assert_eq!(open_model(&path).unwrap(), read_clip(&clip).unwrap());
    let probe = fixtures_dir().join("probes/P1.safetensors");
    assert_eq!(open_model(&probe).unwrap().kind, ModelKind::ExchangeFile);
    // Each reader refuses the other's file.
    assert_eq!(read_exchange(&clip).unwrap_err().code(), "E-FILE-FORMAT");
    let other = fs::read(&probe).unwrap();
    assert_eq!(read_clip(&other).unwrap_err().code(), "E-FILE-FORMAT");
}

/// §1.5's header-only information: what a range request of the header's bytes gives.
#[test]
fn u43_the_header_alone_gives_the_librarys_information() {
    let bytes = clip_bytes();
    let end = 8 + header_len(bytes.first_chunk().unwrap()) as usize;
    let info = read_info(&bytes[8..end], bytes.len() as u64).unwrap();
    assert_eq!((info.n, info.sh_degree), (400, 0));
    assert_eq!((info.time.tau0, info.time.tau1), (1.5, 2.5));
    assert_eq!(
        info.kind,
        ModelKind::Clip {
            frame_rate: 8.0,
            frames: 9
        }
    );
    assert_eq!(info.producer, "openftgs-xr tools/fixtures");
    assert_eq!(info.file_bytes, bytes.len() as u64);
    let err = read_info(&bytes[8..end], bytes.len() as u64 - 1).unwrap_err();
    assert_eq!(err.code(), "E-FILE-FORMAT");
}
