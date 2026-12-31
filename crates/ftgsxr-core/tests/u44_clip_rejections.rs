// SPDX-License-Identifier: Apache-2.0

//! U-44 (§1.2 the skinned clip's reader rules, §1.15 codes, `cpu` lane): one synthesized
//! file per rule, each refused by `read_clip` with its E-FILE code, and by `read_info` too
//! when the header alone shows the fault. The base file is written here from §1.2's table:
//! two objects, of three rows on two bones and of one row on one bone, over two frames.

use ftgsxr_core::{header_len, read_clip, read_info};
use ftgsxr_testkit::SafetensorsBuilder;

/// One tensor entry: name, dtype, shape, bytes.
type Tensor = (&'static str, &'static str, Vec<usize>, Vec<u8>);

const N: usize = 4;
const UNIT: &str = "[[-1, 1], [-1, 1], [-1, 1]]";

#[derive(Clone)]
struct Parts {
    meta: Vec<(&'static str, String)>,
    tensors: Vec<Tensor>,
}

fn f32s(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn i16s(xs: &[i16]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn base() -> Parts {
    let meta = [
        ("format", "ftgsxr-clip"),
        ("version", "1"),
        ("time_unit", "s"),
        ("tau0", "0.0"),
        ("frame_rate", "24.0"),
        ("position_bounds", UNIT),
        ("log_scale_bounds", "[[-4, -2], [-4, -2], [-4, -2]]"),
        ("bone_position_bounds", UNIT),
        ("model_bounds", UNIT),
        ("content_bounds", UNIT),
        (
            "objects",
            r#"[{"name": "a", "gaussians": 3, "bones": 2}, {"name": "b", "gaussians": 1, "bones": 1}]"#,
        ),
        ("producer", "a test"),
    ];
    let still = [32767i16, 0, 0, 0];
    let tensors = vec![
        ("position", "U16", vec![N, 3], vec![7; 6 * N]),
        ("scale", "U8", vec![N, 3], vec![100; 3 * N]),
        ("rotation", "U32", vec![N], vec![0x55; 4 * N]),
        ("opacity", "U8", vec![N], vec![200; N]),
        ("color", "U8", vec![N, 3], vec![90; 3 * N]),
        (
            "bones",
            "U8",
            vec![N, 4],
            vec![0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0],
        ),
        ("weights", "U8", vec![N, 3], [200, 55, 0].repeat(N)),
        ("bone_center", "F32", vec![3, 3], f32s(&[0.25; 9])),
        ("bone_position", "U16", vec![2, 3, 3], vec![9; 36]),
        (
            "bone_rotation",
            "I16",
            vec![2, 3, 4],
            i16s(&still.repeat(6)),
        ),
        ("object_scale", "F32", vec![2, 2], f32s(&[1.0; 4])),
    ];
    Parts {
        meta: meta.map(|(k, v)| (k, v.to_owned())).to_vec(),
        tensors,
    }
}

impl Parts {
    fn meta(mut self, key: &'static str, value: &str) -> Self {
        self.meta.retain(|(k, _)| *k != key);
        self.meta.push((key, value.to_owned()));
        self
    }

    fn tensor(
        mut self,
        key: &'static str,
        dtype: &'static str,
        shape: &[usize],
        bytes: Vec<u8>,
    ) -> Self {
        self.tensors.retain(|t| t.0 != key);
        self.tensors.push((key, dtype, shape.to_vec(), bytes));
        self
    }

    /// The tensor's bytes changed in place.
    fn edit(mut self, key: &str, edit: impl FnOnce(&mut Vec<u8>)) -> Self {
        edit(&mut self.tensors.iter_mut().find(|t| t.0 == key).unwrap().3);
        self
    }

    fn build(self) -> Vec<u8> {
        let mut b = SafetensorsBuilder::new();
        for (k, v) in &self.meta {
            b = b.metadata(k, v);
        }
        for (name, dtype, shape, bytes) in self.tensors {
            b = b.tensor(name, dtype, &shape, bytes);
        }
        b.build()
    }
}

/// The code `read_info` refuses the file's header with, if it does.
fn info_code(bytes: &[u8]) -> Option<&'static str> {
    let end = 8 + header_len(bytes.first_chunk().unwrap()) as usize;
    read_info(&bytes[8..end], bytes.len() as u64)
        .err()
        .map(|e| e.code())
}

#[track_caller]
fn code(parts: Parts) -> &'static str {
    match read_clip(&parts.build()) {
        Ok(_) => panic!("the file was accepted"),
        Err(e) => e.code(),
    }
}

/// Refused with `expected`, and by the header alone too.
#[track_caller]
fn header_fault(parts: Parts, expected: &str) {
    assert_eq!(
        info_code(&parts.clone().build()),
        Some(expected),
        "read_info"
    );
    assert_eq!(code(parts), expected);
}

/// Refused with E-FILE-VALUE for its data, which the header can't show.
#[track_caller]
fn value_fault(parts: Parts) {
    assert_eq!(info_code(&parts.clone().build()), None, "read_info");
    assert_eq!(code(parts), "E-FILE-VALUE");
}

#[test]
fn u44_the_base_file_loads() {
    let m = read_clip(&base().build()).unwrap();
    assert_eq!(m.len(), N);
    assert_eq!(info_code(&base().build()), None);
    // The second object's bone 0 is the clip's bone 2; the fourth weight is what's left.
    let skin = m.skin.unwrap();
    assert_eq!(skin.bones[3], [2; 4]);
    assert_eq!(skin.weights[0], [200, 55, 0, 0]);
}

#[test]
fn u44_unknown_keys_are_ignored() {
    let bytes = base()
        .meta("comment", "hello")
        .tensor("extra", "F64", &[1], vec![0; 8])
        .build();
    assert!(read_clip(&bytes).is_ok());
}

#[test]
fn u44_another_format_or_version() {
    assert_eq!(code(base().meta("format", "ftgs-if")), "E-FILE-FORMAT");
    header_fault(base().meta("version", "2"), "E-FILE-VERSION");
    assert!(read_clip(&base().meta("version", "1.4").build()).is_ok());
}

#[test]
fn u44_missing_keys() {
    for (key, _) in base().meta {
        let mut parts = base();
        parts.meta.retain(|(k, _)| *k != key);
        match key {
            // §1.2: the one optional key here; `render_conventions` is absent already.
            "producer" => assert!(read_clip(&parts.build()).is_ok()),
            "format" => assert_eq!(code(parts), "E-FILE-KEYS"),
            _ => header_fault(parts, "E-FILE-KEYS"),
        }
    }
    for (key, ..) in base().tensors {
        let mut parts = base();
        parts.tensors.retain(|t| t.0 != key);
        header_fault(parts, "E-FILE-KEYS");
    }
}

#[test]
fn u44_wrong_dtypes_and_shapes() {
    // Every tensor in a dtype of twice its width, then with one row too few.
    for (key, dtype, shape, bytes) in base().tensors {
        let wide = match dtype {
            "U8" => "U16",
            "U16" | "I16" => "F32",
            _ => "F64",
        };
        let twice = [bytes.clone(), bytes.clone()].concat();
        header_fault(base().tensor(key, wide, &shape, twice), "E-FILE-SHAPE");
        let mut short = shape.clone();
        short[0] -= 1;
        let kept = bytes[..bytes.len() / shape[0] * short[0]].to_vec();
        // One bone center fewer reads as fewer bones, so the bones' own tensors disagree.
        header_fault(base().tensor(key, dtype, &short, kept), "E-FILE-SHAPE");
    }
    header_fault(
        base().tensor("position", "U16", &[0, 3], vec![]),
        "E-FILE-SHAPE",
    );
}

#[test]
fn u44_one_frame_only() {
    let still = [32767i16, 0, 0, 0];
    let parts = base()
        .tensor("bone_position", "U16", &[1, 3, 3], vec![9; 18])
        .tensor("bone_rotation", "I16", &[1, 3, 4], i16s(&still.repeat(3)))
        .tensor("object_scale", "F32", &[1, 2], f32s(&[1.0; 2]));
    header_fault(parts, "E-FILE-SHAPE");
}

#[test]
fn u44_metadata_numbers() {
    for (key, values) in [
        ("tau0", ["zero", "nan", "inf"]),
        ("frame_rate", ["fast", "0", "-24"]),
        ("frame_rate", ["inf", "nan", ""]),
    ] {
        for value in values {
            header_fault(base().meta(key, value), "E-FILE-VALUE");
        }
    }
}

// Q-485: §1.2's frame rate is in frames per second, so τ is in seconds.
#[test]
fn u44_another_time_unit() {
    header_fault(base().meta("time_unit", "ms"), "E-FILE-VALUE");
}

#[test]
fn u44_bounds() {
    for key in [
        "position_bounds",
        "log_scale_bounds",
        "bone_position_bounds",
        "model_bounds",
        "content_bounds",
    ] {
        for value in [
            "[[-1, 1], [1, -1], [-1, 1]]", // lo > hi
            "[[-1, 1], [-1, 1]]",
            "[[-1, 1], [-1, 1], [-1, null]]",
            "[[-1, 1], [-1, 1], [-1, 1e99]]", // infinite in float32
            "wide",
        ] {
            header_fault(base().meta(key, value), "E-FILE-VALUE");
        }
        // lo = hi is a flat clip, not a fault.
        let flat = base().meta(key, "[[-1, 1], [-3, -3], [-1, 1]]");
        assert!(read_clip(&flat.build()).is_ok(), "{key}");
    }
}

#[test]
fn u44_objects() {
    for value in [
        "two",
        r#"[{"name": "a", "gaussians": 4}]"#,
        // The rows, then the bones, don't add up.
        r#"[{"name": "a", "gaussians": 3, "bones": 2}, {"name": "b", "gaussians": 2, "bones": 1}]"#,
        r#"[{"name": "a", "gaussians": 3, "bones": 1}, {"name": "b", "gaussians": 1, "bones": 1}]"#,
        // No bone.
        r#"[{"name": "a", "gaussians": 3, "bones": 3}, {"name": "b", "gaussians": 1, "bones": 0}]"#,
    ] {
        header_fault(base().meta("objects", value), "E-FILE-VALUE");
    }
    // A list of another length than `object_scale`'s rows.
    header_fault(base().meta("objects", "[]"), "E-FILE-SHAPE");
}

#[test]
fn u44_more_objects_or_bones_than_a_clip_holds() {
    // 65 objects of one bone and no row but the first's.
    let objects: Vec<String> = (0..65)
        .map(|i| {
            let n = if i == 0 { N } else { 0 };
            format!(r#"{{"name": "o{i}", "gaussians": {n}, "bones": 1}}"#)
        })
        .collect();
    let still = [32767i16, 0, 0, 0];
    let with = |objects: &str, o: usize, b: usize| {
        base()
            .meta("objects", objects)
            .edit("bones", |bytes| bytes.fill(0))
            .tensor("bone_center", "F32", &[b, 3], f32s(&vec![0.0; 3 * b]))
            .tensor("bone_position", "U16", &[2, b, 3], vec![0; 12 * b])
            .tensor(
                "bone_rotation",
                "I16",
                &[2, b, 4],
                i16s(&still.repeat(2 * b)),
            )
            .tensor("object_scale", "F32", &[2, o], f32s(&vec![1.0; 2 * o]))
    };
    let list = |n: usize| format!("[{}]", objects[..n].join(", "));
    assert!(read_clip(&with(&list(64), 64, 64).build()).is_ok());
    header_fault(with(&list(65), 65, 65), "E-FILE-VALUE");
    let one = |bones: usize| format!(r#"[{{"name": "a", "gaussians": {N}, "bones": {bones}}}]"#);
    assert!(read_clip(&with(&one(256), 1, 256).build()).is_ok());
    header_fault(with(&one(257), 1, 257), "E-FILE-VALUE");
}

#[test]
fn u44_a_bone_of_another_object() {
    // Row 3 is the second object's, which has one bone: its bone 1 would be no bone at all.
    value_fault(base().edit("bones", |b| b[4 * 3 + 2] = 1));
    // Row 0 is the first object's: its bone 2 would be the second object's bone 0.
    value_fault(base().edit("bones", |b| b[3] = 2));
}

#[test]
fn u44_weights_above_one() {
    value_fault(base().edit("weights", |w| w[..3].copy_from_slice(&[200, 55, 1])));
}

#[test]
fn u44_bone_rotations_of_half_the_norm() {
    let half = 32767 / 2; // norm 0.49998
    let set = |x: i16| {
        base().edit("bone_rotation", |b| {
            b[8 * 4..8 * 5].copy_from_slice(&i16s(&[0, x, 0, 0]));
        })
    };
    value_fault(set(half));
    value_fault(set(0));
    assert!(read_clip(&set(half + 2).build()).is_ok());
}

#[test]
fn u44_size_factors() {
    for x in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        value_fault(base().edit("object_scale", |b| {
            b[4..8].copy_from_slice(&x.to_le_bytes())
        }));
    }
}

#[test]
fn u44_numbers_that_are_not_finite() {
    value_fault(base().edit("bone_center", |b| {
        b[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    }));
    // A log scale whose exponential is infinite.
    value_fault(base().meta("log_scale_bounds", "[[0, 1000], [0, 1000], [0, 1000]]"));
}

/// The conventions block is reported after every other rule, as in an exchange model.
#[test]
fn u44_the_conventions_block_comes_last() {
    let parts = base().meta("render_conventions", "[]");
    header_fault(parts.clone(), "E-FILE-VALUE");
    let short = parts.tensor("opacity", "U8", &[N - 1], vec![1; N - 1]);
    header_fault(short, "E-FILE-SHAPE");
}
