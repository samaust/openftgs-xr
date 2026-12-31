// SPDX-License-Identifier: Apache-2.0

//! The skinned clip `ftgsxr-clip` v1 (§1.2; D-59 to D-65): its reader, its writer and its
//! header-only information (§1.5).

use std::collections::HashMap;

use glam::Vec3;
use safetensors::tensor::{Dtype, Metadata};

use super::container::{self, Container, TensorOut, check_tensor, f32_le, f32s_le, values};
use super::exchange::{check_format, finish, required};
use super::{SAFETENSORS_PREFIX, header_len, map_rows, sha256};
use crate::skin::{BoxRow, clip_boxes};
use crate::types::model::PARALLEL_ROWS;
use crate::types::skin::{U16_MAX, check_bounds, check_objects, pairs};
use crate::types::{
    Aabb, ClipObject, CoreError, Model, ModelInfo, ModelKind, RenderConventions, Skin, TimeSpan,
    Trim,
};

/// The `format` of a skinned clip.
pub(crate) const FORMAT: &str = "ftgsxr-clip";

/// One \[lo, hi\] pair per axis, as the file's bounds give them.
type Bounds = [[f32; 2]; 3];

/// The range of `color` (§1.2): the degree-0 SH coefficient.
const COLOR_BOUNDS: Bounds = [[-1.8, 1.8]; 3];
/// The clamp of `opacity` (§1.2).
const OPACITY_EPS: f64 = 1e-7;
/// The duration of a clip's rows in memory (§1.2), which no equation reads.
const DURATION: f64 = 1.0;
/// The largest value of a smallest-three code (10 bits).
const TURN_MAX: f64 = 1023.0;

/// What a clip's header tells, checked (§1.2). As in an exchange model, the conventions
/// block's own fault is held back until every other rule has passed.
pub(super) struct Header {
    n: usize,
    bones: usize,
    frames: u32,
    time: TimeSpan,
    frame_rate: f64,
    position_bounds: Bounds,
    log_scale_bounds: Bounds,
    bone_position_bounds: Bounds,
    model_bounds: Bounds,
    content_bounds: Bounds,
    objects: Vec<ClipObject>,
    producer: String,
    conventions: Result<RenderConventions, CoreError>,
}

/// Whether the file's header says `ftgsxr-clip`; false for anything that isn't a
/// safetensors file, which the other readers refuse in their own words.
pub(super) fn is_clip(bytes: &[u8]) -> bool {
    let Some(prefix) = bytes.first_chunk::<SAFETENSORS_PREFIX>() else {
        return false;
    };
    usize::try_from(header_len(prefix))
        .ok()
        .and_then(|len| bytes[SAFETENSORS_PREFIX..].get(..len))
        .and_then(|header| container::parse_header(header).ok())
        .is_some_and(|header| says_clip(&header))
}

/// Whether a parsed header's `format` is a clip's.
pub(super) fn says_clip(header: &Metadata) -> bool {
    header
        .metadata()
        .as_ref()
        .and_then(|m| m.get("format"))
        .is_some_and(|f| f == FORMAT)
}

/// Checks a clip's header in §1.2's order: format, version, the metadata keys, numbers,
/// bounds and objects, then the eleven tensors present (E-FILE-KEYS) with their dtype and
/// shape (E-FILE-SHAPE), then the objects' counts against them (E-FILE-VALUE).
pub(super) fn check_header(header: &Metadata) -> Result<Header, CoreError> {
    let meta = container::metadata(header);
    check_format(&meta, FORMAT)?;
    for key in [
        "time_unit",
        "tau0",
        "frame_rate",
        "position_bounds",
        "log_scale_bounds",
        "bone_position_bounds",
        "model_bounds",
        "content_bounds",
        "objects",
    ] {
        required(&meta, key)?;
    }
    let number = |key: &str| -> Result<f64, CoreError> {
        let text = required(&meta, key)?;
        text.parse::<f64>()
            .ok()
            .filter(|x| x.is_finite())
            .ok_or_else(|| CoreError::Value(format!("{key} = {text:?}")))
    };
    let (tau0, frame_rate) = (number("tau0")?, number("frame_rate")?);
    if frame_rate <= 0.0 {
        return Err(CoreError::Value(format!("frame_rate = {frame_rate}")));
    }
    let position_bounds = bounds(&meta, "position_bounds")?;
    let log_scale_bounds = bounds(&meta, "log_scale_bounds")?;
    let bone_position_bounds = bounds(&meta, "bone_position_bounds")?;
    let model_bounds = bounds(&meta, "model_bounds")?;
    let content_bounds = bounds(&meta, "content_bounds")?;
    let objects = objects_from_json(required(&meta, "objects")?)?;

    let info = |key: &str| {
        header
            .info(key)
            .ok_or_else(|| CoreError::Keys(key.to_owned()))
    };
    for key in [
        "position",
        "scale",
        "rotation",
        "opacity",
        "color",
        "bones",
        "weights",
        "bone_center",
        "bone_position",
        "bone_rotation",
        "object_scale",
    ] {
        info(key)?;
    }
    // N, B and F come from the tensors that carry them alone.
    let count = |key: &str, least: usize, name: &str| -> Result<usize, CoreError> {
        let shape = &info(key)?.shape;
        match shape.first() {
            Some(&count) if count >= least => Ok(count),
            _ => Err(CoreError::Shape(format!(
                "{key} has shape {shape:?}, expected {name} ≥ {least}"
            ))),
        }
    };
    let n = count("position", 1, "N")?;
    let b = count("bone_center", 1, "B")?;
    let f = count("bone_position", 2, "F")?;
    let o = objects.len();
    let tensors: [(&str, Dtype, &[usize]); 11] = [
        ("position", Dtype::U16, &[n, 3]),
        ("scale", Dtype::U8, &[n, 3]),
        ("rotation", Dtype::U32, &[n]),
        ("opacity", Dtype::U8, &[n]),
        ("color", Dtype::U8, &[n, 3]),
        ("bones", Dtype::U8, &[n, 4]),
        ("weights", Dtype::U8, &[n, 3]),
        ("bone_center", Dtype::F32, &[b, 3]),
        ("bone_position", Dtype::U16, &[f, b, 3]),
        ("bone_rotation", Dtype::I16, &[f, b, 4]),
        ("object_scale", Dtype::F32, &[f, o]),
    ];
    for (key, dtype, shape) in tensors {
        check_tensor(key, info(key)?, dtype, shape)?;
    }
    let frames =
        u32::try_from(f).map_err(|_| CoreError::Shape(format!("bone_position has {f} frames")))?;
    check_objects(&objects, n, b)?;

    let time_unit = required(&meta, "time_unit")?.to_owned();
    // Q-485
    if time_unit != "s" {
        return Err(CoreError::Value(format!("time_unit is {time_unit}, not s")));
    }

    let conventions = match meta.get("render_conventions") {
        None => Ok(RenderConventions::default()),
        Some(json) => RenderConventions::from_json(json),
    };
    Ok(Header {
        n,
        bones: b,
        frames,
        time: TimeSpan {
            tau0,
            tau1: tau0 + f64::from(frames - 1) / frame_rate,
            time_unit,
        },
        frame_rate,
        position_bounds,
        log_scale_bounds,
        bone_position_bounds,
        model_bounds,
        content_bounds,
        objects,
        producer: meta.get("producer").cloned().unwrap_or_default(),
        conventions,
    })
}

impl Header {
    /// The clip's kind (§2.1 `ModelKind::Clip`).
    fn kind(&self) -> ModelKind {
        ModelKind::Clip {
            frame_rate: self.frame_rate,
            frames: self.frames,
        }
    }

    /// The header-only information (§1.5): `read_info`'s reply for a clip.
    pub(super) fn info(self, file_bytes: u64) -> Result<ModelInfo, CoreError> {
        Ok(ModelInfo {
            n: self.n as u64,
            sh_degree: 0,
            kind: self.kind(),
            time: self.time,
            producer: self.producer,
            conventions: self.conventions?,
            file_bytes,
        })
    }
}

/// The metadata entry `key` as three \[lo, hi\] pairs, finite and lo ≤ hi (E-FILE-VALUE).
fn bounds(meta: &HashMap<String, String>, key: &str) -> Result<Bounds, CoreError> {
    let text = required(meta, key)?;
    let pairs: [[f64; 2]; 3] =
        serde_json::from_str(text).map_err(|_| CoreError::Value(format!("{key} = {text}")))?;
    let bounds = pairs.map(|pair| pair.map(|x| x as f32));
    check_bounds(key, &bounds)?;
    Ok(bounds)
}

/// An entry of the metadata's `objects` (§1.2); unknown keys are ignored.
#[derive(serde::Deserialize, serde::Serialize)]
struct ObjectEntry {
    name: String,
    gaussians: u32,
    bones: u32,
}

fn objects_from_json(text: &str) -> Result<Vec<ClipObject>, CoreError> {
    let entries: Vec<ObjectEntry> =
        serde_json::from_str(text).map_err(|e| CoreError::Value(format!("objects ({e})")))?;
    Ok(entries
        .into_iter()
        .map(|e| ClipObject {
            name: e.name,
            gaussians: e.gaussians,
            bones: e.bones,
        })
        .collect())
}

/// Reads a skinned clip `ftgsxr-clip` v1 (§1.2): the container, the header, the tensors,
/// then `Model::validate`, reporting the first rule broken with its E-FILE code; unknown
/// tensors and metadata keys are ignored. The model is of degree 0 and holds the rest
/// values, decoded in float64 and rounded once; its `skin` holds the bones and the motion as
/// stored, the bone indices counted over all objects. `identity` is the SHA-256 of `bytes`
/// (D-40).
pub fn read_clip(bytes: &[u8]) -> Result<Model, CoreError> {
    let (identity, model) = rayon::join(|| sha256(bytes), || decode(bytes));
    let mut model = model?;
    model.identity = identity;
    Ok(model)
}

fn decode(bytes: &[u8]) -> Result<Model, CoreError> {
    let file = Container::parse(bytes)?;
    let h = check_header(file.header())?;
    let tensor = |key: &str| {
        file.bytes(
            file.header()
                .info(key)
                .expect("invariant: presence checked by check_header"),
        )
    };
    let n = h.n;
    let weights = values(tensor("weights"), bytes_of::<3>);
    if let Some(i) = weights.iter().position(|w| sum(w) > 255) {
        return Err(CoreError::Value(format!(
            "weights[{i}] = {:?} add up to more than 255",
            weights[i]
        )));
    }
    let skin = Skin {
        bones: global_bones(&values(tensor("bones"), bytes_of::<4>), &h.objects)?,
        weights: weights
            .iter()
            .map(|w| [w[0], w[1], w[2], (255 - sum(w)) as u8])
            .collect(),
        center: values(tensor("bone_center"), f32s_le::<3>),
        position: values(tensor("bone_position"), |b| {
            std::array::from_fn(|i| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]))
        }),
        rotation: values(tensor("bone_rotation"), |b| {
            std::array::from_fn(|i| i16::from_le_bytes([b[2 * i], b[2 * i + 1]]))
        }),
        object_scale: values(tensor("object_scale"), f32_le),
        position_bounds: h.bone_position_bounds,
        model_bounds: aabb(&h.model_bounds),
        content_bounds: aabb(&h.content_bounds),
        frame_rate: h.frame_rate,
        frames: h.frames,
        objects: h.objects.clone(),
    };
    debug_assert_eq!(skin.center.len(), h.bones);
    let rotation = values(tensor("rotation"), |b| {
        u32::from_le_bytes(b.try_into().expect("invariant: chunks of 4 bytes"))
    });
    let parallel = n >= PARALLEL_ROWS;
    let color = map_rows(parallel, &values(tensor("color"), bytes_of::<3>), |k| {
        dequantize(k.map(u32::from), &COLOR_BOUNDS, U8_MAX).map(|x| x as f32)
    });
    let mut model = Model {
        position: map_rows(
            parallel,
            &values(tensor("position"), |b| {
                std::array::from_fn::<u16, 3, _>(|i| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]))
            }),
            |k| rest_position(*k, &h.position_bounds),
        ),
        time_center: vec![h.time.tau0; n],
        duration: vec![DURATION; n],
        velocity: vec![[0.0; 3]; n],
        scale: map_rows(parallel, &values(tensor("scale"), bytes_of::<3>), |k| {
            rest_scale(*k, &h.log_scale_bounds)
        }),
        rotation: map_rows(parallel, &rotation, |&k| unpack_rotation(k)),
        opacity: tensor("opacity").iter().map(|&k| opacity(k)).collect(),
        sh: color.into_flattened(),
        sh_degree: 0,
        kind: h.kind(),
        time: h.time,
        conventions: RenderConventions::default(),
        producer: h.producer,
        identity: [0; 32],
        skin: Some(skin),
    };
    finish(&mut model, h.conventions)?;
    Ok(model)
}

/// The rows' bone indices counted over all objects; an index at or above its object's bone
/// count is E-FILE-VALUE. The objects' counts have been checked against the rows.
fn global_bones(own: &[[u8; 4]], objects: &[ClipObject]) -> Result<Vec<[u16; 4]>, CoreError> {
    let mut out = Vec::with_capacity(own.len());
    let mut first = 0u32;
    for object in objects {
        let rows = out.len()..out.len() + object.gaussians as usize;
        for (i, row) in rows.clone().zip(&own[rows]) {
            if row.iter().any(|&j| u32::from(j) >= object.bones) {
                return Err(CoreError::Value(format!(
                    "bones[{i}] = {row:?} in {:?}, which has {} bones",
                    object.name, object.bones
                )));
            }
            // At most 64 objects of 256 bones: every index fits.
            out.push(row.map(|j| (first + u32::from(j)) as u16));
        }
        first += object.bones;
    }
    Ok(out)
}

/// The model as `ftgsxr-clip` v1 bytes (§1.2). The model is validated first, its E-FILE
/// code returned; a model without `skin` is E-FILE-FORMAT. The bones and the motion are
/// written as they are. The rest values are rounded to the nearest code: positions and
/// log scales over their own ranges, colors over \[−1.8, 1.8\] and clamped to it. Color is
/// degree 0, so nothing else is lost. `model_bounds` and `content_bounds` are computed here
/// from the values as written (E10 as E19 reads it), not taken from the skin. `identity`,
/// the rows' time centers and durations are not part of the file.
// Q-485
pub fn write_clip(model: &Model) -> Result<Vec<u8>, CoreError> {
    let skin = model
        .skin
        .as_ref()
        .ok_or_else(|| CoreError::Format("a model without bones, not a clip".to_owned()))?;
    model.validate()?;
    let n = model.len();
    let (b, o) = (skin.center.len(), skin.objects.len());
    let parallel = n >= PARALLEL_ROWS;

    let position_bounds = range(model.position.iter().copied());
    let position = map_rows(parallel, &model.position, |p| {
        quantize(p.map(f64::from), &position_bounds, U16_MAX).map(|k| k as u16)
    });
    let ln = |s: &[f32; 3]| s.map(|x| f64::from(x).ln());
    let log_scale_bounds = range(model.scale.iter().map(|s| ln(s).map(|x| x as f32)));
    let scale = map_rows(parallel, &model.scale, |s| {
        quantize(ln(s), &log_scale_bounds, U8_MAX).map(|k| k as u8)
    });
    let opacities: Vec<u8> = model
        .opacity
        .iter()
        .map(|&x| (f64::from(x) * 255.0).round() as u8)
        .collect();
    let color: Vec<[u8; 3]> = model
        .sh
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| quantize(c.map(f64::from), &COLOR_BOUNDS, U8_MAX).map(|k| k as u8))
        .collect();
    let mut own_bones = Vec::with_capacity(n);
    let (mut row, mut first) = (0usize, 0u16);
    for object in &skin.objects {
        let end = row + object.gaussians as usize;
        own_bones.extend(
            skin.bones[row..end]
                .iter()
                .map(|r| r.map(|j| (j - first) as u8)),
        );
        (row, first) = (end, first + object.bones as u16);
    }
    let weights: Vec<[u8; 3]> = skin.weights.iter().map(|w| [w[0], w[1], w[2]]).collect();

    let (model_bounds, content_bounds) = clip_boxes(
        skin,
        model.conventions.alpha_skip,
        &Trim::default(),
        n,
        |i| BoxRow {
            position: Vec3::from_array(rest_position(position[i], &position_bounds)),
            scale: Vec3::from_array(rest_scale(scale[i], &log_scale_bounds)).max_element(),
            opacity: opacity(opacities[i]),
            bones: skin.bones[i],
            weights: skin.weights[i],
        },
    )
    .expect("invariant: a valid clip has a row and no trim drops it");

    let objects: Vec<ObjectEntry> = skin
        .objects
        .iter()
        .map(|o| ObjectEntry {
            name: o.name.clone(),
            gaussians: o.gaussians,
            bones: o.bones,
        })
        .collect();
    let metadata = [
        ("format", FORMAT.to_owned()),
        ("version", "1".to_owned()),
        ("time_unit", model.time.time_unit.clone()),
        ("tau0", format!("{:?}", model.time.tau0)),
        ("frame_rate", format!("{:?}", skin.frame_rate)),
        ("position_bounds", bounds_json(&position_bounds)),
        ("log_scale_bounds", bounds_json(&log_scale_bounds)),
        ("bone_position_bounds", bounds_json(&skin.position_bounds)),
        ("model_bounds", bounds_json(&pairs(&model_bounds))),
        ("content_bounds", bounds_json(&pairs(&content_bounds))),
        (
            "objects",
            serde_json::to_string(&objects).expect("invariant: names and counts serialize"),
        ),
        ("producer", model.producer.clone()),
        ("render_conventions", model.conventions.to_json()),
    ];
    let f = skin.frames as usize;
    let rotation = map_rows(parallel, &model.rotation, |q| pack_rotation(*q));
    // The widest dtypes first, so that every tensor is aligned.
    let tensors: [TensorOut<'_>; 11] = [
        (
            "bone_center",
            "F32",
            vec![b, 3],
            le_bytes(skin.center.as_flattened(), f32::to_le_bytes),
        ),
        (
            "object_scale",
            "F32",
            vec![f, o],
            le_bytes(&skin.object_scale, f32::to_le_bytes),
        ),
        (
            "rotation",
            "U32",
            vec![n],
            le_bytes(&rotation, u32::to_le_bytes),
        ),
        (
            "bone_position",
            "U16",
            vec![f, b, 3],
            le_bytes(skin.position.as_flattened(), u16::to_le_bytes),
        ),
        (
            "bone_rotation",
            "I16",
            vec![f, b, 4],
            le_bytes(skin.rotation.as_flattened(), i16::to_le_bytes),
        ),
        (
            "position",
            "U16",
            vec![n, 3],
            le_bytes(position.as_flattened(), u16::to_le_bytes),
        ),
        ("bones", "U8", vec![n, 4], own_bones.into_flattened()),
        ("color", "U8", vec![n, 3], color.into_flattened()),
        ("opacity", "U8", vec![n], opacities),
        ("scale", "U8", vec![n, 3], scale.into_flattened()),
        ("weights", "U8", vec![n, 3], weights.into_flattened()),
    ];
    Ok(container::write(&metadata, &tensors))
}

// §1.2's codes: an unsigned value k of b bits over [lo, hi] means lo + (hi − lo)·k/(2ᵇ − 1).

const U8_MAX: f64 = 255.0;

/// The values three codes stand for.
fn dequantize(k: [u32; 3], bounds: &Bounds, max: f64) -> [f64; 3] {
    std::array::from_fn(|a| {
        let [lo, hi] = bounds[a].map(f64::from);
        lo + (hi - lo) * f64::from(k[a]) / max
    })
}

/// The nearest codes of three values, clamped to the bounds; 0 where lo = hi.
fn quantize(x: [f64; 3], bounds: &Bounds, max: f64) -> [u32; 3] {
    std::array::from_fn(|a| {
        let [lo, hi] = bounds[a].map(f64::from);
        if hi > lo {
            ((x[a] - lo) / (hi - lo) * max).round().clamp(0.0, max) as u32
        } else {
            0
        }
    })
}

/// The range of the values on each axis.
fn range(points: impl Iterator<Item = [f32; 3]>) -> Bounds {
    points.fold([[f32::INFINITY, f32::NEG_INFINITY]; 3], |b, p| {
        std::array::from_fn(|a| [b[a][0].min(p[a]), b[a][1].max(p[a])])
    })
}

fn rest_position(k: [u16; 3], bounds: &Bounds) -> [f32; 3] {
    dequantize(k.map(u32::from), bounds, U16_MAX).map(|x| x as f32)
}

fn rest_scale(k: [u8; 3], bounds: &Bounds) -> [f32; 3] {
    dequantize(k.map(u32::from), bounds, U8_MAX).map(|x| x.exp() as f32)
}

fn opacity(k: u8) -> f32 {
    (f64::from(k) / 255.0).clamp(OPACITY_EPS, 1.0 - OPACITY_EPS) as f32
}

/// The rotation (w, x, y, z) a smallest-three code stands for (§1.2): bits 30–31 name the
/// dropped component, which is positive and makes the norm 1.
fn unpack_rotation(k: u32) -> [f32; 4] {
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let part = |shift: u32| f64::from((k >> shift) & 0x3ff) / TURN_MAX * 2.0 * half - half;
    let rest = [part(20), part(10), part(0)];
    let dropped = (1.0 - rest.iter().map(|x| x * x).sum::<f64>())
        .max(0.0)
        .sqrt();
    let index = (k >> 30) as usize;
    let mut others = rest.into_iter();
    std::array::from_fn(|i| {
        let x = if i == index {
            Some(dropped)
        } else {
            others.next()
        };
        x.expect("invariant: three others beside the dropped component") as f32
    })
}

/// The smallest-three code of a rotation (w, x, y, z), of any norm above 0: the component
/// largest in magnitude is dropped, the first of equal ones.
fn pack_rotation(q: [f32; 4]) -> u32 {
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let q = q.map(f64::from);
    let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    let index = (1..4).fold(
        0,
        |best, i| if q[i].abs() > q[best].abs() { i } else { best },
    );
    let unit = norm.copysign(q[index]); // the dropped component becomes positive
    (0..4)
        .filter(|&i| i != index)
        .fold(index as u32, |code, i| {
            let k = ((q[i] / unit + half) / (2.0 * half) * TURN_MAX).round();
            code << 10 | k.clamp(0.0, TURN_MAX) as u32
        })
}

/// Three \[lo, hi\] pairs as §1.2's JSON array, each number the float32 exactly.
fn bounds_json(bounds: &Bounds) -> String {
    let wide = bounds.map(|pair| pair.map(f64::from));
    serde_json::to_string(&wide).expect("invariant: finite numbers serialize")
}

fn aabb(bounds: &Bounds) -> Aabb {
    Aabb {
        min: Vec3::from_array(bounds.map(|[lo, _]| lo)),
        max: Vec3::from_array(bounds.map(|[_, hi]| hi)),
    }
}

fn sum(w: &[u8; 3]) -> u32 {
    w.iter().map(|&x| u32::from(x)).sum()
}

fn bytes_of<const K: usize>(b: &[u8]) -> [u8; K] {
    b.try_into().expect("invariant: chunks of K bytes")
}

/// The values' little-endian bytes, `to_le` giving one value's.
fn le_bytes<T: Copy, const K: usize>(values: &[T], to_le: fn(T) -> [u8; K]) -> Vec<u8> {
    values.iter().flat_map(|&x| to_le(x)).collect()
}
