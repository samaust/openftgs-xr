// SPDX-License-Identifier: Apache-2.0

//! The `ftgs-if` v1 writer of `import` and `export` (§1.2, §1.7, openftgs §2.2, openftgs
//! `io.write_exchange`; Q-65, Q-72).

use std::fs;
use std::io::Write;
use std::path::Path;

use crate::loader::container::{self, TensorOut};
use crate::types::{CoreError, Model};

/// The model as `ftgs-if` v1 bytes (§1.2), the arrays written as they are, unchecked, and
/// the producer as `model.producer` gives it. The header is compact JSON: `__metadata__`
/// first, with `format` = `ftgs-if`, `version` = `1`, `sh_degree`, `time_unit`, `tau0` and
/// `tau1` as shortest round-trip decimals, `producer` (written even when empty) and
/// `render_conventions` = `RenderConventions::to_json`, in that order; then the eight
/// tensors of §1.2's table, float64 first, then by name, their data in the same order. The
/// bytes depend on the model alone; `identity` and `kind` are not part of the file.
// Q-72
pub fn encode_exchange(model: &Model) -> Vec<u8> {
    encode(model, &model.producer)
}

/// Writes the model as a `ftgs-if` v1 file at `path` (§1.2, §1.7), as openftgs's
/// `io.write_exchange` writes one: the model is validated first (`Model::validate`, its
/// E-FILE code), then written as `encode_exchange` gives it, with the producer
/// `openftgs-xr <version>` in place of `model.producer`. The file is written to a temporary
/// sibling `.<name>.tmp-<pid>` renamed over `path`, so a failed write leaves the old file,
/// or none, and no temporary; an I/O failure is `CoreError::Io` (E-IO).
// Q-65, Q-72
pub fn write_exchange(path: &Path, model: &Model) -> Result<(), CoreError> {
    model.validate()?;
    let producer = format!("openftgs-xr {}", env!("CARGO_PKG_VERSION"));
    let bytes = encode(model, &producer);
    let name = path
        .file_name()
        .ok_or_else(|| {
            CoreError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("{} names no file", path.display()),
            ))
        })?
        .to_string_lossy();
    let temporary = path.with_file_name(format!(".{name}.tmp-{}", std::process::id()));
    let written = fs::File::create(&temporary)
        .and_then(|mut f| f.write_all(&bytes).and_then(|()| f.sync_all()))
        .and_then(|()| fs::rename(&temporary, path));
    if written.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    Ok(written?)
}

/// `encode_exchange` with the given producer.
fn encode(model: &Model, producer: &str) -> Vec<u8> {
    let n = model.position.len();
    let k = (usize::from(model.sh_degree) + 1).pow(2);
    let t = &model.time;
    let metadata = [
        ("format", "ftgs-if".to_owned()),
        ("version", "1".to_owned()),
        ("sh_degree", model.sh_degree.to_string()),
        ("time_unit", t.time_unit.clone()),
        ("tau0", format!("{:?}", t.tau0)),
        ("tau1", format!("{:?}", t.tau1)),
        ("producer", producer.to_owned()),
        ("render_conventions", model.conventions.to_json()),
    ];
    // Float64 first, so that every tensor is aligned to its dtype.
    let tensors: [TensorOut<'_>; 8] = [
        ("duration", "F64", vec![n], f64_bytes(&model.duration)),
        ("time_center", "F64", vec![n], f64_bytes(&model.time_center)),
        ("opacity", "F32", vec![n], f32_bytes(&model.opacity)),
        (
            "position",
            "F32",
            vec![n, 3],
            f32_bytes(model.position.as_flattened()),
        ),
        (
            "rotation",
            "F32",
            vec![n, 4],
            f32_bytes(model.rotation.as_flattened()),
        ),
        (
            "scale",
            "F32",
            vec![n, 3],
            f32_bytes(model.scale.as_flattened()),
        ),
        ("sh", "F32", vec![n, k, 3], f32_bytes(&model.sh)),
        (
            "velocity",
            "F32",
            vec![n, 3],
            f32_bytes(model.velocity.as_flattened()),
        ),
    ];
    container::write(&metadata, &tensors)
}

/// Float32 values as little-endian bytes (§1.2).
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    if cfg!(target_endian = "little") {
        bytemuck::cast_slice(values).to_vec()
    } else {
        values.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
}

/// Float64 values as little-endian bytes (§1.2).
fn f64_bytes(values: &[f64]) -> Vec<u8> {
    if cfg!(target_endian = "little") {
        bytemuck::cast_slice(values).to_vec()
    } else {
        values.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
}
