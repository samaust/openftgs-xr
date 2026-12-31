// SPDX-License-Identifier: Apache-2.0

//! The headless commands (§1.7, §2.1 `ftgsxr_app::headless`): `render`, `info`,
//! `validate`, `import`, `export` and `bench` (Q-67), and their errors with §1.15's codes and the exit
//! codes 2 and 3.

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use ftgsxr_core::{
    CoreError, InfoReply, Model, ModelInfo, ModelKind, Pose, RenderConventions, RenderItem,
    RenderRequest, checkpoint_dir, info_json, open_model, read_request, sha256, write_exchange,
    write_renders,
};
use ftgsxr_render::{HeadlessRenderer, ModelId, QualityTier, RenderError, SortMode};

use crate::benchmark::json;

mod bench;
// Q-67, Q-406
pub use bench::{BenchReport, cmd_bench, cmd_bench_on, compare_bench_file};
mod sort_check;
// Q-146
pub use sort_check::sort_check;

/// A headless command's failure (§1.7, §1.15). `Input` and `Environment` carry their
/// cause's §1.15 code in the message's leading `E-…: ` prefix (Q-64).
#[derive(Clone, Debug, PartialEq)]
pub enum HeadlessError {
    /// Invalid input: a model or request that fails validation or cannot be read or written.
    Input(String),
    /// A numerical failure: a non-finite render (E-NUMERIC).
    Numeric(String),
    /// The environment lacks what the command needs (no GPU adapter, say).
    Environment(String),
}

/// Every code of §1.15's table, to recognize a message's prefix.
const CODES: &[&str] = &[
    "E-FILE-FORMAT",
    "E-FILE-VERSION",
    "E-FILE-KEYS",
    "E-FILE-SHAPE",
    "E-FILE-VALUE",
    "E-FILE-SINGLE",
    "E-FILE-SH",
    "E-FILE-CHECKSUM",
    "E-NET-CHECKSUM",
    "E-IO",
    "E-JSON",
    "E-SCENE-FORMAT",
    "E-GPU-SHADER",
    "E-REQ-UNIT",
    "E-REQ-DEGREE",
    "E-MEM-BUDGET",
    "E-NET-FETCH",
    "E-NET-LISTING",
    "E-GPU-ADAPTER",
    "E-GPU-LOST",
    "E-XR-RUNTIME",
    "E-XR-LOST",
    "E-XR-PERMISSION",
    "E-XR-UNSUPPORTED",
    "E-AUDIO",
    "E-SCENE-MISSING",
    "E-SETTINGS",
    "E-NUMERIC",
];

/// The §1.15 code at the head of `message` (`<code>: …`) and the rest, if it has one.
fn split_code(message: &str) -> Option<(&'static str, &str)> {
    let (head, rest) = message.split_once(':')?;
    let code = CODES.iter().find(|c| **c == head)?;
    Some((code, rest.trim_start()))
}

impl HeadlessError {
    /// The error's §1.15 code (Q-64): the message's prefix for `Input` and `Environment`,
    /// E-NUMERIC for `Numeric`. A message without a §1.15 prefix falls back to
    /// E-FILE-FORMAT for `Input` and E-GPU-ADAPTER for `Environment` (Q-75).
    // Q-64, Q-75
    pub fn code(&self) -> &'static str {
        match self {
            HeadlessError::Input(m) => split_code(m).map_or("E-FILE-FORMAT", |(c, _)| c),
            HeadlessError::Environment(m) => split_code(m).map_or("E-GPU-ADAPTER", |(c, _)| c),
            HeadlessError::Numeric(_) => "E-NUMERIC",
        }
    }

    /// The text shown to the user (§1.15's user-text column, Q-64): the message without its
    /// code prefix, or for `Numeric` §1.15's "Render produced invalid values" with the
    /// detail in parentheses.
    // Q-64
    pub fn user_text(&self) -> String {
        match self {
            HeadlessError::Input(m) | HeadlessError::Environment(m) => split_code(m)
                .map_or(m.as_str(), |(_, rest)| rest)
                .to_owned(),
            HeadlessError::Numeric(d) if d.is_empty() => {
                "Render produced invalid values".to_owned()
            }
            HeadlessError::Numeric(d) => format!("Render produced invalid values ({d})"),
        }
    }
}

impl fmt::Display for HeadlessError {
    /// `<code>: <user text>`, the line the command line prints.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code(), self.user_text())
    }
}

impl std::error::Error for HeadlessError {}

/// The command line's exit code for `e` (§1.7, §1.15): 2 for `Input` and `Environment`,
/// 3 for `Numeric`.
pub fn exit_code(e: &HeadlessError) -> i32 {
    match e {
        HeadlessError::Input(_) | HeadlessError::Environment(_) => 2,
        HeadlessError::Numeric(_) => 3,
    }
}

/// `ftgsxr render MODEL REQUEST.json OUT.safetensors [--tier TIER]` (§1.7): answers a
/// `ftgs-render-request` headless. It reads the request and the model (any §1.2 input),
/// checks the request against the model (E-REQ-UNIT, E-REQ-DEGREE; exit 2) before it opens
/// the GPU, renders each item through `HeadlessRenderer` in `tier` at its timestamp from
/// its camera, at the identity pose, with the request's background and SH degree (`None`
/// is the model's L), and writes `out` as `ftgs-renders` with `producer` = `openftgs-xr
/// <version> (<GPU adapter name>)` and `request_sha256` = the SHA-256 of the request
/// file's bytes. The file is written once every item has rendered, so a failure, a
/// non-finite render among them (E-NUMERIC, exit 3), writes no file (Q-90). A convention
/// rendered as openftgs's instead (E6, D-39) is printed to standard error as
/// `ftgsxr: warning: <model>: <text>` before the render (Q-110). A model over the tier's
/// budget is refused with E-MEM-BUDGET, §1.15's text followed by ` (N = <n>)` (Q-117).
// Q-90, Q-86, Q-117
pub fn cmd_render(
    model: &Path,
    request: &Path,
    out: &Path,
    tier: QualityTier,
    version: &str,
) -> Result<(), HeadlessError> {
    let (req, loaded) = checked_request(model, request)?;
    let (mut renderer, id) = renderer_with(model, &loaded, tier, req.sh_degree)?;
    let renders = req
        .items
        .iter()
        .map(|item| {
            renderer
                .render(
                    &[(id, Pose::IDENTITY)],
                    &item.camera,
                    item.timestamp,
                    req.background,
                )
                .map(|image| (item.id.clone(), image))
                .map_err(|e| item_error(model, &item.id, e))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let producer = format!("openftgs-xr {version} ({})", renderer.adapter_name());
    write_renders(out, &renders, &producer, req.sha256).map_err(|e| core_input(out, &e))
}

/// R-9 on the device (§3.2, Q-414): `cmd_render` for a request whose items come in left
/// and right pairs (`<id>L` immediately followed by `<id>R` at one τ, R-9's `R9_<P>`
/// requests, Q-415), each pair rendered by `HeadlessRenderer::render_stereo` with `sort`
/// in `tier`, both eyes at the identity pose. It makes `cmd_render`'s checks, refuses a
/// request whose items do not pair before the GPU (E-FILE-VALUE, Q-426), and writes
/// `out` as `ftgs-renders` in the request's order with the same producer and
/// `request_sha256`, once every pair has rendered (Q-90). It serves the device run only:
/// `ftgsxr render` has no option for it.
// Q-414, Q-426, Q-90
pub fn cmd_render_stereo(
    model: &Path,
    request: &Path,
    out: &Path,
    tier: QualityTier,
    sort: SortMode,
    version: &str,
) -> Result<(), HeadlessError> {
    let (req, loaded) = checked_request(model, request)?;
    let pairs = eye_pairs(&req.items)
        .map_err(|why| core_input(request, &CoreError::Value(format!("items = {why}"))))?;
    let (mut renderer, id) = renderer_with(model, &loaded, tier, req.sh_degree)?;
    let mut renders = Vec::with_capacity(req.items.len());
    for [left, right] in pairs {
        let eyes = [left.camera, right.camera];
        let [l, r] = renderer
            .render_stereo(
                &[(id, Pose::IDENTITY)],
                &eyes,
                left.timestamp,
                req.background,
                sort,
            )
            .map_err(|e| item_error(model, &left.id, e))?;
        renders.push((left.id.clone(), l));
        renders.push((right.id.clone(), r));
    }
    let producer = format!("openftgs-xr {version} ({})", renderer.adapter_name());
    write_renders(out, &renders, &producer, req.sha256).map_err(|e| core_input(out, &e))
}

/// The items in left and right pairs (Q-415): `<x>L` immediately followed by `<x>R`, at one
/// timestamp; otherwise why not (Q-426).
// Q-426
fn eye_pairs(items: &[RenderItem]) -> Result<Vec<[&RenderItem; 2]>, String> {
    if !items.len().is_multiple_of(2) {
        return Err(format!("{} items, not left and right pairs", items.len()));
    }
    items
        .chunks(2)
        .map(|pair| {
            let (l, r) = (&pair[0], &pair[1]);
            let stems = (l.id.strip_suffix('L'), r.id.strip_suffix('R'));
            match stems {
                (Some(a), Some(b)) if a == b => {}
                _ => return Err(format!("{:?} then {:?}, not <id>L then <id>R", l.id, r.id)),
            }
            if l.timestamp != r.timestamp {
                return Err(format!(
                    "{:?} at {} and {:?} at {}, not one time",
                    l.id, l.timestamp, r.id, r.timestamp
                ));
            }
            Ok([l, r])
        })
        .collect()
}

/// A render's request read and checked against its model before the GPU (§1.7, Q-90):
/// E-REQ-UNIT and E-REQ-DEGREE (exit 2), then the convention warnings on standard error
/// (Q-110).
fn checked_request(model: &Path, request: &Path) -> Result<(RenderRequest, Model), HeadlessError> {
    let bytes = fs::read(request).map_err(|e| input_error(request, e))?;
    let req = read_request(&bytes).map_err(|e| core_input(request, &e))?;
    let loaded = load(model)?;
    if req.time_unit != loaded.time.time_unit {
        return Err(core_input(
            request,
            &CoreError::RequestUnit {
                request: req.time_unit,
                model: loaded.time.time_unit,
            },
        ));
    }
    if let Some(degree) = req.sh_degree.filter(|&d| d > loaded.sh_degree) {
        // Q-64: no `CoreError` carries E-REQ-DEGREE, so the code is the message's prefix.
        return Err(HeadlessError::Input(format!(
            "E-REQ-DEGREE: {}: Request degree {degree}, model degree {}",
            request.display(),
            loaded.sh_degree
        )));
    }
    // Q-110, D-39: the command line's warning lines (§1.7).
    for w in loaded.conventions.warnings() {
        eprintln!("ftgsxr: warning: {}: {w}", model.display());
    }
    Ok((req, loaded))
}

/// A headless renderer of `tier` with `loaded` uploaded at `sh_degree`; a refusal over the
/// budget gives N (Q-117).
fn renderer_with(
    model: &Path,
    loaded: &Model,
    tier: QualityTier,
    sh_degree: Option<u8>,
) -> Result<(HeadlessRenderer, ModelId), HeadlessError> {
    let mut renderer = HeadlessRenderer::new(tier).map_err(|e| render_error(model, e))?;
    let id = renderer
        .load(loaded, sh_degree)
        .map_err(|e| with_n(render_error(model, e), loaded.len()))?;
    Ok((renderer, id))
}

/// An item's render failure: a non-finite render names the item (E-NUMERIC, exit 3).
fn item_error(model: &Path, id: &str, e: RenderError) -> HeadlessError {
    match e {
        RenderError::NonFinite => HeadlessError::Numeric(format!("item {id}")),
        other => render_error(model, other),
    }
}

/// A render-layer failure as a `HeadlessError` (Q-90): a core error on the model as
/// `core_input`, a non-finite render as `Numeric`, every GPU condition as `Environment`
/// with its §1.15 code (all exit 2, §1.15).
// Q-90, Q-64
fn render_error(model: &Path, e: RenderError) -> HeadlessError {
    match e {
        RenderError::Core(core) => core_input(model, &core),
        RenderError::NonFinite => HeadlessError::Numeric(String::new()),
        other => HeadlessError::Environment(format!("{}: {}", other.code(), other.user_text())),
    }
}

/// `e` with the refused model's N after §1.15's text when it is E-MEM-BUDGET, so the
/// refusal gives N and the bytes (§1.2 load option 4, D-13); any other error unchanged.
// Q-117
fn with_n(e: HeadlessError, n: usize) -> HeadlessError {
    match e {
        HeadlessError::Environment(m) if e.code() == "E-MEM-BUDGET" => {
            HeadlessError::Environment(format!("{m} (N = {n})"))
        }
        other => other,
    }
}

/// `ftgsxr info [--json]` (§1.7): the adapter reply of openftgs §3.3's contract, with name
/// `openftgs-xr`, the given version, no query kinds, the rasterizer `openftgs-xr
/// wgpu-blend` at the same version, and openftgs's conventions with `transmittance_stop`
/// null (D-7). With `json`, `info_json`'s compact object; without it, one `key: value`
/// line per field in the same order, `rasterizer` as `<name> <version>` and each
/// convention as `render_conventions.<key>: <value>` (Q-71), strings bare and other values
/// as their JSON text (Q-77). No trailing newline.
// Q-71, Q-77
pub fn cmd_info(version: &str, json: bool) -> String {
    let reply = InfoReply {
        name: "openftgs-xr".to_owned(),
        version: version.to_owned(),
        query_kinds: Vec::new(),
        rasterizer_name: "openftgs-xr wgpu-blend".to_owned(),
        rasterizer_version: version.to_owned(),
        // D-7: E7 applies no transmittance stop.
        render_conventions: RenderConventions {
            transmittance_stop: None,
            ..RenderConventions::default()
        },
    };
    if json {
        return info_json(&reply);
    }
    info_text(&reply)
}

/// `cmd_info`'s text form of `reply`: one `key: value` line per field, strings bare
/// (Q-77).
// Q-71, Q-77
fn info_text(reply: &InfoReply) -> String {
    let kinds = reply
        .query_kinds
        .iter()
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(",");
    let mut lines = vec![
        format!("name: {}", reply.name),
        format!("version: {}", reply.version),
        format!("query_kinds: [{kinds}]"),
        format!(
            "rasterizer: {} {}",
            reply.rasterizer_name, reply.rasterizer_version
        ),
    ];
    for (key, value) in json_entries(&reply.render_conventions.to_json()) {
        lines.push(format!("render_conventions.{key}: {value}"));
    }
    lines.join("\n")
}

/// The entries of the JSON object `RenderConventions::to_json` writes, in its order: each
/// key, a string's value unquoted and unescaped, and any other value's JSON text as
/// written (Q-77).
// Q-77
fn json_entries(object: &str) -> Vec<(String, String)> {
    json::members(object)
        .expect("invariant: RenderConventions::to_json writes a JSON object")
        .into_iter()
        .map(|(key, value, text)| match value {
            json::Json::Str(s) => (key, s),
            _ => (key, text.to_owned()),
        })
        .collect()
}

/// `Input("<code>: <path>: <user text>")` for a core error met on `path` (Q-75).
// Q-75
fn core_input(path: &Path, e: &CoreError) -> HeadlessError {
    HeadlessError::Input(format!(
        "{}: {}: {}",
        e.code(),
        path.display(),
        e.user_text()
    ))
}

/// The model a command's `MODEL` path names (§1.7): a checkpoint's `manifest.json` names
/// its directory (Q-260); any other path names itself.
// Q-260
fn model_path(path: &Path) -> PathBuf {
    checkpoint_dir(path).unwrap_or_else(|| path.to_path_buf())
}

/// Reads and validates the model at `path` (§1.2): `open_model`, its errors as `core_input`
/// naming the model (`model_path`).
fn load(path: &Path) -> Result<Model, HeadlessError> {
    let path = model_path(path);
    open_model(&path).map_err(|e| core_input(&path, &e))
}

/// The size of the file a model's identity hashes (D-40): `params.safetensors` for a
/// checkpoint, given as its directory or its `manifest.json` (Q-260), the file itself
/// otherwise (Q-76).
// Q-76, Q-260
fn identity_file(path: &Path) -> PathBuf {
    let path = model_path(path);
    if path.is_dir() {
        path.join("params.safetensors")
    } else {
        path
    }
}

/// `ftgsxr validate MODEL ...` (§1.7): reads and validates each model, in order, and
/// returns its header information: N, L, the time span, the producer, the conventions,
/// the kind and the size of the file its identity hashes (Q-76). The first invalid
/// file stops the run with its E-FILE code (exit 2). The conventions carry E6's
/// warnings (`RenderConventions::warnings`), which the command line prints (Q-110).
pub fn cmd_validate(models: &[PathBuf]) -> Result<Vec<ModelInfo>, HeadlessError> {
    models
        .iter()
        .map(|path| {
            let model = load(path)?;
            let file = identity_file(path);
            let file_bytes = fs::metadata(&file)
                .map_err(|e| core_input(&file, &CoreError::Io(e)))?
                .len();
            Ok(ModelInfo {
                n: model.len() as u64,
                sh_degree: model.sh_degree,
                time: model.time,
                producer: model.producer,
                conventions: model.conventions,
                kind: model.kind,
                file_bytes,
            })
        })
        .collect()
}

/// `ftgsxr import IF OUT` (§1.7): as `cmd_export`; §1.7 gives the two commands one rule.
pub fn cmd_import(input: &Path, out: &Path) -> Result<(), HeadlessError> {
    convert(input, out)
}

/// `ftgsxr export MODEL OUT` (§1.7): reads and validates `model` (§1.2), then writes a
/// `ftgs-if` file at `out`: a byte copy of a `ftgs-if` input, and the activated exchange
/// form of a checkpoint or a PLY (`write_exchange`, producer `openftgs-xr <version>`;
/// Q-65, Q-72). An invalid input writes nothing (exit 2).
pub fn cmd_export(model: &Path, out: &Path) -> Result<(), HeadlessError> {
    convert(model, out)
}

/// The rule `import` and `export` share (§1.7).
// Q-65, Q-72
fn convert(input: &Path, out: &Path) -> Result<(), HeadlessError> {
    let model = load(input)?;
    match model.kind {
        ModelKind::ExchangeFile => {
            let bytes = fs::read(input).map_err(|e| input_error(input, e))?;
            // The bytes copied are the bytes validated: a file replaced between the two
            // reads is refused rather than copied unchecked.
            if sha256(&bytes) != model.identity {
                return Err(core_input(
                    input,
                    &CoreError::Checksum(format!("{} changed while read", input.display())),
                ));
            }
            write_atomic(out, &bytes).map_err(|e| input_error(out, e))
        }
        ModelKind::Checkpoint { .. } | ModelKind::Ply => {
            write_exchange(out, &model).map_err(|e| core_input(out, &e))
        }
        ModelKind::Clip { .. } => Err(core_input(
            input,
            &CoreError::Format("a skinned clip, which ftgs-if cannot hold".to_owned()),
        )),
    }
}

/// `core_input` for an I/O error on `path` (E-IO).
pub(crate) use crate::capture::write_atomic;

fn input_error(path: &Path, e: std::io::Error) -> HeadlessError {
    core_input(path, &CoreError::Io(e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eye_pairs_pairs_every_r9_request() {
        // Q-415's requests are what Q-414's command reads: every item paired, none refused.
        for p in 1..=10 {
            let path = ftgsxr_testkit::fixtures_dir().join(format!("probes/R9_P{p}.request.json"));
            let req = read_request(&fs::read(&path).unwrap()).unwrap();
            let pairs = eye_pairs(&req.items).unwrap_or_else(|e| panic!("R9_P{p}: {e}"));
            assert_eq!(2 * pairs.len(), req.items.len());
        }
    }

    #[test]
    fn info_text_writes_the_query_kinds_bare() {
        // Q-77: the reply's strings are bare, query_kinds' entries included.
        let reply = InfoReply {
            name: "openftgs-xr".to_owned(),
            version: "0.0.0".to_owned(),
            query_kinds: vec!["depth".to_owned(), "alpha".to_owned()],
            rasterizer_name: "openftgs-xr wgpu-blend".to_owned(),
            rasterizer_version: "0.0.0".to_owned(),
            render_conventions: RenderConventions::default(),
        };
        let text = info_text(&reply);
        assert!(
            text.lines().any(|l| l == "query_kinds: [depth,alpha]"),
            "{text}"
        );
    }

    #[test]
    fn json_entries_keeps_string_values_that_hold_a_comma_or_a_quote() {
        // `"a,"` holds the `,"` that splitting by hand took for an entry's end.
        let entries = json_entries(r#"{"a":0.0,"rule":"a,","mode":"x\"y","b":[1.0,2.0],"c":null}"#);
        assert_eq!(
            entries,
            vec![
                ("a".to_owned(), "0.0".to_owned()),
                ("rule".to_owned(), "a,".to_owned()),
                ("mode".to_owned(), "x\"y".to_owned()),
                ("b".to_owned(), "[1.0,2.0]".to_owned()),
                ("c".to_owned(), "null".to_owned()),
            ]
        );
    }
}
