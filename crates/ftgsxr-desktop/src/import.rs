// SPDX-License-Identifier: Apache-2.0

//! `ftgsxr import` in its three forms (§1.7): a model written as a `ftgs-if` file, and one
//! folder of PLY frames, or one per object, made into a skinned clip.

use std::path::{Path, PathBuf};

use clap::error::ErrorKind;
use clap::{Arg, ArgAction, ArgMatches, Command, value_parser};
use ftgsxr_app::{
    HeadlessError, ImportObject, ImportOptions, ImportReport, cmd_import, import_frames,
};

/// The bones of an object when none are asked for (§1.7).
const BONES: u16 = 128;

/// The 99th percentile error above which the import warns: 0.2 % of the height (§1.7).
const LARGE_ERROR: f32 = 0.002;

/// The `import` subcommand.
pub(crate) fn command() -> Command {
    Command::new("import")
        .about("Write a model as a ftgs-if file, or PLY frames as a skinned clip")
        .override_usage(
            "ftgsxr import IF OUT\n       \
             ftgsxr import FRAMES_DIR OUT --fps FPS [--bones BONES] [--max-gaussians N]\n       \
             ftgsxr import --object NAME=DIR[,BONES]... OUT --fps FPS [--max-gaussians N]",
        )
        .arg(
            Arg::new("PATH")
                .required(true)
                .num_args(1..=2)
                .value_parser(value_parser!(PathBuf))
                .help("The model or the folder of PLY frames, then the file to write"),
        )
        .arg(
            Arg::new("object")
                .long("object")
                .value_name("NAME=DIR[,BONES]")
                .action(ArgAction::Append)
                .help("An object of the clip: its name, its folder of PLY frames, its bones"),
        )
        .arg(
            Arg::new("fps")
                .long("fps")
                .value_name("FPS")
                .value_parser(value_parser!(f64))
                .help("The frames per second"),
        )
        .arg(
            Arg::new("bones")
                .long("bones")
                .value_name("BONES")
                .value_parser(value_parser!(u16))
                .conflicts_with("object")
                .help("The bones that move the frames, 1 to 256 [default: 128]"),
        )
        .arg(
            Arg::new("max-gaussians")
                .long("max-gaussians")
                .value_name("N")
                .value_parser(value_parser!(usize))
                .help("Merge neighbouring primitives down to N for the whole clip"),
        )
}

/// Runs `import`, printing one line per object of a clip.
// Q-484
pub(crate) fn run(m: &ArgMatches) -> Result<(), HeadlessError> {
    let paths: Vec<&PathBuf> = m.get_many("PATH").into_iter().flatten().collect();
    let specs: Vec<&String> = m.get_many("object").into_iter().flatten().collect();
    let (objects, out) = match paths[..] {
        [out] if !specs.is_empty() => {
            let parsed: Result<_, _> = specs.into_iter().map(|s| parse_object(s)).collect();
            (parsed?, out)
        }
        [input, out] if specs.is_empty() => {
            if !is_frames(input) {
                let clip_only = ["fps", "bones", "max-gaussians"];
                if let Some(option) = clip_only.iter().find(|o| m.contains_id(o)) {
                    let text = format!(
                        "--{option} is for PLY frames, and {} isn't a folder of them",
                        input.display()
                    );
                    usage(ErrorKind::ArgumentConflict, &text);
                }
                return cmd_import(input, out);
            }
            let object = ImportObject {
                name: folder_name(input),
                dir: input.clone(),
                bones: m.get_one("bones").copied().unwrap_or(BONES),
            };
            (vec![object], out)
        }
        _ => usage(
            ErrorKind::WrongNumberOfValues,
            "one input and OUT, or --object and OUT alone",
        ),
    };
    let Some(&fps) = m.get_one::<f64>("fps") else {
        usage(ErrorKind::MissingRequiredArgument, "PLY frames need --fps");
    };
    let options = ImportOptions {
        fps,
        max_gaussians: m.get_one("max-gaussians").copied(),
    };
    for report in import_frames(&objects, out, &options)? {
        println!("{}", line(&report));
        if report.p99 > LARGE_ERROR {
            eprintln!(
                "ftgsxr: warning: {}: the 99th percentile error is above 0.2 % of the height; \
                 more bones may lower it",
                report.name
            );
        }
    }
    Ok(())
}

/// Prints a usage error and exits with clap's code, 2.
fn usage(kind: ErrorKind, text: &str) -> ! {
    command().error(kind, text).exit()
}

/// A report's line: the errors as shares of the object's height.
fn line(r: &ImportReport) -> String {
    let percent = |x: f32| format!("{:.4} %", f64::from(x) * 100.0);
    format!(
        "{}: {} primitives, {} frames, position error {} of the height at the median, {} at the \
         99th percentile, {} at most",
        r.name,
        r.n,
        r.frames,
        percent(r.median),
        percent(r.p99),
        percent(r.max)
    )
}

/// Whether `input` is a sequence (§1.7): a directory without `manifest.json` that holds a
/// PLY file.
fn is_frames(input: &Path) -> bool {
    let ply = |e: std::fs::DirEntry| {
        let path = e.path();
        path.extension()
            .is_some_and(|x| x.eq_ignore_ascii_case("ply"))
    };
    !input.join("manifest.json").exists()
        && std::fs::read_dir(input).is_ok_and(|entries| entries.flatten().any(ply))
}

/// The folder's own name, also for a path such as `.`.
fn folder_name(dir: &Path) -> String {
    let full = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
    full.file_name()
        .map_or(String::new(), |n| n.to_string_lossy().into_owned())
}

/// `NAME=DIR[,BONES]`: the name ends at the first `=`, and a last `,` followed by digits
/// alone gives the bones.
// Q-484
fn parse_object(spec: &str) -> Result<ImportObject, HeadlessError> {
    let Some((name, rest)) = spec.split_once('=') else {
        return Err(HeadlessError::Input(format!(
            "--object takes NAME=DIR[,BONES], not {spec:?}"
        )));
    };
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let (dir, bones) = match rest.rsplit_once(',') {
        Some((dir, bones)) if digits(bones) => {
            let parsed = bones.parse::<u16>().map_err(|_| {
                HeadlessError::Input(format!("{name:?} takes 1 to 256 bones, not {bones}"))
            })?;
            (dir, parsed)
        }
        _ => (rest, BONES),
    };
    Ok(ImportObject {
        name: name.to_owned(),
        dir: PathBuf::from(dir),
        bones,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Q-484: how `NAME=DIR[,BONES]` splits.
    #[test]
    fn an_object_splits_at_its_first_equals_and_a_last_number() {
        for (spec, name, dir, bones) in [
            ("a=/x/a", "a", "/x/a", 128),
            ("a=/x/a,64", "a", "/x/a", 64),
            ("a=/x=1/a,b", "a", "/x=1/a,b", 128),
            ("a=/x,1/a,b,7", "a", "/x,1/a,b", 7),
            ("=/x", "", "/x", 128),
            ("a=/x,", "a", "/x,", 128),
        ] {
            let o = parse_object(spec).unwrap();
            assert_eq!((o.name.as_str(), o.bones), (name, bones), "{spec}");
            assert_eq!(o.dir, Path::new(dir), "{spec}");
        }
        for spec in ["/x/a", "a=/x,99999"] {
            assert!(matches!(parse_object(spec), Err(HeadlessError::Input(_))));
        }
    }
}
