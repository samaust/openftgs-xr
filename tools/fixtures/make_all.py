# SPDX-License-Identifier: Apache-2.0
"""Regenerate every fixture of tests/fixtures/ that tools/fixtures/ makes (§2.7, D-29).

Usage, from anywhere, with the Python environment where openftgs-plus (the owner's fork of
openftgs, imported as `openftgs`) is installed:

    $OPENFTGS_REPO/.venv/bin/python tools/fixtures/make_all.py

It removes and rewrites probes/, merged/, clip/, checkpoint/ and listing/ (make_probes.py,
merge_posed.py, make_clip.py, make_clip_renders.py, make_checkpoint.py, make_listings.py, in
that order), then writes README.md (the provenance: the openftgs-plus commit, the package
versions, the commands, the adapter's `info` reply) and SHA256SUMS over every file of tests/fixtures/, other tickets' hand-written files included.
It ends by naming the files whose checksum changed against the SHA256SUMS it replaced.
Intermediates go to $FIXTURES_WORK (default: the workspace's gitignored .scratch/fixtures-work).
"""

import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from fixture_common import FIXTURES, THREADS, WORK, environment, program
from make_checkpoint import CONFIG

HERE = Path(__file__).resolve().parent
GENERATED = ("probes", "merged", "clip", "checkpoint", "listing")
SCRIPTS = (
    "make_probes.py",
    "merge_posed.py",
    "make_clip.py",
    "make_clip_renders.py",
    "make_checkpoint.py",
)
LISTINGS = "make_listings.py"  # last, after `keep_unchanged`: it copies files of the others
CHECKPOINTS = ("checkpoint/tiny", "checkpoint/single")
# A checkpoint's generator states: Python's `random` state is unseeded, so it differs between
# runs without changing any trained number; the player never reads these files.
GENERATOR_STATES = ("rng.json", "rng.safetensors")
SUMS = FIXTURES / "SHA256SUMS"


def checksums() -> dict[str, str]:
    """SHA-256 of every file under tests/fixtures/ but SHA256SUMS, by POSIX relative path."""
    names = sorted(  # byte order, as `LC_ALL=C sort` gives
        p.relative_to(FIXTURES).as_posix() for p in FIXTURES.rglob("*") if p.is_file()
    )
    return {
        name: hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest()
        for name in names
        if name != SUMS.name
    }


def read_sums() -> dict[str, str]:
    if not SUMS.exists():
        return {}
    sums = {}
    for line in SUMS.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        sums[name] = digest
    return sums


def safetensors_content(path: Path) -> tuple[object, bytes]:
    """A safetensors file's header as a JSON value and its data bytes: openftgs's writer (the
    `safetensors` package) orders the header's metadata by a per-process hash, so two writes of
    the same tensors and metadata can differ in their bytes."""
    data = path.read_bytes()
    n = int.from_bytes(data[:8], "little")
    return json.loads(data[8 : 8 + n]), data[8 + n :]


def same_content(a: Path, b: Path) -> bool:
    if a.read_bytes() == b.read_bytes():
        return True
    if a.suffix == ".safetensors":
        return safetensors_content(a) == safetensors_content(b)
    return False


def same_checkpoint(a: Path, b: Path) -> bool:
    """Equal checkpoints but for their generator states and the digests the manifest records."""
    names = sorted(p.name for p in a.iterdir())
    if names != sorted(p.name for p in b.iterdir()):
        return False
    for name in names:
        if name in GENERATOR_STATES:
            continue
        if name == "manifest.json":
            first, second = (json.loads((d / name).read_text()) for d in (a, b))
            first.pop("files"), second.pop("files")
            if first != second:
                return False
        elif not same_content(a / name, b / name):
            return False
    return True


def keep_unchanged(previous: Path) -> list[str]:
    """Put back the previous bytes of every regenerated file whose content did not change, and
    of every checkpoint directory that did not change but for its generator states, so that a
    rerun changes no checksum unless something really changed. Returns what was kept."""
    kept = []
    for name in CHECKPOINTS:
        old, new = previous / name, FIXTURES / name
        if old.is_dir() and new.is_dir() and same_checkpoint(old, new):
            shutil.rmtree(new)
            shutil.copytree(old, new)
            kept.append(name + "/")
    for old in sorted(previous.rglob("*")):
        name = old.relative_to(previous).as_posix()
        new = FIXTURES / name
        inside = any(name.startswith(c + "/") for c in CHECKPOINTS)
        if old.is_file() and not inside and new.is_file() and same_content(old, new):
            if old.read_bytes() != new.read_bytes():
                shutil.copyfile(old, new)
                kept.append(name)
    return kept


def git(*args: str) -> str:
    repo = os.environ.get("OPENFTGS_REPO")
    if not repo:
        return "unknown ($OPENFTGS_REPO unset)"
    done = subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else "unknown"


def version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def adapter_info() -> str:
    """`ftgs-adapter --backend reference info`: openftgs has no `ftgs info` command."""
    # Q-13: §2.7's "`ftgs info`'s reply" is the adapter's reply for the reference backend.
    done = subprocess.run(
        [program("ftgs-adapter"), "--backend", "reference", "info"],
        env=environment(),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.dumps(json.loads(done.stdout), indent=2)


README = """\
# Test fixtures

Generated by `tools/fixtures/make_all.py` (§2.7 Fixtures, D-29); do not edit the generated files
by hand: rerun the script. `SHA256SUMS` covers every file here (this README included) and
`ftgsxr_testkit::fixtures_dir` checks it before any fixture is used.

Hand-written fixtures (the sample settings, scene and pose files, the empty model file) live
here beside the generated ones and are covered by `SHA256SUMS` too. After adding or changing one
without rerunning the script, rewrite the sums from this directory, in the script's own order, with

```sh
find . -type f ! -path ./SHA256SUMS -printf '%P\\n' | LC_ALL=C sort \\
  | xargs -d '\\n' sha256sum > SHA256SUMS
```

This README is regenerated by the script: edit its template in `tools/fixtures/make_all.py`.

## Provenance

- openftgs-plus commit `{commit}` (`{describe}`{dirty}), used as a
  program and through its Python API (`openftgs.io` writers, the harness's probe builders);
  package versions: openftgs-plus {openftgs},
  ftgs-harness {harness}, torch {torch}, numpy {numpy}, safetensors {safetensors}, Pillow {pillow};
  Python {python}.
- Every openftgs command ran on the CPU (`CUDA_VISIBLE_DEVICES=` empty, so the reference
  backend) with `OMP_NUM_THREADS={threads}`, from this directory.
- openftgs has no `ftgs info` command: the reply below is `ftgs-adapter --backend reference info`,
  the adapter reply of openftgs §3.3's contract that §1.7 refers to, for the backend that made
  the renders (Q-13).
- `probes/R9_P1` … `R9_P10` (R-9, Q-402) were added later, by `make_probes.py --only R9_P1 …
  R9_P10` with `FIXTURES_THREADS=3` (so `OMP_NUM_THREADS=3`), at openftgs commit
  `9fec2fa103d80fb5cf24b2b90bb923f269fda892` (`v0.1.0-12-g9fec2fa`), whose code equals
  `9362202` (only `docs/clean-room/questions.md` differs), with the same package versions on
  Python 3.14.10. P1–P10's reference renders made again that way have the same content as the
  committed ones, so neither the thread count nor the commit changes them.
- `probes/R9_P5_deg1` (R-9 in `quest-low`, Q-475) was added later, by `make_probes.py --only
  R9_P5 R9_P5_deg1` with `FIXTURES_THREADS=3`, at openftgs commit
  `ad5869b928ef7ea2588182d7499d6d8db7c575fa` (`v0.1.0-32-gad5869b`), which differs from
  `9fec2fa` only in its benchmark code and documents, with the same package versions on Python
  3.14.10. `R9_P5`'s reference renders made again in that run have the same content as the
  committed ones, which were kept.
- `probes/R23_clip` and `probes/R24_clip_and_probe` (R-23, R-24, #880) were added later, by
  `make_clip_renders.py` with `FIXTURES_THREADS=4`, with openftgs-plus, the owner's fork of
  openftgs, at commit `7c34a6662b485c62586354667d534e7bcead48bb`, whose code differs from
  openftgs `ad5869b` only in names and messages: openftgs-plus 0.1.0, ftgs-harness 0.1.0.dev0
  and the same torch, numpy, safetensors and Pillow on Python 3.14.6. `clip/` was written by
  `make_clip.py`, which runs without openftgs.

```json
{info}
```

The scripts write the models, requests, initial points, scene manifests and PLY snapshots
through openftgs's Python API and run these openftgs commands, in order (`$FIXTURES_WORK` holds
the intermediates, which are not committed; `checkpoint/tiny/` and `checkpoint/single/` are
copies of `$FIXTURES_WORK/run_tiny/checkpoint/` and `$FIXTURES_WORK/run_single/checkpoint/`):

```sh
{commands}
```

`$FIXTURES_WORK/config.json`, the `TrainConfig` of both training runs:

```json
{config}
```

Reproducibility: openftgs's output is deterministic in content on the CPU at a fixed thread
count, but not byte for byte: its safetensors writer orders a header's metadata by a per-process
hash, and a checkpoint's `rng.json` and `rng.safetensors` hold Python's unseeded generator state
(which no trained number depends on), so the checkpoint's `manifest.json` digests change too.
`make_all.py` therefore keeps the previous bytes of every file whose content (tensors and
metadata) did not change, and of every checkpoint directory that did not change but for its
generator states, and reports any checksum that still changed: on the same openftgs commit and
package versions, a rerun changes none.

## Layout

- `probes/NAME.safetensors`, `NAME.request.json`, `NAME.renders.safetensors`: a probe model
  (`ftgs-if`, written by openftgs's `io.write_exchange`, producer `openftgs-xr tools/fixtures`),
  its `ftgs-render-request` and openftgs's reference renders of it (`ftgs-renders`, written by
  `ftgs render ... --backend reference`, with the request's SHA-256). NAME is:
  - `P1` … `P10`: openftgs's L1 probes (§3.2 R-1), built by the harness's own probe definitions
    with 32 items each;
  - `R2_overlap_deg3`, `R2_white_background`, `R2_single_timestamp`, `R2_epoch_time`,
    `R2_random`: R-2's additional probes (Q-10; `R2_random` is reduced, Q-11);
  - `R19_transmittance`: R-19's near α = 0.95 over far α = 0.999 (Q-10);
  - `R10_deg2`: P5's model and items with the request's `sh_degree` at 2, R-10's degree-2
    reference (Q-70);
  - `R7_merged`, `R8_merged`: the pre-posed merged models of R-7 and R-8 (Q-12).
- `probes/R9_P.request.json`, `R9_P.renders.safetensors` for P = `P1` … `P10`: R-9's two-eye
  request of probe P and openftgs's reference renders of it, against `probes/P.safetensors`
  (no model of their own). Each item `<id>` of P becomes the left eye's `<id>L` followed by the
  right eye's `<id>R`, at the item's τ, with its K, image size and rotation (parallel axes); the
  eyes are ± 32 mm along the camera's x axis about a midpoint on the item's optical axis 1 m
  from the origin, P6's at its camera's own position (Q-402).
- `probes/R9_P5_deg1.request.json`, `R9_P5_deg1.renders.safetensors`: `R9_P5`'s eye pairs with
  the request's `sh_degree` at 1, `quest-low`'s SH cap, and openftgs's reference renders of it,
  against `probes/P5.safetensors` (no model of its own): the reference of P5's per-view tier in
  R-9's `quest-low` test (Q-475).
- `probes/R2_overlap_deg3.tau1.3.ply`: openftgs's `write_ply` of that probe's per-time arrays at
  τ = 1.3 (U-6).
- `merged/R7_instance_a.safetensors`, `merged/R7_instance_b.safetensors`: P7's two rows as two
  models; `merged/R7_poses.json`, `merged/R8_poses.json`: the instances' poses (R-8's instance is
  `probes/R2_overlap_deg3.safetensors`), with the convention stated in each file (Q-12).
- `checkpoint/scene/scene.json`: the `ftgs-scene` manifest of the synthetic two-camera,
  two-frame scene (world z up, metres; camera `cam1` moves between the frames, a per-image
  override; its frame-1 image is the test split), with its four PNG images under
  `checkpoint/scene/images/`; `checkpoint/scene/single.json`: its frame-0 images alone.
- `checkpoint/tiny/`: the `ftgs-checkpoint` directory of `ftgs train` (20 iterations, reference
  backend, 64 primitives, degree 3) on `scene.json`; `checkpoint/tiny.safetensors`: its
  `ftgs export`; `checkpoint/tiny.tau0.ply`: its `write_ply` snapshot at τ₀.
- `checkpoint/single/`, `checkpoint/single.safetensors`: the same training on `single.json`, a
  single-timestamp checkpoint (τ₀ = τ₁, U-5's unit 1), and its `ftgs export`.
- `clip/two.safetensors`: a synthetic skinned clip (`ftgsxr-clip` v1, §1.2) of two objects over
  nine frames, `walker` (three bones, a changing size) and `ball` (one bone), written by
  `tools/fixtures/make_clip.py` from §1.2's table and not by the player's writer (U-43);
  `clip/walker/frame_NNN.ply`, `clip/ball/frame_NNN.ply`: the same animation as PLY frames, one
  folder per object, posed from the clip's own values by that script's E19 (U-46);
  `clip/index.json`, `clip/index.html`: the clip listed as an index and as a plain page (I-25).
  The clip is synthetic because actionmeshv2's outputs are limited to noncommercial research
  (§2.7).
- `probes/R23_clip`, `probes/R24_clip_and_probe` (`.safetensors`, `.request.json`,
  `.renders.safetensors`): the clip of `clip/two.safetensors` posed by `make_clip_renders.py`
  with E19 at each of the request's times, one short-lived copy of its Gaussians per time, alone
  and together with `probes/R2_overlap_deg3.safetensors`; and openftgs-plus's reference renders
  of it, which the player's renders of the clip itself are compared with (R-23, R-24).
- `listing/index.json`, `listing/nginx.json`, `listing/apache.html`: the three listing bodies of
  U-27 and U-31, **written by hand from the documented formats** (the player's `ftgsxr-index`,
  §1.11; nginx's `autoindex_format json` and Apache's `mod_autoindex` HTML, spec Appendix A row
  35), not captured from a server; `tools/fixtures/make_listings.py` fills in sizes and digests.
  They list `listing/models/`: `probe p1.safetensors` (a copy of `probes/P1.safetensors`),
  `snapshot.ply` (a copy of the probe PLY), `tiny/` (copies of the checkpoint's `manifest.json`
  and `params.safetensors`; its index size is their sum) and `notes.txt` (not a model). The nginx
  and Apache bodies also list `.hidden.safetensors`, which does not exist; the Apache body has
  the parent link `/listing/` and the column-sort links. Beside the models, unlisted, are the
  digest files of U-31's sidecar fetches (Q-47): `probe p1.sha256` (the probe's digest) and
  `listing/models/SHA256SUMS`, a fixture and not this directory's checksum list (a wrong digest
  for `snapshot.ply`, a line for `notes.txt`, a malformed line, none for the probe).
- `settings/v1.toml`: a sample `settings.toml` (`ftgsxr-settings` v1, §1.11, the only version
  so far), **written by hand** with every key away from its default (U-29; the shapes and
  spellings of Q-49 and Q-50); no script writes or removes it.
- `scene/v1.ftgsxr-scene.json`: a sample scene file (`ftgsxr-scene` v1, §1.11), and
  `poses/v1.json`: a sample pose store (`ftgsxr-poses` v1, §1.11), the only versions so far,
  **written by hand** with every key away from its default, one location relative and one
  pose per preset (U-30; the shapes of Q-52); no script writes or removes them.
- `http/empty.safetensors`: an empty (0-byte) model file, **written by hand**, whose
  header-only read over HTTP is the server's 416 (U-31; Q-44 as changed in #87); no script
  writes or removes it.

No trained dataset model is committed (§2.7): `train_tiny.sh` writes those under
`$OPENFTGS_DATASETS/xr-fixtures/`, the tiny models (M-2) and M-8's budget model
`kitchen_1m` (Q-410).
"""


def write_readme(commands: list[str]) -> None:
    status = git("status", "--porcelain")
    text = README.format(
        commit=git("rev-parse", "HEAD"),
        describe=git("describe", "--tags", "--always"),
        dirty=", with local changes" if status and status != "unknown" else "",
        openftgs=version("openftgs-plus"),  # the fork's distribution name; imported as `openftgs`
        harness=version("ftgs-harness"),
        torch=version("torch"),
        numpy=version("numpy"),
        safetensors=version("safetensors"),
        pillow=version("pillow"),
        python=sys.version.split()[0],
        threads=THREADS,
        info=adapter_info(),
        commands="\n".join(commands),
        config=json.dumps(CONFIG, indent=2),
    )
    (FIXTURES / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    before = read_sums()
    shutil.rmtree(WORK, ignore_errors=True)
    previous = WORK / "previous"
    previous.mkdir(parents=True)
    for name in GENERATED:
        if (FIXTURES / name).exists():
            shutil.move(FIXTURES / name, previous / name)
    for script in SCRIPTS:
        print(f"== {script}", flush=True)
        subprocess.run([sys.executable, str(HERE / script)], env=environment(), check=True)
    kept = keep_unchanged(previous)
    print(f"kept the previous bytes of {len(kept)} files whose content did not change")
    print(f"== {LISTINGS}", flush=True)
    subprocess.run([sys.executable, str(HERE / LISTINGS)], env=environment(), check=True)
    log = WORK / "commands.jsonl"
    commands = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    write_readme(commands)
    sums = checksums()
    SUMS.write_text("".join(f"{d}  {n}\n" for n, d in sums.items()), encoding="utf-8")
    changed = sorted(n for n in sums.keys() | before.keys() if sums.get(n) != before.get(n))
    if before and changed:
        print(f"{len(changed)} checksums changed:\n  " + "\n  ".join(changed))
    elif before:
        print("no checksum changed")
    total = sum((FIXTURES / n).stat().st_size for n in sums)
    print(f"{len(sums)} files, {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
