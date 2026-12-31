# SPDX-License-Identifier: Apache-2.0
"""The synthetic skinned clip and the same animation as PLY frames (§2.7; U-43, U-46, R-23, R-24).

Writes, under tests/fixtures/clip/:
- two.safetensors: an `ftgsxr-clip` v1 of two objects over nine frames, written from §1.2's
  table by the code below, not by the player's `write_clip`, so that U-43 checks the reader
  against an independent writer;
- walker/frame_000.ply … frame_008.ply and ball/…: the clip's own values posed by E19 at every
  frame, one folder per object, as §1.7's `--object` form reads them;
- index.json and index.html: the clip listed as the player's `ftgsxr-index` (§1.11) and as an
  HTML page with one link, which says nothing of the file's kind (I-25).

"walker" is a column of three bones that bends, turns and changes size; "ball" has one bone,
crosses in front of it and spins. The rest frame is the middle one, as §1.7 step 2 says. Some of
the bone rotations are stored with the opposite sign, which E19 must take the shorter way
through, and one primitive of the walker is at opacity 0, which E10 must not count.

It needs numpy and safetensors, not openftgs, and shares no code with the Rust workspace.
"""

import hashlib
import json
import struct
from pathlib import Path

import numpy as np

CLIP_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "clip"
PRODUCER = "openftgs-xr tools/fixtures"

FRAMES, REST, FRAME_RATE, TAU0 = 9, 4, 8.0, 1.5  # frame times are exact in binary
ALPHA_SKIP = 1.0 / 255.0  # openftgs's `alpha_skip`, the default of `render_conventions`
COLOR_BOUNDS = np.array([[-1.8, 1.8]] * 3)
DTYPES = {"uint8": "U8", "uint16": "U16", "uint32": "U32", "int16": "I16", "float32": "F32"}


# Quaternions are (w, x, y, z), in the last axis.


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    w = aw * bw - (av * bv).sum(-1, keepdims=True)
    return np.concatenate([w, aw * bv + bw * av + np.cross(av, bv)], -1)


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    t = 2.0 * np.cross(q[..., 1:], v)
    return v + q[..., :1] * t + np.cross(q[..., 1:], t)


def turn(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    a = np.asarray(axis, float)
    return np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * a / np.linalg.norm(a)])


def unit(q: np.ndarray) -> np.ndarray:
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


# §1.2's codes: "an unsigned value k of b bits over [lo, hi] means lo + (hi − lo)·k/(2ᵇ − 1)".


def encode(v: np.ndarray, bounds: np.ndarray, bits: int) -> np.ndarray:
    lo, hi = bounds[:, 0], bounds[:, 1]
    k = np.rint((v - lo) / np.where(hi > lo, hi - lo, 1.0) * (2**bits - 1))
    return np.clip(k, 0, 2**bits - 1).astype(np.uint8 if bits == 8 else np.uint16)


def decode(k: np.ndarray, bounds: np.ndarray, bits: int) -> np.ndarray:
    lo, hi = bounds[:, 0], bounds[:, 1]
    return lo + (hi - lo) * k.astype(float) / (2**bits - 1)


def bounds_of(v: np.ndarray) -> np.ndarray:
    """[lo, hi] per axis around the values, as float32 values a reader takes back exactly."""
    v = v.reshape(-1, v.shape[-1])
    pairs = np.stack([np.floor(v.min(0) * 100) / 100, np.ceil(v.max(0) * 100) / 100], 1)
    return pairs.astype(np.float32).astype(float)


def pack_rotation(q: np.ndarray) -> np.ndarray:
    """§1.2's smallest-three: the dropped component's index in bits 30–31, the others in order as
    10-bit values over [−1/√2, 1/√2], the first in the high bits."""
    half = np.sqrt(0.5)
    out = np.zeros(len(q), np.uint32)
    for i, row in enumerate(unit(q)):
        drop = int(np.argmax(np.abs(row)))
        rest = np.delete(row if row[drop] >= 0 else -row, drop)
        a, b, c = (int(k) for k in np.rint((rest + half) / (2 * half) * 1023))
        out[i] = drop << 30 | a << 20 | b << 10 | c
    return out


def unpack_rotation(k: np.ndarray) -> np.ndarray:
    half = np.sqrt(0.5)
    out = np.zeros((len(k), 4))
    for i, word in enumerate(int(x) for x in k):
        rest = [((word >> s) & 1023) / 1023 * 2 * half - half for s in (20, 10, 0)]
        drop = word >> 30
        out[i] = np.insert(rest, drop, np.sqrt(max(0.0, 1.0 - np.square(rest).sum())))
    return unit(out)


def pack_weights(w: np.ndarray) -> np.ndarray:
    """The first three weights times 255; the rounding's rest goes to the largest, the first."""
    k = np.rint(w * 255).astype(int)
    k[:, 0] += 255 - k.sum(1)
    return k[:, :3].astype(np.uint8)


def walker(rng: np.random.Generator) -> dict:
    """300 primitives around a column of three bones, 1.8 units high."""
    n, centers = 300, np.array([[-0.35, 0.0, z] for z in (-0.6, 0.0, 0.6)])
    z, a = rng.uniform(-0.9, 0.9, n), rng.uniform(0, 2 * np.pi, n)
    r = 0.13 + 0.05 * np.cos(3.0 * z)
    position = np.stack([-0.35 + r * np.cos(a), r * np.sin(a), z], 1)
    position[0] = (-0.35, 0.0, 1.3)  # opacity 0, above the others: no box counts it
    # Each primitive follows the bones near its height.
    w = np.exp(-(((z[:, None] - centers[None, :, 2]) / 0.3) ** 2))
    w /= w.sum(1, keepdims=True)
    order = np.argsort(-w, axis=1)
    bones = np.concatenate([order, np.zeros((n, 1), int)], 1)
    weights = np.concatenate([np.take_along_axis(w, order, 1), np.zeros((n, 1))], 1)

    s = (np.arange(FRAMES) - REST) / REST  # −1 … 1, 0 at the rest frame
    at, spin = np.zeros((FRAMES, 3, 3)), np.zeros((FRAMES, 3, 4))
    for f in range(FRAMES):
        q = turn((0, 1, 0.2), 0.25 * s[f])
        p = centers[0] + (0.12 * s[f], 0.05 * s[f] ** 2, 0.0)
        at[f, 0], spin[f, 0] = p, q
        for b, bend in ((1, turn((0, 1, 0), 0.5 * s[f])), (2, turn((1, 0, 1), -0.8 * s[f]))):
            joint = 0.5 * (centers[b - 1] + centers[b])
            hinge = rotate(q, joint - centers[b - 1]) + p
            q = qmul(q, bend)
            p = hinge + rotate(q, centers[b] - joint)
            at[f, b], spin[f, b] = p, q
    size = np.array([0.97, 0.975, 0.985, 0.99, 1.0, 1.01, 1.02, 1.035, 1.045])
    color = np.stack([1.2 * z, 0.4 - z, rng.uniform(-1.2, 1.2, n)], 1)
    opacity = rng.uniform(0.35, 1.0, n)
    opacity[0] = 0.0
    return {
        "name": "walker", "position": position, "color": color, "opacity": opacity,
        "bones": bones, "weights": weights, "center": centers, "at": at, "spin": spin,
        "size": size,
    }  # fmt: skip


def ball(rng: np.random.Generator) -> dict:
    """100 primitives on a sphere: one bone, more than half a turn in all."""
    n, center = 100, np.array([[0.35, -0.3, 0.1]])
    d = unit(rng.normal(size=(n, 3)))
    s = (np.arange(FRAMES) - REST) / REST
    path = np.stack([-0.7 * s, 0.1 * s, 0.35 * (1 - s**2) - 0.35], 1)
    return {
        "name": "ball", "position": center + 0.2 * d,
        "color": np.stack([d[:, 0], -d[:, 0], 1.5 * d[:, 2]], 1),
        "opacity": rng.uniform(0.5, 1.0, n),
        "bones": np.zeros((n, 4), int), "weights": np.tile([1.0, 0, 0, 0], (n, 1)),
        "center": center, "at": (center + path)[:, None],
        "spin": np.stack([turn((0.3, 1, 0.1), 1.9 * x) for x in s])[:, None],
        "size": np.ones(FRAMES),
    }  # fmt: skip


def make() -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """The clip's tensors and metadata, as §1.2 tables them; the boxes are added by `main`."""
    rng = np.random.default_rng(876)
    objects = [walker(rng), ball(rng)]
    join = lambda key, axis=0: np.concatenate([o[key] for o in objects], axis)  # noqa: E731
    n, at = len(join("position")), join("at", 1)
    log_scale = np.log(rng.uniform(0.03, 0.07, (n, 3)))
    position_bounds, log_bounds = bounds_of(join("position")), bounds_of(log_scale)
    bone_bounds = bounds_of(at)
    spin = join("spin", 1)
    spin[2::3] = -spin[2::3]  # −q is the same rotation; E19 takes the shorter way
    tensors = {
        "position": encode(join("position"), position_bounds, 16),
        "scale": encode(log_scale, log_bounds, 8),
        "rotation": pack_rotation(rng.normal(size=(n, 4))),
        "opacity": np.rint(join("opacity") * 255).astype(np.uint8),
        "color": encode(join("color"), COLOR_BOUNDS, 8),
        "bones": join("bones").astype(np.uint8),  # from the object's own first bone
        "weights": pack_weights(join("weights")),
        "bone_center": join("center").astype(np.float32),
        "bone_position": encode(at, bone_bounds, 16),
        "bone_rotation": np.rint(spin * 32767).astype(np.int16),
        "object_scale": np.stack([o["size"] for o in objects], 1).astype(np.float32),
    }
    counts = [
        {"name": o["name"], "gaussians": len(o["position"]), "bones": len(o["center"])}
        for o in objects
    ]
    metadata = {
        "format": "ftgsxr-clip",
        "version": "1",
        "time_unit": "s",
        "tau0": repr(TAU0),
        "frame_rate": repr(FRAME_RATE),
        "position_bounds": json.dumps(position_bounds.tolist()),
        "log_scale_bounds": json.dumps(log_bounds.tolist()),
        "bone_position_bounds": json.dumps(bone_bounds.tolist()),
        "objects": json.dumps(counts),
        "producer": PRODUCER,
    }
    return tensors, metadata


class Clip:
    """A clip's values, decoded from its tensors as §1.2's table says."""

    def __init__(self, tensors: dict[str, np.ndarray], metadata: dict[str, str]):
        bounds = lambda key: np.array(json.loads(metadata[key]))  # noqa: E731
        self.objects = json.loads(metadata["objects"])
        self.tau0, self.rate = float(metadata["tau0"]), float(metadata["frame_rate"])
        gaussians = [o["gaussians"] for o in self.objects]
        bones = [o["bones"] for o in self.objects]
        first = np.concatenate([[0], np.cumsum(bones)[:-1]])
        self.owner = np.repeat(np.arange(len(gaussians)), gaussians)  # each row's object
        self.position = decode(tensors["position"], bounds("position_bounds"), 16)
        self.scale = np.exp(decode(tensors["scale"], bounds("log_scale_bounds"), 8))
        self.rotation = unpack_rotation(tensors["rotation"])
        self.opacity = np.clip(tensors["opacity"] / 255.0, 1e-7, 1 - 1e-7)
        self.color = decode(tensors["color"], COLOR_BOUNDS, 8)
        self.bones = tensors["bones"].astype(int) + first[self.owner][:, None]
        w = tensors["weights"].astype(int)
        self.weights = np.concatenate([w, 255 - w.sum(1, keepdims=True)], 1) / 255.0
        self.center = tensors["bone_center"].astype(float)
        self.at = decode(tensors["bone_position"], bounds("bone_position_bounds"), 16)
        self.spin = tensors["bone_rotation"] / 32767.0
        self.size = tensors["object_scale"].astype(float)

    def posed(self, tau: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """E19: every primitive's position, rotation and scale at τ."""
        last = len(self.at) - 1
        x = min(max((tau - self.tau0) * self.rate, 0.0), float(last))
        k = min(int(np.floor(x)), last - 1)
        f = x - k
        sign = lambda d: np.where(d < 0, -1.0, 1.0)  # noqa: E731  (sgn(0) is 1)
        t = (1 - f) * self.at[k] + f * self.at[k + 1]
        r0, r1 = self.spin[k], self.spin[k + 1]
        r = unit((1 - f) * r0 + f * sign((r0 * r1).sum(-1, keepdims=True)) * r1)
        s = ((1 - f) * self.size[k] + f * self.size[k + 1])[self.owner][:, None]
        own, w = r[self.bones], self.weights[..., None]  # [N, 4, 4], [N, 4, 1]
        offset = self.position[:, None] - self.center[self.bones]
        mu = s * (w * (rotate(own, offset) + t[self.bones])).sum(1)
        blend = (w * sign((own[:, :1] * own).sum(-1, keepdims=True)) * own).sum(1)
        weak = np.linalg.norm(blend, axis=1) < 1e-6
        blend[weak] = own[weak, 0]
        return mu, unit(qmul(unit(blend), self.rotation)), s * self.scale

    def boxes(self) -> tuple[np.ndarray, np.ndarray]:
        """E10's B_m and B_c as E19 reads them, over every frame (there are fewer than 64)."""
        counted = self.opacity > ALPHA_SKIP
        lo, hi, points = [], [], []
        for k in range(len(self.at)):
            mu, _, scale = self.posed(self.tau0 + k / self.rate)
            margin = 3 * scale.max(1, keepdims=True)
            lo.append((mu - margin)[counted].min(0))
            hi.append((mu + margin)[counted].max(0))
            points.append(mu[counted])
        ranked = np.sort(np.concatenate(points), 0)
        rank = lambda p: ranked[int(np.ceil(p * len(ranked))) - 1]  # noqa: E731
        return (
            np.stack([np.min(lo, 0), np.max(hi, 0)], 1),
            np.stack([rank(0.01), rank(0.99)], 1),
        )


def write_clip(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str]) -> None:
    """The safetensors container, by hand: the package orders metadata by a per-process hash, and
    a rerun must give the same bytes. Read back with the package as a check."""
    from safetensors.numpy import load_file

    # 4-byte values first, then 2-byte, then bytes, so that every tensor is aligned.
    names = sorted(tensors, key=lambda k: (-tensors[k].itemsize, k))
    header, offset = {"__metadata__": metadata}, 0
    for name in names:
        t = tensors[name]
        header[name] = {
            "dtype": DTYPES[t.dtype.name],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + t.nbytes],
        }
        offset += t.nbytes
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    little = [tensors[name].astype(tensors[name].dtype.newbyteorder("<")) for name in names]
    data = b"".join(t.tobytes() for t in little)
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)
    back = load_file(path)
    assert back.keys() == tensors.keys()
    assert all(np.array_equal(back[k], tensors[k]) for k in tensors)


def write_ply(path: Path, columns: dict[str, np.ndarray]) -> None:
    """A 3D Gaussian splatting PLY (binary, float32), without normals, as actionmeshv2's are."""
    n = len(next(iter(columns.values())))
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    header += [f"property float {name}" for name in columns] + ["end_header", ""]
    rows = np.stack(list(columns.values()), 1).astype("<f4")
    path.write_bytes("\n".join(header).encode() + rows.tobytes())


def write_frames(clip: Clip) -> None:
    logit = np.log(clip.opacity) - np.log1p(-clip.opacity)
    for k in range(FRAMES):
        mu, q, scale = clip.posed(TAU0 + k / FRAME_RATE)
        for o, entry in enumerate(clip.objects):
            own = clip.owner == o
            folder = CLIP_DIR / entry["name"]
            folder.mkdir(parents=True, exist_ok=True)
            columns = {name: mu[own, i] for i, name in enumerate("xyz")}
            columns |= {f"f_dc_{i}": clip.color[own, i] for i in range(3)}
            columns |= {"opacity": logit[own]}
            columns |= {f"scale_{i}": np.log(scale[own, i]) for i in range(3)}
            columns |= {f"rot_{i}": q[own, i] for i in range(4)}
            write_ply(folder / f"frame_{k:03}.ply", columns)


def check_rest(clip: Clip) -> None:
    """At the rest frame the posed primitives are the clip's rest values (E19): the bones stand at
    their centers, up to the codes' rounding."""
    mu, q, scale = clip.posed(clip.tau0 + REST / clip.rate)
    assert np.abs(mu - clip.position).max() < 5e-5
    assert (np.abs((q * clip.rotation).sum(1)) > 1 - 1e-8).all()
    assert np.array_equal(scale, clip.scale)


def write_listings() -> None:
    clip = (CLIP_DIR / "two.safetensors").read_bytes()
    entry = {
        "name": "two",
        "path": "two.safetensors",
        "kind": "ftgsxr-clip",
        "size": len(clip),
        "sha256": hashlib.sha256(clip).hexdigest(),
    }
    index = {"format": "ftgsxr-index", "version": 1, "entries": [entry]}
    (CLIP_DIR / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    page = '<!DOCTYPE html>\n<title>clip</title>\n<a href="two.safetensors">two.safetensors</a>\n'
    (CLIP_DIR / "index.html").write_text(page, encoding="utf-8")


def main() -> None:
    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    tensors, metadata = make()
    clip = Clip(tensors, metadata)
    check_rest(clip)
    for key, box in zip(("model_bounds", "content_bounds"), clip.boxes(), strict=True):
        metadata[key] = json.dumps(box.astype(np.float32).astype(float).tolist())
    write_clip(CLIP_DIR / "two.safetensors", tensors, metadata)
    write_frames(clip)
    write_listings()
    print(f"clip: {len(clip.position)} primitives, {len(clip.center)} bones, {FRAMES} frames")


if __name__ == "__main__":
    main()
