# SPDX-License-Identifier: Apache-2.0
"""The renders the skinned clip is judged against (R-23, R-24; §2.7, §3.2, E19).

openftgs doesn't know clips, so the clip's primitives are posed here, by make_clip.py's E19, and
given to it as an ordinary `ftgs-if` model. One model holds every time the request asks for: the
posed primitives of each time are a copy of their own, centered on that time and so short-lived
that no other time shows them (E2, E3).

Writes under tests/fixtures/probes/, against clip/two.safetensors (make_clip.py runs first):
- R23_clip.*: the clip alone, at frame times, between them and past the last frame, each from
  its own camera;
- R24_clip_and_probe.*: the clip and R2_overlap_deg3 (make_probes.py), both at the identity pose
  and overlapping, in one scene.

NAME.safetensors is the posed model, NAME.request.json the request, whose times are the clip's
own, and NAME.renders.safetensors openftgs's reference renders. Like merge_posed.py's, the
reference backend draws the posed model and the player draws the clip.
"""

import math

import numpy as np
from fixture_common import (
    WORK,
    exchange_model,
    pin_threads,
    save_commands,
)
from make_clip import CLIP_DIR, Clip, check_rest
from make_probes import PROBES_DIR, camera, item, r2_overlap_deg3
from merge_posed import canonical, write_merged

WIDTH, HEIGHT, FOCAL = 96, 72, 100.0
# The frame positions x of E19: frame times, times between them, and one past the last frame.
R23_AT = (0, 1.5, 3, 3.5, 4, 5.25, 6.5, 8, 10)
R24_AT = (0, 2, 5.5, 6, 7)  # the ball passes through R2_overlap_deg3 near frame 6
# A copy lives 0.01 s; the times are at least 0.0625 s apart, so e^(−19) of it is left at the
# next one, far below `alpha_skip`.
LIFE = 0.01


def read_clip() -> Clip:
    from safetensors import safe_open

    with safe_open(CLIP_DIR / "two.safetensors", "numpy") as f:
        return Clip({key: f.get_tensor(key) for key in f.keys()}, f.metadata())  # noqa: SIM118


def posed_rows(clip: Clip, times: list[float], sh_degree: int) -> dict[str, np.ndarray]:
    """The clip's primitives at each time, as `ftgs-if` rows that show at that time alone."""
    n, count = len(clip.position), len(times)
    posed = [clip.posed(tau) for tau in times]
    sh = np.zeros((n, (sh_degree + 1) ** 2, 3), np.float32)
    sh[:, 0] = clip.color
    return {
        "position": np.concatenate([p[0] for p in posed]).astype(np.float32),
        "time_center": np.repeat(np.array(times, np.float64), n),
        "duration": np.full(n * count, LIFE),
        "velocity": np.zeros((n * count, 3), np.float32),
        "scale": np.concatenate([p[2] for p in posed]).astype(np.float32),
        "rotation": canonical(np.concatenate([p[1] for p in posed])).astype(np.float32),
        "opacity": np.tile(clip.opacity, count).astype(np.float32),
        "sh": np.tile(sh, (count, 1, 1)),
    }


def ring(times: list[float]) -> list:
    """One item per time, from a ring of eyes around the clip."""
    items = []
    for i, tau in enumerate(times):
        a = 2 * math.pi * i / len(times)
        eye = 3.6 * np.array([math.sin(a), -math.cos(a), 0.25])
        cam = camera(eye, width=WIDTH, height=HEIGHT, focal=FOCAL)
        items.append(item(i, tau, cam, WIDTH, HEIGHT))
    return items


def main() -> None:
    pin_threads()
    clip = read_clip()
    check_rest(clip)
    tau = lambda x: clip.tau0 + x / clip.rate  # noqa: E731

    times = [tau(x) for x in R23_AT]
    rows = posed_rows(clip, times, 0)
    write_merged("R23_clip", exchange_model(rows, 0, times[0], times[-1]), ring(times))

    times = [tau(x) for x in R24_AT]
    probe, _ = r2_overlap_deg3()
    rows = posed_rows(clip, times, probe.sh_degree)
    both = {key: np.concatenate([rows[key], probe.arrays[key].numpy()]) for key in rows}
    model = exchange_model(both, probe.sh_degree, probe.tau0, probe.tau1)
    write_merged("R24_clip_and_probe", model, ring(times))
    save_commands(WORK / "commands.jsonl")


if __name__ == "__main__":
    main()
