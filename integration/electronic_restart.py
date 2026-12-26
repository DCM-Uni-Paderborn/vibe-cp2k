"""Compare independent and joined electronic histories across a real Quickstep restart."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from local_portable import run_cp2k
from water_case import water

from vibe_cp2k.evaluate import Request, evaluate, resolve
from vibe_cp2k.generator import build
from vibe_cp2k.live import stage
from vibe_cp2k.mdopen import load
from vibe_cp2k.mdvalidate import validate_md
from vibe_cp2k.restarts import join
from vibe_cp2k.tracking import Tracker


def audit(root, steps):
    a, b = root / "initial", root / "restart"
    a.mkdir()
    (a / "calculation.inp").write_text(
        build(water(), {"cutoff": 120, "run": "MD", "md_wavefunction": "Occupied", "steps": steps})
    )
    run_cp2k(a, 1, 1)
    stage(a, b, steps)
    run_cp2k(b, 1, 1)
    sources = [folder / "calculation-pos-1.qvf" for folder in (a, b)]
    joined = root / "joined.qvf"
    count = join(sources, joined)
    assert count == steps * 2 + 1
    assert validate_md(joined)["frames"] == count
    lowest = 1.0
    with load(joined) as combined:
        track = Tracker(Request("mo", 8, orbital=4))
        total = 0
        for path in sources:
            with load(path) as r:
                for j in range(len(r.arrays["coords"])):
                    idx = r.links[j]["step"]
                    if j == 0 and total and idx == total - 1:
                        np.testing.assert_array_equal(
                            combined.arrays["coords"][idx], r.arrays["coords"][j]
                        )
                        continue
                    assert idx == total
                    total += 1
                    wf = resolve(combined, combined.get_section("trajectory"), idx)
                    original = resolve(r, r.get_section("trajectory"), j)
                    track.advance(combined, wf, idx)
                    lowest = min(lowest, float(np.min(track.assignment.score[:4])))
                    c = track.previous[:4]
                    raw = r.read_wavefunction_gto(original.id).mo_coefficients[:4]
                    np.testing.assert_allclose(c.conj().T @ c, raw.conj().T @ raw, atol=2e-8)
                    for field in ("density", "elf"):
                        req = Request(field, 8)
                        np.testing.assert_array_equal(
                            evaluate(combined, wf, req)[1], evaluate(r, original, req)[1]
                        )
        assert total == count and lowest > 0.7
        print(
            "occupied projector, density and ELF agree for",
            count,
            "frames, minimum overlap",
            lowest,
        )


def crossing(root, source):
    """Split just before the H4 band exchange and compare with the uninterrupted run."""
    first, second, ref = [root / name for name in ("left", "right", "full")]
    for folder, n in [(ref, 8), (first, 3)]:
        folder.mkdir()
        (folder / "calculation.inp").write_text(source.read_text().replace("STEPS 8", f"STEPS {n}"))
        run_cp2k(folder, 1, 1)
    stage(first, second, 5)
    run_cp2k(second, 1, 1)
    name = "calculation-pos-1.qvf"
    joined = root / "crossing.qvf"
    assert join([first / name, second / name], joined) == 9
    trackers = [Tracker(Request("mo", 10, orbital=2)) for _ in range(2)]
    with load(joined) as a, load(ref / name) as b:
        for i in range(9):
            records = []
            for reader, track in zip((a, b), trackers, strict=True):
                wf = resolve(reader, reader.get_section("trajectory"), i)
                track.advance(reader, wf, i)
                assert track.assignment.score[1] > 0.99
                assert np.argmax(abs(track.assignment.transform[1])) == (1 if i < 4 else 2)
                c = track.previous[1:3]
                records.append((c.conj().T @ c, evaluate(reader, wf, Request("density", 10))[1]))
            for x, y in zip(*records, strict=True):
                err = np.linalg.norm(x - y) / np.linalg.norm(y)
                assert err < 1e-4, (i, err)
    print("H4 crossing at restart: bands 2 -> 3, projector and density agree")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--crossing", type=Path, help="Use the h4-crossing.inp reference")
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        if args.crossing:
            crossing(Path(work), args.crossing)
        else:
            audit(Path(work), args.steps)
