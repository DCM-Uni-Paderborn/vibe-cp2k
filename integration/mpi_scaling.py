"""Compare repeated single-point timings against one MPI rank on one GPU."""

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import median


def timing(log, ranks):
    """Read the maximum total wall time in the final CP2K timing table."""
    text = log.read_text()
    if (
        text.count("PROGRAM ENDED AT") != 1
        or "SCF run NOT converged" in text
        or "[ABORT]" in text
        or ("CP2K/SIRIUS:" in text and "ground state is converged" not in text)
        or len(re.findall(r"(?m)^\s*ENERGY\| Total FORCE_EVAL \([^)]+\) energy ", text)) != 1
    ):
        raise ValueError(f"{log}: need one successfully completed single point")
    if re.findall(r"Total number of message passing processes\s+(\d+)", text) != [str(ranks)]:
        raise ValueError(f"{log}: wrong MPI rank count")
    if re.findall(r"Number of threads for this process\s+(\d+)", text) != ["1"]:
        raise ValueError(f"{log}: expected one OpenMP thread per rank")
    matches = re.findall(r"(?m)^[ \t]*CP2K[ \t]+1(?:[ \t]+\S+){4}[ \t]+(\S+)[ \t]*$", text)
    if len(matches) != 1:
        raise ValueError(f"{log}: need one CP2K timing row")
    seconds = float(matches[0])
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{log}: invalid time")
    return seconds


def summarize(series, root):
    """Use one series per workload. GPU allocation is supplied by the caller."""
    seen, inputs = set(), set()
    groups = defaultdict(list)
    for run in series:
        ranks, gpus = run["ranks"], run["gpus"]
        if type(ranks) is not int or type(gpus) is not int or not 1 <= gpus <= ranks:
            raise ValueError("Check MPI ranks and GPU count")
        for folder in run["samples"]:
            path = root / folder
            log = path / "calculation.out"
            stat = log.stat()
            identity = (stat.st_dev, stat.st_ino)
            if identity in seen:
                raise ValueError(f"Duplicate measurement {log}")
            seen.add(identity)
            inputs.add(hashlib.sha256((path / "calculation.inp").read_bytes()).hexdigest())
            groups[ranks, gpus].append(timing(log, ranks))
    if (1, 1) not in groups or len(groups) < 2:
        raise ValueError("Need a 1/1 baseline and a second configuration")
    if len(inputs) != 1:
        raise ValueError("All input decks must be identical")
    sizes = {len(values) for values in groups.values()}
    if len(sizes) != 1 or min(sizes) < 3:
        raise ValueError("Use the same number of samples (at least three) per configuration")
    base = median(groups[1, 1])
    rows = []
    for (ranks, gpus), seconds in sorted(groups.items()):
        middle = median(seconds)
        speedup = base / middle
        rows.append(
            {
                "ranks": ranks,
                "gpus": gpus,
                "seconds": seconds,
                "median_s": middle,
                "mad_s": median(abs(t - middle) for t in seconds),
                "speedup": speedup,
                "mpi_efficiency": speedup / ranks,
            }
        )
    return {"input_sha256": inputs.pop(), "results": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    path = parser.parse_args().manifest
    print(
        json.dumps(summarize(json.loads(path.read_text()), path.parent), indent=2, allow_nan=False)
    )
