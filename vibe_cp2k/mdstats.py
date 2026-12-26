"""Online statistics over consecutive CP2K MD energy files, including restarts."""

import math
from dataclasses import dataclass
from pathlib import Path


@dataclass
class _Moment:
    mean: float = 0.0
    m2: float = 0.0

    def add(self, x, count):
        delta = x - self.mean
        self.mean += delta / count
        self.m2 += delta * (x - self.mean)


def _records(path):
    with Path(path).open(encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, 1):
            fields = line.partition("#")[0].split()
            if not fields:
                continue
            try:
                step = int(fields[0])
                t, kinetic, temp, potential, conserved, elapsed = map(float, fields[1:])
                if (
                    step < 0
                    or min(kinetic, temp, elapsed) < 0
                    or not all(
                        map(math.isfinite, (t, kinetic, temp, potential, conserved, elapsed))
                    )
                ):
                    raise ValueError
            except ValueError:
                raise ValueError(f"{path}:{lineno}: invalid CP2K MD energy record") from None
            yield step, t, kinetic, temp, potential, conserved


def audit_energy(paths, equilibrate_fs=0.0):
    """Check a fixed step/time stride and fit the conserved quantity versus time.

    A restart may repeat the last sample once, with the same physical columns.
    Wall time may differ. All records, including equilibration, are checked.
    """
    if not math.isfinite(equilibrate_fs) or equilibrate_fs < 0:
        raise ValueError("Equilibration time must be finite and nonnegative")
    first = last = None
    stride = dt = None
    read = used = duplicates = segments = 0
    temp, kin, pot, time, cons = (_Moment() for _ in range(5))
    covariance = 0.0
    for path in paths:
        segments += 1
        added = False
        for line, row in enumerate(_records(path)):
            step, t, k, temperature, p, c = row
            if first is None:
                first = row
            if last is not None:
                if line == 0 and row == last:
                    duplicates += 1
                    continue
                if stride is None:
                    stride = step - last[0]
                    dt = t - last[1]
                if (
                    stride <= 0
                    or dt <= 0
                    or step - last[0] != stride
                    or not math.isclose(t - last[1], dt, abs_tol=1.1e-6, rel_tol=1.0e-9)
                ):
                    raise ValueError(f"{path}: inconsistent MD step or time at step {step}")
            last = row
            read += 1
            added = True
            if t - first[1] < equilibrate_fs:
                continue
            used += 1
            time_delta = t - time.mean
            time.add(t, used)
            temp.add(temperature, used)
            kin.add(k, used)
            pot.add(p, used)
            cons.add(c, used)
            covariance += time_delta * (c - cons.mean)
        if not added:
            raise ValueError(f"{path}: no new MD samples")
    if used < 2 or time.m2 <= 0:
        raise ValueError("Need at least two production samples at distinct times")
    result = {
        "segments": segments,
        "samples": read,
        "production_samples": used,
        "repeated_boundaries": duplicates,
        "first_step": first[0],
        "last_step": last[0],
        "stride": stride,
        "sample_interval_fs": dt,
        "duration_ps": (last[1] - first[1]) / 1000.0,
        "temperature_mean_K": temp.mean,
        "temperature_std_K": math.sqrt(temp.m2 / (used - 1)),
        "kinetic_mean_Ha": kin.mean,
        "potential_mean_Ha": pot.mean,
        "conserved_drift_Ha_per_ps": 1000.0 * covariance / time.m2,
    }
    if not all(math.isfinite(x) for x in result.values()):
        raise ValueError("Non-finite MD statistics")
    return result
