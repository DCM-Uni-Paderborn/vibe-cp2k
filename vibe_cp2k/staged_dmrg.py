"""Warm up the CP2K block2 client in stages for each new embedding potential."""

import importlib
import json
import sys
import tempfile
from pathlib import Path


def main():
    sys.path.insert(0, sys.argv[1])
    client = importlib.import_module("client-dmrg")
    stages = json.loads(sys.argv[2])
    args = client.parse_args(sys.argv[3:])
    previous = 2
    for bond, sweeps in stages:
        if not (
            type(bond) is type(sweeps) is int
            and previous <= bond <= args.bond_dimension
            and sweeps >= 4
        ):
            raise ValueError("Invalid preliminary DMRG stage")
        previous = bond

    def prepare(eri, nelec, options, sab=None):
        restart = options.restart

        def solve(h1):
            nonlocal restart
            with tempfile.TemporaryDirectory(dir=".") as scratch:
                progress = []
                start = restart
                for bond, sweeps in stages:
                    path = Path(scratch) / "warm.mps"
                    # Warmup states are isolated. Only the final stage can publish a result.
                    warm = vars(options) | {
                        "bond_dimension": bond,
                        "sweeps": sweeps,
                        "restart": start,
                        "checkpoint": path,
                        "energy_tol": float("inf"),
                        "max_discarded_weight": None,
                        "residual_tol": None,
                    }
                    state, _ = client.prepare(eri, nelec, type(options)(**warm), sab)(h1)
                    progress.append(state.energy)
                    start = path
                final = type(options)(**(vars(options) | {"restart": start}))
                state, extra = client.prepare(eri, nelec, final, sab)(h1)
                extra.update(warmup=stages, warmup_energies=progress, restarted=bool(restart))
                restart = options.checkpoint or restart
                return state, extra

        return solve

    client.connect(args, prepare)


if __name__ == "__main__":
    main()
