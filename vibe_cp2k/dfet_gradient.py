"""Projected, optimized CP2K density-functional embedding with analytic response.

The external potential is local on the GPW grid. Hold the fractional Fourier
basis fixed for every nuclear derivative at fixed cell. The adjoint includes
the reaction of all three low-level densities to the potential.
"""

import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .response_io import (
    clean_environment,
    matrices,
    native_input,
    select_engine,
    write_density,
    write_field,
)
from .socket_gradient import adjoint, canonical, read_ao, transpose


def modes(text):
    rows = np.array([list(map(float, row.split())) for row in text.splitlines() if row.strip()])
    if (
        rows.ndim != 2
        or rows.shape[1] != 4
        or not np.isfinite(rows).all()
        or not (rows[:, :3] == np.rint(rows[:, :3])).all()
        or np.any((rows[:, :3] == 0).all(axis=1))
    ):
        raise ValueError("Provide nonzero integer reciprocal triples and phase in radians")
    return rows


class System:
    def __init__(self, wd, body, q, threads):
        from .runtime import DATA

        self.wd = Path(wd)
        self.wd.mkdir()
        self.q = q
        self.engine, self.protocol = select_engine("dfet")
        self.env = clean_environment(os.environ) | {
            "CP2K_DATA_DIR": str(DATA),
            "OMP_NUM_THREADS": str(threads),
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        self.body = body.replace(
            "&END DFT", "&EXTERNAL_POTENTIAL\n FUNCTION 0*X\n &END EXTERNAL_POTENTIAL\n&END DFT"
        ).replace("&XC\n", "&XC\n2ND_DERIV_ANALYTICAL T\n")
        if "METHOD GPW" not in self.body or "UKS T" in self.body:
            raise ValueError("Projected DFET requires GPW and paired spins")
        self.iteration = 0

    def call(self, coeff, batch=None, fields=None, w=None):
        mode = "EXPORT" if batch is None else ("KERNEL" if w is None else "FORCE")
        text = self.body
        if w is not None:
            text = text.replace("RUN_TYPE ENERGY", "RUN_TYPE ENERGY_FORCE").replace(
                "&END FORCE_EVAL",
                "&PRINT\n&FORCES ON\nFILENAME =response.forces\nNDIGITS 16\n&END FORCES\n&END PRINT\n&END FORCE_EVAL",
            )
        with tempfile.TemporaryDirectory(dir=self.wd, prefix=".dfet-") as work:
            dest = Path(work)
            native = self.protocol == "native"
            params = [coeff]
            if batch is not None:
                m, ns, n, _ = batch.shape
                params += [coeff] + list(fields if fields is not None else np.tile(coeff, (m, 1)))
                if len(params) != m + 2:
                    raise ValueError("DFET probe and field counts must agree")
            if native:
                text = native_input(text, "FOCK" if mode == "KERNEL" else mode, field=True)
                write_field(dest, self.q, params)
                if batch is not None:
                    write_density(dest, np.concatenate((self.p[None], batch)), w)
                field = "response-field.dat"
                env = self.env
            else:
                if batch is not None:
                    with (dest / "response-input.bin").open("xb") as f:
                        np.array([n, ns, m + 1], dtype="i4").tofile(f)
                        self.p.tofile(f)
                        np.asarray(batch, "f8").tofile(f)
                        if w is not None:
                            np.asarray(w, "f8").tofile(f)
                field = "response-fields.bin"
                with (dest / field).open("xb") as f:
                    np.array([len(self.q), len(params) - 1], dtype="i4").tofile(f)
                    self.q.astype("f8").tofile(f)
                    np.array(params, dtype="f8").tofile(f)
                env = self.env | {"CP2K_AO_RESPONSE": "DFET_" + mode}
            (dest / "probe.inp").write_text(text)
            with (self.wd / "last.out").open("w") as log:
                run = subprocess.run(
                    [str(self.engine), "-i", "probe.inp"],
                    cwd=dest,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            body = (self.wd / "last.out").read_text(errors="replace")
            if run.returncode or "SCF run NOT converged" in body:
                raise RuntimeError(f"Unconverged CP2K DFET {mode}. See {self.wd}/last.out")
            if batch is None:
                self.sizes, self.s, self.f, self.p = (
                    matrices(dest) if native else read_ao(dest / "response-ao.bin")
                )
                self.e, self.c, self.occ = canonical(self.s, self.f, self.p)
                self.energy = float(re.findall(r"(?m)^\s*ENERGY\|.*?\[hartree\]\s+(\S+)", body)[-1])
                self.u = coeff.copy()
                self.iteration += 1
                (self.wd / "calculation.inp").write_text(text)
                (self.wd / "calculation.out").write_text(body)
                (self.wd / field).write_bytes((dest / field).read_bytes())
                return
            data = (
                matrices(dest, (m + 1, ns, n, n))
                if native
                else np.fromfile(dest / "response-output.bin", "f8").reshape(m + 1, ns, n, n)
            )
            if np.max(abs(data[0] - self.f)) > 1.0e-6:
                raise ValueError("Inconsistent reference Fock matrix")
            if w is None:
                return data[1:] - data[:1]
            force = np.array(
                [
                    list(map(float, row.split()[-3:]))
                    for row in (dest / "response.forces").read_text().splitlines()
                    if re.match(r"^\s*\d+\s+\d+\s+[A-Za-z]", row)
                ]
            )
            if force.shape != (len(self.sizes), 3):
                raise ValueError("Missing embedded forces")
            return force

    def station(self, u, derivative=True):
        self.call(u)
        if not hasattr(self, "b"):
            self.b = self.call(
                u, np.broadcast_to(self.p, (len(u), *self.p.shape)), u + np.eye(len(u))
            )
        self.rho = np.einsum("asij,sij->a", self.b, self.p)
        if derivative:
            y = 2 * transpose(self.c) @ self.b @ self.p @ self.s @ self.c
            # Reuse the occupied-virtual response for all perturbations.
            k = None

            def kernel(pert):
                nonlocal k
                if k is None:
                    k = self.call(u, pert + self.p)
                return k

            self.z = np.stack([adjoint(self.e, self.c, self.occ, yi, kernel) for yi in y])
            self.chi = np.einsum("asij,bsij->ab", self.b, self.z)
            if not np.allclose(self.chi, self.chi.T, atol=2.0e-6):
                raise ValueError("Asymmetric CP2K density response")

    def gradient(self, scale, multiplier):
        # The first derivative of the constrained Lagrangian is affine in
        # the tangent of both density and potential. Evaluate both signs.
        if scale:
            w = (self.c * (self.e * self.occ)[:, None, :]) @ transpose(self.c)
            value = -scale * self.call(self.u, self.p[None], w=w)
        else:
            value = np.zeros((len(self.sizes), 3))
        if multiplier is None:
            return value
        z = np.einsum("a,asij->sij", multiplier, self.z)
        k = self.call(self.u, (self.p + z)[None], fields=[self.u + multiplier])[0]
        y = 2 * (self.f @ z + k @ self.p)
        w = (y @ self.c @ transpose(self.c) + self.c @ transpose(self.c) @ transpose(y)) / 4
        plus = self.call(self.u, (self.p + z)[None], [self.u + multiplier], w)
        minus = self.call(self.u, (self.p - z)[None], [self.u - multiplier], -w)
        return value - (plus - minus) / 2


def optimize(systems, kappa, tol, iterations):
    env, cluster, full, high = systems
    n = len(full.q)
    u = np.zeros(n)
    full.station(u)
    history = []
    for step in range(iterations):
        for frag in (env, cluster):
            frag.station(u)
        r = env.rho + cluster.rho - full.rho - kappa * u
        history.append(float(np.max(abs(r))))
        a = env.chi + cluster.chi - kappa * np.eye(n)
        if np.linalg.eigvalsh((a + a.T) / 2).max() >= 0:
            raise ValueError(
                "Unstable subsystem response. Increase the field penalty or change the embedding basis"
            )
        if history[-1] < tol:
            break
        u -= np.linalg.solve(a, r)
    else:
        raise ValueError(f"Unconverged DFET projected residual {history[-1]:g}")
    high.station(u, False)
    lam = np.linalg.solve(a.T, cluster.rho - high.rho)
    # L = E_ref + E_high[v] - E_cluster[v] + lam . r.
    return {
        "energy_Ha": full.energy + high.energy - cluster.energy,
        "field_Ha": u.tolist(),
        "adjoint_Ha": lam.tolist(),
        "residual_history": history,
        "potential_basis": full.q.tolist(),
        "penalty_inverse_Ha": kappa,
        "method": "Projected GPW DFET",
        "components_Ha": [x.energy for x in systems],
    }


def components(st, opts, charge, mult):
    import json

    from .edit import Block, parse
    from .generator import build, indices, options
    from .subsystems import _blocks

    o = options(opts)
    if mult != 1 or o.embed_source:
        raise ValueError("Use the generated paired-spin EMBED model")
    groups = json.loads(o.embed_indices)
    selected = set(indices(o.embed_cluster or str(len(groups)), len(groups)))
    env, cl = [], []
    for i, ids in enumerate(groups, 1):
        (cl if i in selected else env).extend(ids)
    root = parse(build(st, opts, charge, mult, ranks=1))
    _main, *parts = _blocks(root, "FORCE_EVAL")
    (control,) = _blocks(root, "GLOBAL")
    for part, ids in zip(parts, [env, cl, sorted(env + cl), cl], strict=True):
        # The four CP2K subsystems use the same maps, basis, potentials,
        # electron counts and cell as the generated native EMBED input.
        part.children = [
            b for b in part.children if not isinstance(b, Block) or b.name.upper() != "PROPERTIES"
        ]
        (dft,) = _blocks(part, "DFT")
        (qs,) = _blocks(dft, "QS")
        qs.children = [b for b in qs.children if isinstance(b, str) and "_EMBED_SUBSYS" not in b]
        text = "\n".join([*control.lines(), *part.lines()]) + "\n"
        text = re.sub(r"EPS_SCF\s+\S+", "EPS_SCF 1e-10", text)
        if "PERIODIC NONE" not in text:
            raise ValueError("Use molecular boundaries for projected DFET")
        yield np.asarray(ids) - 1, text


def run(st, opts, cfg, wd, plan, charge, mult):
    import json

    q = modes(cfg["embedding_modes"])
    kappa = cfg["embedding_penalty"]
    if not 0 < kappa < np.inf or plan.ranks != 1:
        raise ValueError("Choose a positive DFET penalty and one MPI rank")
    maps, parts = zip(*components(st, opts, charge, mult), strict=True)
    systems = [System(wd / f"component-{i}", body, q, plan.threads) for i, body in enumerate(parts)]
    report = optimize(systems, kappa, 1.0e-7, 30)
    lam = np.array(report["adjoint_Ha"])
    gradient = np.zeros((len(maps[2]), 3))
    for ids, frag, scale, adj in zip(
        maps, systems, [0, -1, 1, 1], [lam, lam, -lam, None], strict=True
    ):
        gradient[ids] += frag.gradient(scale, adj)
    if not np.isfinite(gradient).all():
        raise ValueError("Nonfinite DFET gradient")
    report.update(
        response_protocol=systems[0].protocol,
        gradient_Ha_bohr=gradient.tolist(),
        atom_maps_1based=[(m + 1).tolist() for m in maps],
    )
    (wd / "dfet.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
