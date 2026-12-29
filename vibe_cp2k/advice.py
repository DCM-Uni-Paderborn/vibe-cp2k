"""Property-driven starting points with a native CP2K preflight."""

import json

import numpy as np


def mesh(cell, axes, spacing):
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Check reciprocal spacing")
    lengths = 2 * np.pi * np.linalg.norm(np.linalg.inv(cell).T, axis=1)
    return [
        int(np.ceil(b / spacing)) if axis in axes else 1
        for axis, b in zip("XYZ", lengths, strict=True)
    ]


def allocation(cores, atoms, nk):
    if cores < 1:
        raise ValueError("Choose a positive CPU budget")
    limit = min(cores, max(1, atoms // 8, nk))
    ranks = max(
        i for i in range(1, limit + 1) if cores % i == 0 and (nk == 1 or nk % i == 0 or i % nk == 0)
    )
    return {"ranks": ranks, "threads": min(8, cores // ranks)}


def run(mode, xyz, cfg, opts, folder, plan, charge, mult):
    from .core import SYMBOL_TO_Z
    from .dynamics import image
    from .electronic import keyword
    from .generator import build, geometry, options
    from .inputs import _index
    from .runtime import preflight

    level = ["Fast", "Balanced", "Tight"].index(cfg["quality"])
    boundary = keyword(cfg["periodic"])
    selected = choose(cfg, opts)
    base = {
        "boundary": boundary,
        "box": cfg["box"],
        "run": cfg["task"],
        "method": "Quickstep",
        "electronic": "GPW",
        "xc": "PBE",
    }
    symbols, x, cell, axes, _ = geometry(xyz, options(base))
    electrons = sum(SYMBOL_TO_Z[s] for s in symbols) - charge
    if selected not in ("FIST", "EIP", "MACE", "DeepMD", "NequIP", "Allegro") and (
        electrons < mult - 1 or (electrons - mult + 1) % 2
    ):
        raise ValueError("Charge and multiplicity violate electron parity")
    pbc = [a in axes for a in "XYZ"]
    if charge and any(pbc):
        raise ValueError(
            "Review neutralisation and finite-size corrections for charged periodic systems"
        )
    notes = []
    for i, r in enumerate(x[:-1]):
        distances = np.linalg.norm(image(x[i + 1 :] - r, cell, pbc), axis=1)
        if min(distances) < 0.3:
            raise ValueError("Overlapping atoms, including periodic images")
        if min(distances) < 0.6:
            notes.append(f"Check short contact near atom {i + 1}")
    grid = mesh(cell, axes, cfg["spacing"])
    metal = cfg["system"] == "Metal"
    if selected not in ("GPW", "SIRIUS"):
        grid = [1, 1, 1]
    if selected == "QMMM" and not cfg["qm_atoms"].strip():
        raise ValueError("Choose the reactive region explicitly")
    if metal and selected in ("PM6", "DFTB", "GFN1-xTB · native", "GFN2-xTB", "GAPW"):
        raise ValueError("Choose a k-sampled reference for a metal")
    if selected == "EIP" and cfg["task"] != "MD":
        raise ValueError("Choose MD for EIP silicon")
    if cfg["task"] == "CELL_OPT" and axes != "XYZ":
        raise ValueError("Cell optimisation needs a periodic bulk model")
    parallel = allocation(int(cfg["cores"]), len(x), int(np.prod(grid)))
    settings = base | {"wavefunction": "Off"}
    notes.append(f"{cfg['intent']} → {selected}. {len(x)} sites, boundary {axes}.")
    if cfg["task"] == "MD":
        settings.update(ensemble="NVE", dt=0.25 if "H" in symbols else 0.5, steps=10)
        notes.append("Short NVE energy-drift check. Equilibrate before sampling.")
    if selected in ("GPW", "QMMM"):
        idx = _index("BASIS_MOLOPT")
        choices = ["TZVP-MOLOPT-GTH", "DZVP-MOLOPT-GTH", "DZVP-MOLOPT-SR-GTH"][2 - level :]
        mapping = {}
        for s in sorted(set(symbols)):
            basis = next((k for k in choices if (s, k) in idx), None)
            if not basis:
                raise ValueError(
                    f"No candidate MOLOPT basis for {s}. Choose a compatible library manually"
                )
            mapping[s] = basis
            if basis != choices[0]:
                notes.append(f"{s} uses available fallback {basis}")
        settings.update(
            basis_by_element=json.dumps(mapping),
            cutoff=[300, 500, 700][level],
            rel_cutoff=[40, 60, 80][level],
            eps=[1e-5, 1e-6, 1e-8][level],
            scf="Smearing" if metal else "Diagonalization" if any(pbc) else "OT",
            kmesh=" ".join(map(str, grid)) if any(pbc) and selected == "GPW" else "",
        )
        if metal:
            settings["mos"] = max(8, len(x) // 2)
        notes.append(
            "Converge basis, both cutoffs and reciprocal mesh against the intended observable."
        )
    if selected == "GAPW":
        if any(pbc):
            notes.append("Gamma-only GAPW starting point. Check finite-size errors.")
        settings.update(
            electronic="GAPW",
            cutoff=[500, 800, 1100][level],
            rel_cutoff=[60, 80, 100][level],
            ae_file="EMSL_BASIS_SETS",
            ae_basis=["Ahlrichs-def2-SVP", "Ahlrichs-def2-TZVP", "Ahlrichs-def2-QZVP"][level],
        )
        notes.append(
            "Check all-electron basis coverage, relativistic effects and core convergence."
        )
    elif selected in ("PM6", "DFTB", "GFN1-xTB · native", "GFN2-xTB"):
        settings.update(electronic=selected)
        notes.append(
            "Validate parameter coverage and benchmark relative energies against a higher level."
        )
    elif selected == "SIRIUS":
        if axes != "XYZ":
            raise ValueError("Use a three-dimensional bulk cell for SIRIUS")
        settings.update(
            method="SIRIUS",
            pw=[16, 20, 24][level],
            gk=[5, 6, 8][level],
            sirius_grid=" ".join(map(str, grid)),
        )
        notes.append(
            "Check SIRIUS build, pseudopotentials, smearing and plane-wave cutoff convergence."
        )
    elif selected == "EIP":
        settings.update(method="EIP")
        notes.append("Check the range of the silicon parametrisation.")
    elif selected in ("FIST", "QMMM"):
        settings.update(method=selected)
        settings.update(classical(cfg, opts, symbols, cell, axes))
        if selected == "QMMM":
            settings.update(
                qm_atoms=cfg["qm_atoms"],
                qm_charge=opts.get("qm_charge", 0),
                qm_box=opts.get("qm_box", ""),
                coupling="GAUSS",
            )
            if settings["potential"] in ("CHARMM PSF", "AMBER topology"):
                settings.update(qm_boundary="Auto links and integer charge")
            notes.append(
                "Review every link, charge, QM box and boundary distance. Benchmark the QM region."
            )
        notes.append("Validate force-field provenance, atom order, charges and cutoff.")
    elif selected in ("MACE", "DeepMD", "NequIP", "Allegro"):
        if not cfg["trained_model"]:
            raise ValueError("Supply the model trained for this chemistry")
        settings.update(
            method="FIST",
            potential=selected,
            model=str(cfg["trained_model"]),
            order=opts.get("order", ""),
        )
        notes.append(
            "Check the training domain, element order, CP2K inference backend and validation forces."
        )
    elif selected != "GPW":
        raise ValueError("Unknown physical model")
    text = build(xyz, settings, charge, mult, ranks=parallel["ranks"])
    (folder / "calculation.inp").write_text(text)
    notes.extend(preflight(folder))
    notes.append("The CP2K syntax check does not verify physical accuracy or backend availability.")
    (folder / "settings.json").write_text(json.dumps(settings, indent=2))
    return {
        "settings": settings,
        "parallel": parallel,
        "mesh": grid,
        "notes": notes,
        "native_check": True,
    }


def choose(cfg, opts):
    if cfg["model_choice"] != "Automatic":
        return cfg["model_choice"]
    return {
        "Valence": "GPW",
        "Screening": "DFTB" if cfg["periodic"] == "XYZ" else "GFN1-xTB · native",
        "All electron": "GAPW",
        "Local reaction": "QMMM",
        "Classical": "FIST",
        "Trained potential": opts.get("potential")
        if opts.get("potential") in ("DeepMD", "NequIP", "Allegro")
        else "MACE",
        "Plane waves": "SIRIUS",
        "Silicon dynamics": "EIP",
    }[cfg["intent"]]


def classical(cfg, opts, symbols, cell, axes):
    if bool(cfg["psf_path"]) != bool(cfg["prm_path"]) or (cfg["psf_path"] and cfg["amber_path"]):
        raise ValueError("Select one complete classical topology")
    if cfg["psf_path"]:
        return {
            "potential": "CHARMM PSF",
            "psf_path": str(cfg["psf_path"]),
            "prm_path": str(cfg["prm_path"]),
        }
    if cfg["amber_path"]:
        return {"potential": "AMBER topology", "amber_path": str(cfg["amber_path"])}
    if opts.get("lj"):
        model = {"potential": "Lennard-Jones", "lj": opts["lj"]}
    elif set(symbols) == {"Ar"}:
        model = {"potential": "Lennard-Jones", "lj": "Ar 119.8 3.405 0"}
    elif list(symbols) == ["O", "H", "H"] * (len(symbols) // 3):
        model = {"potential": "Water · flexible"}
    else:
        raise ValueError(
            "Provide validated nonbonded parameters or a bonded topology for this composition"
        )
    if axes != "NONE":
        h = min(1 / np.linalg.norm(np.linalg.inv(cell), axis=0))
        if h < 12.5:
            raise ValueError("Enlarge the MM box for a 6 Å cutoff")
        model.update(rcut=min(10.0, 0.48 * h))
    return model
