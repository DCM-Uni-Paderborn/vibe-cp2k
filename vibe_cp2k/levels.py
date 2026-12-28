"""Molecular population and orbital tables and scalar periodic gaps."""

import re

import numpy as np


def orbital_free(text):
    blocks = text.split("*** SCF run converged in")
    if len(blocks) != 2:
        return {}
    data = {"method": "OFGPW"}
    for key, label in (
        ("grid_electronic_charge_e", "Electronic density on regular grids"),
        ("grid_net_charge_e", "Total charge density on r-space grids"),
        ("hartree_Ha", "Hartree energy"),
        ("core_hamiltonian_Ha", "Core Hamiltonian energy"),
        ("xc_including_kinetic_functional_Ha", "Exchange-correlation energy"),
        ("total_Ha", "Total energy"),
    ):
        values = re.findall(r"(?m)^[ \t]*" + re.escape(label) + r":[ \t]+([-\d.eE+]+)", blocks[1])
        if len(values) == 1:
            data[key] = float(values[0])
    return data if "total_Ha" in data else {}


def levels(text, *, final_table=False):
    report = {}
    for key, label in (("gap", "gap_Ha"), ("free energy", "free_energy_Ha")):
        hit = re.findall(
            r"(?m)^\s*ENERGY\| Total FORCE_EVAL\s+\(\s*SIRIUS\s*\)\s+"
            + key
            + r"\s+\[hart\w*\]?\s+(\S+)",
            text,
        )
        if hit:
            report[label] = float(hit[-1])
    if report:
        report["method"] = "SIRIUS"
        return report
    sections = re.findall(
        r"(?ms)^[ \t]*(?:MULLIKEN )?POPULATION ANALYSIS\s*\n(.*?)(?=^\s*# Total charge)", text
    )
    if not sections:
        return report
    atoms = []
    spin = "Spin moment" in sections[-1]
    for line in sections[-1].splitlines():
        fields = line.split()
        if not fields or not fields[0].isdigit():
            continue
        if len(fields) not in ((6, 7) if spin else (4, 5)) or int(fields[0]) != len(atoms) + 1:
            return report
        atoms.append([float(v) for v in fields[-4 if spin else -2 :]])
    if not atoms:
        return report
    if spin:
        alpha, beta, charges, moments = np.array(atoms).T
        if not np.allclose(alpha - beta, moments, atol=2e-6):
            return report
        populations = alpha + beta
        report["spin_population_e"] = moments.tolist()
    else:
        populations, charges = np.array(atoms).T
    report["population_e"] = populations.tolist()
    report["net_charge_e"] = charges.tolist()
    chunks = re.split(
        r"(?m)^ MO\| ((?:ALPHA |BETA )?)EIGENVALUES, OCCUPATION NUMBERS, AND SPHERICAL EIGENVECTORS[ \t]*$",
        text,
    )[1:]
    labels = ["ALPHA ", "BETA "] if spin else [""]
    if final_table:
        chunks = chunks[-2 * len(labels) :]
    if chunks[::2] != labels:
        return report
    channels = [_orbitals(raw.split("MO| E(Fermi)", 1)[0]) for raw in chunks[1::2]]
    if not all(channels):
        return report
    if spin:
        if any(channels[0][key] != channels[1][key] for key in ("ao_atoms_1based", "ao_labels")):
            return report
        report.update({k: channels[0][k] for k in ("ao_atoms_1based", "ao_labels")})
        report["spin_orbitals"] = dict(zip(("alpha", "beta"), channels, strict=True))
    else:
        report.update(channels[0])
    labels = np.array(report["ao_atoms_1based"]) - 1
    products = []
    for channel in channels:
        c = np.asarray(channel["mo_coefficients"])
        occ = channel["occupations"]
        if (
            len(occ) != len(labels)
            or set(labels) != set(range(len(atoms)))
            or np.linalg.cond(c) >= 1e6
        ):
            return report
        products.append(np.linalg.solve(c.T, (c * occ).T).T)
    ps = sum(products)
    check = np.bincount(labels, weights=ps.diagonal())
    if np.allclose(check, populations, rtol=0, atol=5.0e-5):
        pairs = []
        for a in range(len(atoms)):
            for b in range(a + 1, len(atoms)):
                mask = np.ix_(labels == a, labels == b)
                order = sum((block[mask] * block.T[mask]).sum() for block in products) * len(
                    products
                )
                pairs.append([a + 1, b + 1, float(order)])
        report["mayer_1based"] = pairs
    return report


def _orbitals(raw):
    report = {}
    rows = [
        s.strip()[3:].split()
        for s in raw.splitlines()
        if s.strip().startswith("MO|") and s.strip() != "MO|"
    ]
    cols = []
    labels = []
    kinds = []
    energies = []
    occ = []
    i = 0
    while i < len(rows) and rows[i][0].isdigit():
        head = rows[i]
        n = len(head)
        if (
            list(map(int, head)) != list(range(len(occ) + 1, len(occ) + n + 1))
            or i + 2 >= len(rows)
            or any(len(row) != n for row in rows[i + 1 : i + 3])
        ):
            return report
        energies.extend(map(float, rows[i + 1]))
        occ.extend(map(float, rows[i + 2]))
        i += 3
        block = []
        indices = []
        orbitals = []
        while (
            i < len(rows)
            and len(rows[i]) >= n + 3
            and rows[i][0].isdigit()
            and rows[i][1].isdigit()
            and not rows[i][2].isdigit()
        ):
            if int(rows[i][0]) != len(block) + 1:
                return report
            indices.append(int(rows[i][1]) - 1)
            orbitals.append(" ".join(rows[i][2:-n]))
            block.append(list(map(float, rows[i][-n:])))
            i += 1
        if not block or (labels and (labels != indices or kinds != orbitals)):
            return report
        labels = indices
        kinds = orbitals
        cols.append(np.array(block))
    if not cols:
        return report
    c = np.column_stack(cols)
    report.update(
        orbital_energies_Ha=energies,
        occupations=occ,
        ao_atoms_1based=(np.array(labels) + 1).tolist(),
        ao_labels=kinds,
        mo_coefficients=c.tolist(),
    )
    return report
