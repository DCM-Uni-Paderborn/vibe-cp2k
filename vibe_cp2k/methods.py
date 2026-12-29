"""Structured, opt-in CP2K features beyond ground-state Quickstep."""

import math

import numpy as np

from .quickstep import _index, library, overrides, quoted, section, token


def correlation(o, axes):
    if o.correlation == "None":
        return ""
    if axes != "NONE" or o.kmesh or o.scf not in ("Auto", "Diagonalization"):
        raise ValueError(
            "The molecular correlation setup requires isolated boundaries and diagonalization."
        )
    scale = ""
    if o.correlation == "RI-MP2":
        if o.mp2_scale:
            w = np.array(o.mp2_scale.split(), float)
            if w.shape != (2,) or not np.isfinite(w).all() or np.min(w) < 0 or not w.any():
                raise ValueError(
                    "Specify finite, nonnegative OS and SS components, at least one nonzero"
                )
            scale = f"SCALE_S {w[0]:.15g}\nSCALE_T {w[1]:.15g}"
        if o.dispersion != "None" or o.admm == "On" or o.xc != "PBE":
            raise ValueError(
                "RI-MP2 uses a Hartree–Fock reference. Reset the functional to its default and disable dispersion and ADMM."
            )
        scheme = section("RI_MP2")
    else:
        gw = ""
        if o.correlation == "G0W0":
            bse = ""
            if o.bse != "Off":
                window = ""
                if o.bse_window:
                    cuts = np.array(o.bse_window.split(), float)
                    if cuts.shape != (2,) or not np.isfinite(cuts).all() or np.min(cuts) <= 0:
                        raise ValueError("Specify two positive BSE window sizes in eV")
                    window = f"ENERGY_CUTOFF_OCC [eV] {cuts[0]:.15g}\nENERGY_CUTOFF_EMPTY [eV] {cuts[1]:.15g}"
                bse = section(
                    "BSE",
                    "BSE_DIAG_METHOD FULLDIAG",
                    "SPIN_CONFIG " + o.bse.upper(),
                    "TDA " + ("ON" if o.bse_solver == "TDA" else "OFF"),
                    f"NUM_PRINT_EXC {o.bse_count}",
                    window,
                )
            gw = section(
                "GW",
                "ANALYTIC_CONTINUATION PADE",
                f"EV_GW_ITER {o.gw_iterations}",
                f"CORR_MOS_OCC {o.gw_occ}",
                f"CORR_MOS_VIRT {o.gw_virtual}",
                "CROSSING_SEARCH NEWTON",
                "RI_SIGMA_X FALSE",
                "NPARAM_PADE 16",
                bse,
            )
        scheme = section(
            "RI_RPA",
            f"RPA_NUM_QUAD_POINTS {o.quadrature}",
            gw,
            section(
                "HF",
                "FRACTION 1.0",
                section("SCREENING", "EPS_SCHWARZ 1.0E-8", "SCREEN_ON_INITIAL_P F"),
            ),
        )
    return section(
        "WF_CORRELATION",
        f"MEMORY {o.wfc_memory}",
        scale,
        "NUMBER_PROC 1",
        section(
            "INTEGRALS", section("WFC_GPW", f"CUTOFF {o.cutoff:g}", f"REL_CUTOFF {o.rel_cutoff:g}")
        ),
        scheme,
    )


def additions(o, symbols, axes):
    dft = []
    aux = {}
    if o.admm == "On":
        if o.kmesh or axes not in {"NONE", "XYZ"}:
            raise ValueError("Select isolated or fully periodic Γ-point ADMM")
        aux["AUX_FIT"] = (o.admm_file, o.admm_basis, o.admm_types)
        dft.append(
            section(
                "AUXILIARY_DENSITY_MATRIX_METHOD",
                "ADMM_PURIFICATION_METHOD " + o.admm_purify,
                "EXCH_CORRECTION_FUNC " + o.admm_correction,
                "METHOD BASIS_PROJECTION",
            )
        )
    if o.correlation != "None":
        aux["RI_AUX"] = (o.wfc_file, o.wfc_aux, o.wfc_types)
    kinds = {el: [] for el in set(symbols)}
    for role, (file, basis, types) in aux.items():
        name = library(file)
        by_kind = overrides(types, symbols)
        dft.append("BASIS_SET_FILE_NAME " + quoted(name))
        for el, lines in kinds.items():
            value = token(by_kind.get(el, basis))
            if (el, value.upper()) not in _index(name):
                raise ValueError(f"No {role} basis {value} for {el} in {name}")
            lines.append(f"BASIS_SET {role} {value}")
    if o.hubbard:
        dft.append("PLUS_U_METHOD " + o.u_method)
        seen = set()
        for row in o.hubbard.splitlines():
            if not row.strip():
                continue
            element, l, u, *hund = row.split()
            if len(hund) > 1 or (hund and not math.isfinite(float(hund[0]))):
                raise ValueError("Provide at most one finite Hund J per kind")
            if (
                element not in kinds
                or element in seen
                or int(l) not in range(4)
                or not math.isfinite(float(u))
            ):
                raise ValueError("DFT+U expects one line per element, e.g. Fe 2 4.0")
            seen.add(element)
            kinds[element].append(
                section(
                    "DFT_PLUS_U",
                    f"L {int(l)}",
                    f"U_MINUS_J [eV] {float(u):.12g}",
                    f"J [eV] {float(hund[0]):.12g}" if hund else "",
                )
            )
    return dft, kinds


def sirius(o, symbols, axes):
    if axes != "XYZ":
        raise ValueError("SIRIUS requires a three-dimensional cell")
    grid = list(map(int, o.sirius_grid.split()))
    if len(grid) != 3 or min(grid) < 1:
        raise ValueError("NGRIDK requires three positive integers")
    by_element = overrides(o.sirius_potentials, symbols)
    from .inputs import DATA

    analysis = o.sirius_results != "Energy"
    if o.run == "MD" and analysis and o.sirius_results != "Plane waves and FFT grids":
        raise ValueError("Choose Plane waves and FFT grids for direct SIRIUS MD export")
    if analysis and (not 0.001 <= o.sirius_bin <= 1 or max(grid) > 4096):
        raise ValueError("Choose a DOS bin of 0.001–1 eV and NGRIDK components ≤4096")
    path = ""
    if o.sirius_path:
        from .pw_spectra import PREFIX, path_indices

        path_indices(o.sirius_path, grid)
        path = "\n".join(PREFIX + row.strip() for row in o.sirius_path.splitlines() if row.strip())
    magnetic = o.sirius_spin != "Paired"
    soc = o.sirius_spin == "Noncollinear + SOC"
    pot = "GTH_SOC_POTENTIALS" if soc else "GTH_POTENTIALS"
    moments = []
    if magnetic:
        rows = [line.split() for line in o.site_moments.splitlines() if line.strip()]
        if len(rows) != len(symbols) or any(
            len(row) != 3 or not all(map(math.isfinite, map(float, row))) for row in rows
        ):
            raise ValueError("Supply one finite Cartesian SITE_MOMENT per atom in coordinate order")
        moments = ["SITE_MOMENT " + " ".join(row) for row in rows]
    kinds = []
    for el in dict.fromkeys(symbols):
        name = by_element.get(el, "GTH-PBE")
        if (el, name.upper()) not in _index(DATA / pot):
            raise ValueError(f"Unknown GTH potential {name} for {el}")
        kinds.append(section("KIND " + el, "POTENTIAL " + name))
    dft = section(
        "DFT",
        "POTENTIAL_FILE_NAME " + pot,
        section("XC", section("XC_FUNCTIONAL", section("GGA_X_PBE"), section("GGA_C_PBE"))),
    )
    control = section(
        "CONTROL",
        "GEN_EVP_SOLVER_NAME LAPACK",
        "STD_EVP_SOLVER_NAME LAPACK",
        "PROCESSING_UNIT " + o.pw_device,
        "VERBOSITY 3" if analysis else "VERBOSITY 1",
        'OUTPUT "file:sirius.txt"' if analysis else "",
    )
    pw = section(
        "PW_DFT",
        control,
        "# VIBE_CP2K SIRIUS_FIELDS PW"
        if o.sirius_results == "Plane waves and FFT grids"
        else "# VIBE_CP2K SIRIUS_FIELDS"
        if o.sirius_results == "All bands and FFT grids"
        else "",
        *moments,
        path,
        section("PRINT", section("DOS ON", f"DELTA_E [eV] {o.sirius_bin:.12g}"))
        if analysis
        else "",
        section(
            "PARAMETERS",
            "ELECTRONIC_STRUCTURE_METHOD pseudopotential",
            f"GK_CUTOFF {o.gk:g}",
            f"PW_CUTOFF {o.pw:g}",
            "NGRIDK " + " ".join(map(str, grid)),
            "NUM_MAG_DIMS 3" if magnetic else "",
            "SO_CORRECTION T" if soc else "",
            "USE_SYMMETRY F"
            if path
            or o.sirius_results == "Plane waves and FFT grids"
            or (o.sirius_results == "All bands and FFT grids" and not magnetic)
            else "USE_SYMMETRY " + ("T" if o.pw_symmetry == "Magnetic symmetry" else "F")
            if magnetic
            else "",
            "NUM_DFT_ITER 100",
            "SMEARING_WIDTH 0.01",
        ),
    )
    return dft + "\n" + pw, "\n".join(kinds)


def solvate(o, symbols, xyz, cell, axes):
    if axes != "XYZ" or not np.allclose(cell, np.diag(np.diag(cell))) or np.min(np.diag(cell)) < 6:
        raise ValueError("Packing water requires an orthorhombic XYZ cell at least 6 Å wide")
    rng = np.random.default_rng(o.packing_seed)
    lengths = np.diag(cell)
    positions = xyz.copy()
    water = np.array([[0, 0, 0], [0.75695, 0, 0.58588], [-0.75695, 0, 0.58588]])
    for i in range(o.nwater):
        for _ in range(1000):
            rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            candidate = water @ rot + rng.random(3) * lengths
            delta = candidate[:, None, :] - positions[None, :, :]
            distances = np.linalg.norm(delta - lengths * np.rint(delta / lengths), axis=-1)
            if np.min(distances) >= o.min_contact and np.min(distances[0]) >= 2.2:
                positions = np.vstack((positions, candidate))
                break
        else:
            raise ValueError(f"Placed only {i} waters. Enlarge the cell or reduce the count.")
    return [*symbols, *(["O", "H", "H"] * o.nwater)], positions


def motion_blocks(o, signs, xyz, offset, ranks):
    variable = ""
    blocks = []
    if o.run == "BAND" and not o.extra_motion:
        if o.images < 3:
            raise ValueError("NEB needs at least 3 images")
        if o.images % ranks and ranks % o.images:
            raise ValueError("Use MPI ranks dividing the image count or a multiple of that count")
        rows = [s.split() for s in o.endpoint.splitlines() if s.strip()]
        if [row[0] for row in rows] != list(signs) or any(len(row) != 4 for row in rows):
            raise ValueError(
                "NEB endpoint needs one element x y z row per current atom in the same order, in Å"
            )
        end = np.array([row[1:] for row in rows], float) + offset
        if not np.isfinite(end).all() or np.allclose(end, xyz):
            raise ValueError("NEB needs a distinct, finite endpoint")

        def replica(points):
            return section(
                "REPLICA", section("COORD", *(" ".join(f"{v:.12g}" for v in x) for x in points))
            )

        blocks.append(
            section(
                "BAND",
                "BAND_TYPE " + o.neb,
                f"NUMBER_OF_REPLICA {o.images}",
                f"NPROC_REP {max(1, ranks // o.images)}",
                f"K_SPRING {o.spring}",
                section(
                    "OPTIMIZE_BAND",
                    "OPT_TYPE " + o.band_optimizer,
                    section(o.band_optimizer.removesuffix("2"), f"MAX_STEPS {o.band_iterations}"),
                ),
                replica(xyz),
                replica(end),
            )
        )
    if o.metadyn in ("Multiple CVs", "Well-tempered", "Umbrella"):
        from .sampling import configure

        variable, sampling = configure(o, len(signs))
        blocks.extend(sampling)
    if o.metadyn == "Distance":
        atoms = list(map(int, o.distance_atoms.split()))
        if len(atoms) != 2 or len(set(atoms)) != 2 or min(atoms) < 1 or max(atoms) > len(signs):
            raise ValueError("Select two distinct atom numbers for the distance")
        variable = section("COLVAR", section("DISTANCE", "ATOMS " + " ".join(map(str, atoms))))
        blocks.append(
            section(
                "FREE_ENERGY",
                section(
                    "METADYN",
                    "DO_HILLS T",
                    f"NT_HILLS {o.hill_steps}",
                    f"WW [hartree] {o.hill_height}",
                    section("METAVAR", "COLVAR 1", f"SCALE [bohr] {o.hill_width}"),
                ),
            )
        )
    return variable, blocks
