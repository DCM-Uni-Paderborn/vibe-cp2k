"""Entry points for stock applications. Keep imports independent of the other hosts."""

import json

SPINOR_KIND = "x_cp2k.spinors"
LEGACY_SPINOR_KIND = "x_vibyverse.spinors"

_RUNS = {
    "single_point": "ENERGY",
    "optimization": "GEO_OPT",
    "frequencies": "VIBRATIONAL_ANALYSIS",
    "tddft": "ENERGY",
}


def quickstep(structure, task, method, basis, charge, mult, *, frozen=(), **options):
    from .generator import build

    if task not in _RUNS:
        raise ValueError(f"Unsupported CP2K calculation type: {task}")
    if frozen and task != "optimization":
        raise ValueError("Frozen atoms require an optimization")
    if task == "tddft":
        options["tddft"] = "On"
    options.update(
        run=_RUNS[task], xc=(method or "PBE").upper(), basis=basis or "DZVP-MOLOPT-SR-GTH"
    )
    return build(structure, options, charge=charge, mult=mult, frozen=frozen)


def _write(structure, settings):
    from vibeviewer.input_writers import InputBundle

    text = quickstep(
        structure,
        settings.task,
        settings.method,
        settings.basis,
        settings.charge,
        settings.multiplicity,
        frozen=settings.frozen,
        cutoff=settings.cutoff,
        gth=json.dumps(settings.potentials),
        nstates=settings.states,
        extra=settings.raw_keywords,
    )
    filename = "calculation.inp"
    return InputBundle(settings.program, filename, {filename: text})


def viewer_generator():
    from vibeviewer.input_generators import InputGeneratorSpec

    return InputGeneratorSpec(
        "vibe-cp2k",
        "CP2K Quickstep (GPW)",
        _write,
        tuple(_RUNS),
        default_method="PBE",
        default_basis="DZVP-MOLOPT-SR-GTH",
        description="Export Quickstep input using local CP2K basis and potential data.",
    )


def sketcher_main():
    """For releases that have register() but no entry point discovery."""
    import sys

    from vibesketcher.cli import main
    from vibesketcher.inputs import register, writers

    from .sketch import writer

    existing = next((w for w in writers() if w.name == "cp2k"), None)
    if existing is None:
        register(writer())
    elif type(existing).__module__ != writer.__module__:
        raise SystemExit("Another package has already registered the cp2k writer")
    if sys.argv[1:2] == ["studio"]:
        from .portable import sketch_main

        return sketch_main(sys.argv[2:])
    main(prog_name="vibe-cp2k-sketcher")


class SpinorDetails:
    """Read the two small state arrays. No coefficient or 3D grid allocation."""

    def __init__(self, section, reader):
        self.section = section
        self.reader = reader

    def load(self):
        import numpy as np

        def read(name):
            result = self.reader.read_binary_member(self.section.id, name)
            if (
                result.dtype.kind != "f"
                or result.ndim != 2
                or not result.size
                or not np.isfinite(result).all()
            ):
                raise ValueError(f"Invalid spinor data in {name}")
            return result

        energies = read("x_spinor_energies")
        occupations = read("x_spinor_occupations")
        if energies.shape != occupations.shape or occupations.min() < 0 or occupations.max() > 1:
            raise ValueError("Expected one occupation in [0, 1] per spinor state")
        return energies, occupations

    def render_to_html(self):
        energies, occupations = self.load()
        nk, nb = energies.shape
        rows = []
        for i in range(min(nk * nb, 200)):
            k, b = divmod(i, nb)
            rows.append(
                f"<tr><td>{k + 1}</td><td>{b + 1}</td><td>{energies[k, b]:.9f}</td>"
                f"<td>{occupations[k, b]:.7g}</td></tr>"
            )
        return (
            "<!doctype html><html><head><meta charset='utf-8'><title>Spinors</title>"
            "<style>body{font:14px system-ui;color-scheme:light dark}th,td{padding:4px 10px;"
            "text-align:right;font-variant-numeric:tabular-nums}</style></head><body>"
            f"<h2>Pauli spinors</h2><p>{nk} k points, {nb} bands. Showing {len(rows)} of {nk * nb} states.</p>"
            "<table><thead><tr><th>k</th><th>Band</th><th>Energy (Ha)</th>"
            "<th>Occupation</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></body></html>"
        )


def spinor_renderer():
    return _spinor_renderer(SPINOR_KIND)


def legacy_spinor_renderer():
    return _spinor_renderer(LEGACY_SPINOR_KIND)


def _spinor_renderer(kind):
    from vibeviewer.renderer_plugins import RendererSpec

    return RendererSpec(
        kind,
        "Pauli spinors",
        SpinorDetails,
        description="Energies and occupations resolved by k point and band.",
    )


def _pair(path):
    if path.suffix.lower() != ".out" or not path.is_file():
        return False
    partner = path.with_suffix(".molden")
    if partner.is_symlink() or not partner.is_file():
        return False
    with path.open("rb") as stream:
        return b"CP2K| version string:" in stream.read(65536)


def _convert(path):
    from .wavefunction import convert

    if not _pair(path):
        raise ValueError(
            "Select a CP2K .out file with its matching .molden file in the same folder"
        )
    return convert(path, path.with_suffix(".molden"))


def cp2k_importer():
    from vibeviewer.importers import ImporterSpec

    return ImporterSpec(
        "cp2k-molden",
        "Single converged CP2K Quickstep .out with a matching .molden file",
        (),
        _convert,
        probe=_pair,
        data_kinds=("structure", "wavefunction.gto"),
    )
