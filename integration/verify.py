"""Run the same installed-package checks locally and in CI."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUBLIC = [
    "test_desktop",
    "test_cell_api",
    "test_plugins.PluginTests",
    "test_portable",
    "test_partial",
    "test_active_path",
    "test_method_results",
    "test_guided_runs",
    "test_model_validation",
    "test_scaling",
    "test_launchers",
    "test_pint_stream",
    "test_regions.Regions.test_atom_selection_and_revision",
    "test_regions.Regions.test_ordered_mapping",
    "test_regions.Regions.test_topology_and_charge",
    "test_regions.Regions.test_three_components",
    "test_regions.Regions.test_embedding_from_selection",
]


def check_corpus(root):
    errors = []
    for row in (HERE / "reference.sha256").read_text().splitlines():
        expected, name = row.split(maxsplit=1)
        path = root / name
        if not path.is_file():
            errors.append(f"missing: {name}")
            continue
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            errors.append(f"different SHA-256: {name}")
    if errors:
        raise SystemExit("Reference corpus check failed\n" + "\n".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["core", "desktop", "calculations", "development"])
    parser.add_argument("--corpus", type=Path, help="Directory containing examples/vibyverse")
    opts = parser.parse_args()

    def run(*args):
        subprocess.run([sys.executable, *args], cwd=HERE, check=True)

    if opts.suite == "core":
        run("-I", "-m", "unittest", "discover", "-v", "-s", str(HERE.parent / "tests"))
    elif opts.suite == "desktop":
        run("-m", "unittest", "-v", *PUBLIC)
    elif opts.suite == "calculations":
        for name in (
            "ci_cp2k",
            "nve_reference",
            "reference_fields",
            "quickstep_series",
            "response",
            "roundtrip",
        ):
            run("-u", name + ".py")
    else:
        if not opts.corpus:
            parser.error("development requires --corpus and the source checkout")
        root = opts.corpus.resolve()
        check_corpus(root)
        if not (HERE / "test_generator.py").is_file():
            parser.error("use the development checkout for the full suite")
        os.environ.update(
            VIBE_CP2K_PROJECT=str(root),
            VIBE_CP2K_REQUIRE_DESKTOP="1",
            VIBE_CP2K_REQUIRE_PUBLIC_HOOKS="1",
        )
        run("-m", "pytest", "-q", "-ra", "-p", "no:cacheprovider", str(HERE))


if __name__ == "__main__":
    main()
