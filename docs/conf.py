"""Sphinx configuration for the vibe-cp2k manual.

Build with ``scripts/build_site.sh``. docs/_ext holds the shared Vibyverse
theme and menu. They come from the website repository; do not edit them here.
"""

from __future__ import annotations

import datetime
import sys
import tomllib
from pathlib import Path

DOCS = Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS / "_ext"))

project = "vibe-cp2k"
author = "Thomas D. Kühne"
copyright = f"{datetime.date.today().year}, {author}"
release = tomllib.loads((DOCS.parent / "pyproject.toml").read_text())["project"]["version"]
version = ".".join(release.split(".")[:2])

extensions = [
    "vibyverse_navigation",
    "vibyverse_sphinx_theme",
    "myst_parser",
    "sphinx_copybutton",
    "sphinx_design",
]
source_suffix = {".md": "markdown"}
exclude_patterns = ["_build"]
myst_enable_extensions = ["colon_fence", "deflist", "substitution"]
myst_heading_anchors = 3
myst_substitutions = {"release": release}

html_theme = "vibyverse"
vibyverse_product = "vibe-cp2k"
html_title = f"vibe-cp2k {release}"
html_baseurl = "https://vibyverse.com/vibe-cp2k/docs/"
