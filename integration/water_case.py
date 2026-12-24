"""Small input fixture independent of the desktop apps and local calculation archives."""

from pathlib import Path

from vibe_cp2k.core import Structure

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def water():
    return Structure.from_xyz(EXAMPLES / "water.xyz")
