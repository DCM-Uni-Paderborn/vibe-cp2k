"""Exercise the local viewer and its vq review without submitting jobs."""

import os
from pathlib import Path

from vibeviewer.app import create_app
from vibeviewer.qvf import QVFReader

readers = [
    QVFReader(
        Path(os.environ.get("VIBE_CP2K_PROJECT", Path(__file__).resolve().parents[2]))
        / "examples/vibyverse"
        / (x + ".qvf")
    )
    for x in ["water-fields", "water-rhf", "water-orbitals", "argon-npt", "water-pbe", "oh-gto"]
]
server = create_app(readers)
state = server.state
c = server.controller
state.ready()
state.flush()
print(
    "start",
    state.scalar_source,
    state.scalar_sources,
    state.field_engines,
    state.calc_engine,
    state.scalar_orca_available,
)


def fields():
    return [(s["id"], s.get("field_title")) for s in state.section_list if s.get("field_group")]


assert len(fields()) == 3, fields()
c.activate_section(fields()[0][0])
state.flush()
print("density", state.active_volume_id, state.selected_section, state.status_message)
assert state.active_volume_id == fields()[0][0]
state.scalar_source = "Cube file"
state.scalar_cube_path = "a.cube"
state.flush()
c.switch_file(1)
state.flush()
print("waves", len(fields()), state.scalar_source, state.scalar_cube_path)
assert state.scalar_source == "Current calculation" and not state.scalar_cube_path
assert len(fields()) == 4
c.activate_section(fields()[1][0])
state.flush()
assert state.wf_section_id == fields()[1][0], (state.wf_section_id, state.status_message)
state.scalar_source = "ORCA GBW / CIS"
state.flush()
print("orca_plot", state.scalar_orca_available)
state.scalar_source = "New calculation"
state.calc_engine = "vibe-qc"
state.flush()
print("queue", state.vq_local_engines)
assert "CP2K" in state.vq_local_engines and "vibe-qc" in state.vq_local_engines
c.prepare_fields()
state.flush()
assert state.vq_submit_dialog and state.calc_template == "single_point"
state.vq_submit_dialog = False
state.calc_engine = "CP2K"
state.density_orbitals = "HOMO + LUMO"
state.density_outputs = "Density + ELF + Hartree"
state.flush()
c.prepare_fields()
state.flush()
print("review", state.cpgen_properties, state.cpgen_orbital_cubes, state.vq_submit_dialog)
assert state.cpgen_orbital_cubes == "HOMO + LUMO"
c.preview_native_input()
state.flush()
print("preview", len(state.calc_writer_preview), state.status_message)
assert "&MO_CUBES" in state.calc_writer_preview
assert "&MO_MOLDEN ON" in state.calc_writer_preview and "NLUMO 3" in state.calc_writer_preview
state.vq_submit_dialog = False
state.flush()
c.switch_file(2)
state.flush()
assert len(fields()) == 2
for sid, title in fields():
    c.activate_section(sid)
    state.flush()
    assert state.active_volume_id == sid
c.switch_file(3)
state.flush()
print("periodic", state.is_periodic, state.calc_template)
assert state.calc_template == "periodic"
c.switch_file(4)
state.flush()
assert state.calc_template == "single_point" and not fields()
c.switch_file(5)
state.flush()
assert "CP2K orbitals" in state.scalar_sources
assert len(fields()) == 1 and fields()[0][0] == "wf"
c.activate_section("wf")
state.flush()
assert state.wf_spin_unrestricted and state.wf_mo_rows
state.wf_elf_spin = "Beta"
state.wf_elf_convention = "CP2K ELF_CUBE"
state.wf_n_per_dim = 25
state.flush()
c.compute_wf_elf()
state.flush()
assert "CP2K ELF_CUBE · beta" in state.status_message, state.status_message
assert "QVF file" in state.scalar_sources
state.scalar_source = "QVF file"
state.scalar_qvf_path = str(
    Path(os.environ.get("VIBE_CP2K_PROJECT", Path(__file__).resolve().parents[2]))
    / "examples/vibyverse/water-orbitals.qvf"
)
state.flush()
c.open_qvf_fields()
state.flush()
assert len(fields()) == 2 and state.active_volume_id in dict(fields()), state.status_message
print("passed")
for r in readers:
    r.close()
