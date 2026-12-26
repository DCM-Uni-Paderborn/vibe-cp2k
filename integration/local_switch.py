"""Open results from the paired jobs, an ORCA calculation and an electronic MD archive."""

import argparse
from pathlib import Path

from local_jobs import verify_jobs
from vibesketcher.document import load
from vibeviewer import engine_plugins as api
from vibeviewer.app import create_app
from vibeviewer.converters import convert_to_qvf
from vibeviewer.qvf import QVFReader


def check(document, orca, trajectory):
    """The ORCA argument is an output with matching orbital data beside it."""
    doc = load(document)
    assert verify_jobs(doc) == 4
    by_group = {
        r.group: next(Path(r.directory).glob("*.qvf")) for job in doc.jobs for r in job.runs
    }
    readers = [
        QVFReader(by_group["g1"]),
        QVFReader(convert_to_qvf(orca, format_name="orca")),
        QVFReader(by_group["g2"]),
        QVFReader(by_group["g4"]),
        QVFReader(trajectory),
        QVFReader(by_group["g3"]),
    ]
    app = create_app(readers)
    state = app.state
    ctrl = app.controller
    state.ready()
    state.flush()
    try:
        for k, r in enumerate(readers):
            if k:
                state.scalar_source = "Cube file"
                state.scalar_cube_path = "temporary.cube"
                state.orca_plot_gbw = "previous.gbw"
                state.flush()
                ctrl.switch_file(k)
                state.flush()
            print(
                "open",
                k,
                state.scalar_source,
                "volume",
                state.active_volume_id,
                "wf",
                state.wf_section_id,
                "series",
                state.series_enabled,
            )
            assert (
                state.scalar_source == "Current calculation"
                and not state.scalar_cube_path
                and not state.orca_plot_gbw
            )
            assert (
                not state.active_volume_id and not state.wf_section_id and not state.series_enabled
            )
            rows = [row for row in state.section_list if row.get("field_group") == "waves"]
            print("choices", [(row["id"], row.get("field_title")) for row in rows][:6])
            assert rows
            row = next((it for it in rows if it.get("electronic_trajectory")), rows[0])
            ctrl.activate_section(row["id"])
            state.flush()
            if k == 4:
                assert state.series_enabled and state.series_md
                for num in (0, 1, 0):
                    state.trajectory_frame = num
                    state.flush()
                    assert state.series_soc
                    choices = api.frame_fields("CP2K", r, r.get_section(row["id"]), num)
                    assert "spinor" in choices
                    field = api.sample(
                        "CP2K",
                        r,
                        r.get_section(row["id"]),
                        api.FieldRequest("density", frame=num, grid=11),
                    )
                    assert field.source == f"wf_{num}"
                    print("frame", num, field.source)
            else:
                assert state.wf_section_id == row["id"] and state.wf_mo_rows
                state.wf_n_per_dim = 17
                state.wf_elf_spin = "Total"
                state.flush()
                ctrl.compute_wf_elf()
                state.flush()
                print("render", state.status_message[:140])
                assert "ELF" in state.status_message
        print("OK")
    finally:
        for r in readers:
            r.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", type=Path)
    parser.add_argument("orca", type=Path)
    parser.add_argument("trajectory", type=Path)
    args = parser.parse_args()
    check(args.document, args.orca, args.trajectory)
