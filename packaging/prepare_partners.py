"""Apply compatibility edits in disposable source copies of two specific revisions."""

import argparse
import hashlib
from pathlib import Path


def checked(root, name, sha):
    path = root / name
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Unexpected source location for {name}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"Use the unmodified revision in PARTNERS.md for {name}")
    return path, data.decode()


def guard(text, call):
    line = "    call " + call
    if text.count("\n" + line + "\n") != 1:
        raise ValueError(call)
    return text.replace(
        "\n" + line + "\n", "\n#if defined(MIMIC_OFFLOAD_GPU)\n" + line + "\n#endif\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mimic", type=Path)
    parser.add_argument("gromacs", type=Path)
    args = parser.parse_args()
    timers, t = checked(
        args.mimic,
        "src/utils/timers.F90",
        "eac9d5c1c37fce6e7ef549401821c38ac8db3773aead53f1f4d4459b207edf2c",
    )
    qmmm, q = checked(
        args.mimic,
        "src/interactions/comp_routines/qmmm_electrostatic_emb.F90",
        "3eea739517d71bc09eb6769acd01db6eb3815594ccd0ad188fb9ca100b6aa0ef",
    )
    client, c = checked(
        args.gromacs,
        "src/gromacs/mdrun/mimic.cpp",
        "fb127e87024b2880748f23aa1a685f69990ebda000d2b80fd7915540e97a1998",
    )
    t = guard(guard(t, "gpu_profiler_start_tag(routine_name)"), "gpu_profiler_stop_tag()")
    q = guard(q, "gpu_barrier()")
    marker = "        else if (request == MCL_SEND_CLIENT_NAME)"
    if c.count(marker) != 1:
        raise ValueError("Unexpected client layout")
    c = c.replace(
        marker,
        """        else if (request == MCL_SEND_CLIENT_APIVER)
        {
            if (isMainRank)
            {
                int version[3];
                MCL_GetAPIVersion(version);
                MCL_Send(version, 3, MCL_DATA, 0);
            }
        }
"""
        + marker,
    )
    for path, body in ((timers, t), (qmmm, q), (client, c)):
        path.write_text(body)
        print(path)


if __name__ == "__main__":
    main()
