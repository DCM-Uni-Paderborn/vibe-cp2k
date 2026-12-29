"""Opt-in CUDA device binding before CP2K initializes MPI or a model runtime.

This file can also run on a compute node with only Python's standard library.
Expose the full allocation to each rank or use Slurm single:1 task binding.
"""

import argparse
import ctypes
import os
import re
import sys
import uuid

LAYOUTS = {"Share one GPU": "shared", "One GPU per rank": "per-rank"}
DIRECTIVE = "# VIBE_CP2K GPU_LAYOUT"


def layout(text):
    """Read the launch hint without interpreting arbitrary CP2K comments."""
    lines = re.findall(r"(?im)^[ \t]*#[ \t]*VIBE_CP2K[ \t]+GPU_LAYOUT\b([^\n]*)", text)
    if not lines:
        return None
    value = lines[0].strip().lower()
    if len(lines) != 1 or value not in LAYOUTS.values():
        raise ValueError(f"Expected a single {DIRECTIVE} shared or per-rank")
    return value


def device_count(mode, ranks):
    if mode not in LAYOUTS.values() or type(ranks) is not int or ranks < 1:
        raise ValueError("Select shared or per-rank and a positive MPI rank count")
    return ranks if mode == "per-rank" else 1


def local_rank(env, ranks):
    for key in (
        "OMPI_COMM_WORLD_LOCAL_RANK",
        "MPI_LOCALRANKID",
        "MV2_COMM_WORLD_LOCAL_RANK",
        "SLURM_LOCALID",
    ):
        if key in env:
            value = env[key]
            if re.fullmatch(r"[0-9]+", value) and int(value) < ranks:
                return int(value)
            raise ValueError(f"Invalid {key} for {ranks} local ranks")
    if ranks == 1:
        return 0
    raise ValueError("Missing MPI local rank for CUDA device assignment")


def devices():
    """Enumerate only CUDA-visible devices, respecting scheduler masks and cgroups."""
    cuda = ctypes.CDLL("libcuda.so.1")

    def call(function, *args):
        status = getattr(cuda, function)(*args)
        if status:
            raise RuntimeError(f"{function} failed with CUDA driver status {status}")

    call("cuInit", 0)
    count = ctypes.c_int()
    call("cuDeviceGetCount", ctypes.byref(count))
    result = []
    for index in range(count.value):
        device = ctypes.c_int()
        call("cuDeviceGet", ctypes.byref(device), index)
        name = ctypes.create_string_buffer(256)
        raw = ctypes.create_string_buffer(16)
        call("cuDeviceGetName", name, len(name), device)
        call("cuDeviceGetUuid", raw, device)
        result.append(("GPU-" + str(uuid.UUID(bytes=raw.raw)), name.value.decode()))
    return result


def assignment(mode, ranks, env, visible, model=""):
    count = device_count(mode, ranks)
    rank = local_rank(env, ranks)
    # Slurm can isolate each task in a separate device cgroup. Trust only
    # explicit single:1 binding with uniform task placement and a verified local rank.
    bound = mode == "per-rank" and env.get("SLURM_TRES_BIND") == "gres/gpu:single:1"
    if bound:
        ids = env.get("SLURM_JOB_GPUS", "").split(",")
        nodes = int(env.get("SLURM_JOB_NUM_NODES", "0"))
        if (
            env.get("SLURM_LOCALID") != str(rank)
            or nodes < 1
            or env.get("SLURM_NTASKS") != str(ranks * nodes)
            or (nodes > 1 and env.get("SLURM_NTASKS_PER_NODE") != str(ranks))
            or len(ids) != ranks
            or len(set(ids)) != ranks
            or not all(re.fullmatch(r"[0-9]+", i) for i in ids)
        ):
            raise ValueError("Check Slurm task binding and job GPU allocation")
        count = 1
    if len(visible) != count or len({key for key, _ in visible}) != count:
        raise ValueError(
            f"{mode} needs {count} distinct visible GPU(s) per node, found {len(visible)}"
        )
    device, name = visible[rank if count > 1 else 0]
    if model and model not in name:
        raise ValueError(f"Expected {model}, found {name}")
    return rank, device, name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=tuple(LAYOUTS.values()), required=True)
    parser.add_argument("--ranks-per-node", type=int, required=True)
    parser.add_argument("--model", default="")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("Provide the CP2K executable and its arguments")
    try:
        rank, device, name = assignment(
            args.layout, args.ranks_per_node, os.environ, devices(), args.model
        )
        print(
            f"CP2K GPU layout={args.layout} local_rank={rank} device={device} model={name}",
            file=sys.stderr,
            flush=True,
        )
        os.environ["CUDA_VISIBLE_DEVICES"] = device
        os.execvp(command[0], command)
    except (OSError, RuntimeError, ValueError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
