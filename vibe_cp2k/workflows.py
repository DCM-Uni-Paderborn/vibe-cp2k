"""Local desktop workflow forms, using the command parser and isolated worker processes."""

import argparse
import hmac
import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler
from importlib.resources import files
from pathlib import Path
from threading import RLock

from . import runtime

PARALLEL = "mpi omp"
SYSTEM = "charge multiplicity"
SERIES = f"settings {SYSTEM} {PARALLEL}"
CATEGORIES = {
    "Calculations": {
        "experiment": f"{SYSTEM} {PARALLEL} target memory_mb minutes resume o",
        "series": "target mpi omp memory_mb minutes parallel prepare_only o",
        "generate": "settings charge multiplicity mpi target",
        "check": "i",
        "run": f"i o {PARALLEL} no_qvf density_matrix",
        "fit_hubbard": "i",
        "embed_optimize": f"{SERIES} embed_forces displacement o",
        "pw_series": f"{SERIES} frames o",
        "adaptive_series": f"{SERIES} frames o",
        "embed_series": f"{SERIES} frames embed_forces displacement o",
        "parameterize": "ligand o",
        "archive_job": "o",
        "verify_job": "",
    },
    "Sampling & dynamics": {
        "free_energy": "o",
        "report_qvf": "report_xyz o",
        "hills": "",
        "md_audit": "equilibrate_fs minimum_ps",
        "analyze": "settings",
        "stream_md": "settings",
        "elastic_fit": "",
        "ipi": "clients ipi_timeout ipi_extend omp o",
        "ipi_beads": "o",
        "import_pint": "i",
        "mimic_replay": f"i o {PARALLEL}",
        "mimic_server": f"i o {PARALLEL} server_ranks",
    },
    "Models": {
        "list_models": "",
        "register_model": "model_family",
        "stage_model": "",
        "model_info": "",
        "compare_models": "",
        "validate_models": "",
        "compare_backends": "",
    },
    "Spectra & electronic states": {
        "observables": "",
        "results": "quantity",
        "vibrations": "temperature_k exclude_nonpositive o",
        "response": "o",
        "optical": "polarization line_shape fwhm_ev o",
        "delta_scf": "o",
        "compare_correlation": "o",
        "track_states": "o",
        "space_plan": "multiplicity",
        "suggest_active": "window_ev min_overlap o",
        "track_active": "active_indices min_overlap o",
        "solve_active_path": f"{SERIES} active_indices min_overlap o",
        "compare_active": "",
    },
    "Files & fields": {
        "wavefunction": "i o basis_file density_matrix",
        "density_points": "i wf_section o",
        "evaluate_frames": "o field grid_size elf_convention spin orbital root_pair kpoint track_orbitals k_path degeneracy component spin_axis spin_angle moments operation",
        "magnetic_group": "moments kpoint",
        "validate_md": "",
        "index_md": "settings",
        "view_md": "settings viewer_port",
        "join_restarts": "o",
    },
    "Installation & XML": {"doctor": "", "capabilities": "", "find": "", "describe": ""},
}
LABELS = {
    "experiment": "Scientific workflows",
    "report_qvf": "Report to QVF",
    "results": "QVF result quantities",
    "quantity": "Quantity name · leave blank to list",
    "series": "Calculation series",
    "pw_series": "SIRIUS · electronic trajectory",
    "memory_mb": "Memory (MB per job or per allocated node)",
    "run": "Run CP2K",
    "free_energy": "WHAM, MBAR & metadynamics",
    "fit_hubbard": "Fit Hubbard U and J",
    "adaptive_series": "Adaptive QM/MM snapshots",
    "embed_series": "EMBED energies and forces",
    "embed_optimize": "EMBED geometry optimization",
    "i": "Input file",
    "o": "New output file or directory",
    "mpi": "MPI ranks",
    "omp": "OpenMP threads",
    "settings": "Settings file · JSON",
    "wf_section": "Wavefunction section",
    "embed_forces": "Mobile atoms · 1-based",
    "frames": "Frames · 1,3-5",
    "ipi": "Run i-PI",
    "mimic_server": "MiMiC partner · executable and one argument per line",
    "space_plan": "Active-space dimensions",
    "md_audit": "MD restart continuity",
    "register_model": "Register model",
    "list_models": "Model library",
    "stage_model": "Copy verified weights",
    "evaluate_frames": "Trajectory fields",
    "spin_axis": "Rotation axis · x y z",
    "k_path": "k indices · space separated",
}
OUTPUTS = {
    "experiment": "results",
    "free_energy": "free-energy.qvf",
    "report_qvf": "results.qvf",
    "series": "cases",
    "pw_series": "electronic",
    "archive_job": "archive",
    "embed_optimize": "relaxation",
    "embed_series": "embedding",
    "adaptive_series": "partitions",
    "parameterize": "system.prmtop",
    "ipi": "polymer",
    "ipi_beads": "rings.qvf",
    "delta_scf": "difference.qvf",
    "solve_active_path": "states",
    "wavefunction": "orbitals.qvf",
    "join_restarts": "joined.qvf",
    "evaluate_frames": "fields",
    "mimic_replay": "calculation.out",
    "mimic_server": "calculation.out",
    "run": "calculation.out",
}
PLAIN = {
    "register_model": {0},
    "stage_model": {0},
    "find": {0},
    "describe": {0},
    "space_plan": {0, 1},
}
PATHS = {"i", "o", "basis_file", "moments", "settings", "ligand", "report_xyz"}


def cards():
    from .batch import targets
    from .experiments import FORMS

    actions = {a.dest: a for a in runtime.arguments()._actions}

    def descriptor(key):
        a = actions[key]
        return {
            "key": key,
            "flag": a.option_strings[0],
            "label": LABELS.get(key, key.replace("_", " ").capitalize()),
            "help": a.help or "",
            "arity": a.nargs if a.nargs is not None else 1,
            "choices": targets() if key == "target" else a.choices,
            "metavar": a.metavar,
            "number": a.type in (int, float),
            "default": a.default,
        }

    return [
        {
            "group": group,
            "key": k,
            "label": LABELS.get(k, k.replace("_", " ").capitalize()),
            "fields": [descriptor(n) for n in ([] if k == "run" else [k]) + opts.split()],
            "plain": sorted(PLAIN.get(k, ())),
            "forms": FORMS if k == "experiment" else None,
            "output": OUTPUTS.get(k),
        }
        for group, options in CATEGORIES.items()
        for k, opts in options.items()
    ]


def command(card, fields):
    """Build argv without a shell. Only arguments declared for this action may be sent."""
    args = []
    end = []
    if not fields.keys() <= {d["key"] for d in card["fields"]}:
        raise ValueError("Unexpected parameter")
    for d in card["fields"]:
        key, arity = d["key"], d["arity"]
        value = fields.get(key)
        if arity == 0:
            if key == card["key"] or value is True:
                args.append(d["flag"])
            continue
        if value in ("", None, []):
            if key == card["key"]:
                raise ValueError("Missing " + d["label"])
            continue
        parts = [str(x) for x in (value if isinstance(value, list) else [value])]
        if isinstance(arity, int) and len(parts) != arity or not all(p.strip() for p in parts):
            raise ValueError("Check " + d["label"])
        if arity == argparse.REMAINDER:
            if not Path(parts[0]).is_absolute():
                raise ValueError("Choose an absolute path for the trusted partner executable")
            end = [d["flag"], *parts]
            continue
        for i, p in enumerate(parts):
            if p.startswith("-") and (not d["number"] or p.startswith("--")):
                raise ValueError("Use absolute file paths, without option prefixes")
            if key in PATHS or (key == card["key"] and i not in card["plain"]):
                parts[i] = str(Path(p).expanduser().absolute())
        args.extend([d["flag"], *parts])
    args += end
    try:
        runtime.arguments().parse_args(args)
    except SystemExit as exc:
        raise ValueError("Check parameter types and choices") from exc
    return args


def snapshot(structure, values, charge, mult, ranks=1, threads=1, frozen=()):
    from .generator import build

    vals = dict(values)
    lines = [str(len(structure.atoms)), "Current structure · angstrom"]
    for a in structure.atoms:
        lines.append(" ".join([a.symbol, *(str(float(v)) for v in a.position)]))
    if vals.get("boundary", "Structure") == "Structure":
        vals["boundary"] = (
            "".join(a for a, b in zip("XYZ", structure.pbc, strict=True) if b) or "NONE"
        )
    if structure.lattice_vectors is not None and not vals.get("box"):
        vals["box"] = " ".join(str(float(v)) for row in structure.lattice_vectors for v in row)
    ctx = {
        "xyz": "\n".join(lines) + "\n",
        "settings": vals,
        "charge": int(charge),
        "multiplicity": int(mult),
        "mpi": int(ranks),
        "omp": int(threads),
    }
    try:
        ctx["input"] = build(structure, vals, int(charge), int(mult), tuple(frozen), int(ranks))
    except (ValueError, OSError, RuntimeError) as exc:
        ctx["notice"] = str(exc)
    if frozen:
        ctx["notice"] = "The input includes frozen atoms. XYZ alone cannot carry these constraints."
    return ctx


def desktop(context):
    """Only the computer running the application receives the private URL."""
    process = subprocess.Popen(
        [sys.executable, "-P", "-m", "vibe_cp2k.workflows", "--snapshot"],
        stdin=subprocess.PIPE,
        start_new_session=True,
    )
    with process.stdin as pipe:
        pipe.write(json.dumps(context, allow_nan=False).encode())
    return {"message": "Opening CP2K workflows in Chrome on the local computer."}


class Session:
    def __init__(self, root, context):
        self.lock = RLock()
        self.root = Path(root).expanduser().resolve()
        self.context = context
        self.cards = {a["key"]: a for a in cards()}
        self.job = None
        self.folder = None
        self.result = None

    def files(self):
        for p in sorted(self.folder.iterdir()):
            if p.is_symlink():
                continue
            if p.is_file():
                yield p.name
            elif p.is_dir():
                if self.active == "experiment":
                    for step in sorted(p.iterdir()):
                        if (
                            step.is_dir()
                            and not step.is_symlink()
                            and (step / "checkpoint.json").is_file()
                        ):
                            for q in sorted(step.glob("*.qvf")):
                                if q.is_file() and not q.is_symlink():
                                    yield str(q.relative_to(self.folder))
                for q in sorted(p.glob("*.qvf")):
                    if q.is_file() and not q.is_symlink():
                        yield str(q.relative_to(self.folder))

    def status(self):
        if not self.job:
            return {}
        code = self.job.poll()
        out = {
            "running": code is None,
            "code": code,
            "folder": str(self.folder),
            "result": str(self.result),
            "key": self.active,
            "truncated": self.result.stat().st_size > 1024 * 1024,
        }
        for name, path in [("text", self.result), ("errors", self.folder / "messages.log")]:
            with path.open("rb") as f:
                f.seek(max(0, os.fstat(f.fileno()).st_size - 1024 * 1024))
                out[name] = f.read().decode(errors="replace")
        if code is not None:
            out["files"] = list(self.files())
            if not code and self.active == "experiment":
                report = self.folder / "results" / "results.json"
                if (
                    report.is_file()
                    and not report.is_symlink()
                    and not report.parent.is_symlink()
                    and report.stat().st_size <= 1024**2
                ):
                    out["text"] = report.read_text()
                    out["result"] = str(report)
                    out["truncated"] = False
        return out

    def run(self, data):
        if self.job and self.job.poll() is None:
            raise ValueError("A workflow is already running")
        card = self.cards[data["key"]]
        values = dict(data["fields"])
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix=card["key"] + "-", dir=self.root))
        ctx = dict(self.context)
        if "overrides" in data:
            if card["key"] not in ("embed_optimize", "embed_series", "adaptive_series"):
                raise ValueError("Unexpected settings")
            ctx["settings"] = {**ctx.get("settings", {}), **data["overrides"]}
        for field, text in {
            "calculation.inp": ctx.get("input"),
            "structure.xyz": ctx.get("xyz"),
            "settings.json": json.dumps(ctx.get("settings", {})),
        }.items():
            if text is not None:
                (folder / field).write_text(text)
        if card["key"] == "series" and data.get("series") is not None:
            selection = dict(data["series"])
            if selection.get("xyz") == "@job/structure.xyz":
                if "xyz" not in ctx:
                    raise ValueError("Select an XYZ structure")
                selection["xyz"] = "structure.xyz"
                selection.setdefault("settings", ctx["settings"])
            (folder / "series.json").write_text(json.dumps(selection, allow_nan=False))
            values["series"] = str(folder / "series.json")
        if card["key"] == "experiment" and data.get("experiment") is not None:
            cfg = dict(data["experiment"])
            cfg["settings"] = ctx.get("settings", {})
            if cfg["values"].get("xyz") == "@job/structure.xyz":
                if "xyz" not in ctx:
                    raise ValueError("Choose a structure")
                cfg["values"]["xyz"] = "structure.xyz"
            (folder / "experiment.json").write_text(json.dumps(cfg, allow_nan=False))
            values["experiment"] = str(folder / "experiment.json")
        if data.get("config") is not None:
            if card["key"] != "free_energy":
                raise ValueError("Unexpected sampling parameters")
            (folder / "windows.json").write_text(json.dumps(data["config"], allow_nan=False))
            values["free_energy"] = str(folder / "windows.json")
        for key, value in values.items():
            if isinstance(value, str) and value.startswith("@job/"):
                values[key] = str(folder / value[5:])
        args = command(card, values)
        cwd = folder
        if card["key"] in ("run", "mimic_server", "mimic_replay"):
            inp = Path(values.get("i") or folder / "calculation.inp").expanduser().absolute()
            if not inp.is_file():
                raise ValueError("Select an existing CP2K input")
            cwd = inp.parent
            if "-i" in args:
                args[args.index("-i") + 1] = inp.name
            if "-o" in args:
                i = args.index("-o") + 1
                if Path(args[i]) == folder / "calculation.out":
                    args[i] = str(cwd / "calculation.out")
                if Path(args[i]).exists():
                    raise ValueError("Choose a new log file")
                if Path(args[i]).parent != cwd:
                    raise ValueError("Save the CP2K log beside its input")
                args[i] = Path(args[i]).name
            elif (cwd / "calculation.out").exists():
                raise ValueError("Choose a new log file")
        self.folder = folder
        self.active = card["key"]
        self.result = folder / (
            "fitted.inp"
            if card["key"] == "fit_hubbard"
            else "generated.inp"
            if card["key"] == "generate"
            else "results.txt"
        )
        with self.result.open("xb") as out, (folder / "messages.log").open("xb") as err:
            self.job = subprocess.Popen(
                [
                    sys.executable,
                    "-P",
                    "-u",
                    "-c",
                    "from vibe_cp2k.runtime import main; main()",
                    *args,
                ],
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=True,
            )
        return self.status()

    def request(self, data):
        action = data["action"]
        if action == "response":
            from .response_io import labels

            return {"response": labels()}
        if action == "catalog":
            return {
                "cards": list(self.cards.values()),
                "root": str(self.root),
                "context": self.context,
            }
        if action == "open":
            if not self.job or self.job.poll() != 0:
                raise ValueError("Select a finished result")
            path = self.folder / str(data["file"])
            if (
                str(data["file"]) not in self.files()
                or path.is_symlink()
                or path.suffix != ".qvf"
                or not path.is_file()
            ):
                raise ValueError("Select a QVF in the result directory")
            subprocess.Popen(
                [
                    sys.executable,
                    "-P",
                    "-m",
                    "vibe_cp2k.portable",
                    str(path),
                    "--jobs",
                    str(self.root),
                ],
                env={k: v for k, v in os.environ.items() if k != "VIBEVIEWER_ACCESS_TOKEN"},
                start_new_session=True,
            )
            return {"message": "Opening " + path.name}
        if action == "browse":
            p = Path(data.get("path") or self.root).expanduser().absolute()
            while not p.is_dir():
                p = p.parent
            return {
                "path": str(p),
                "parent": str(p.parent),
                "items": [
                    {"name": f.name, "dir": f.is_dir()}
                    for f in sorted(p.iterdir(), key=lambda f: (not f.is_dir(), f.name.casefold()))
                    if not f.name.startswith(".")
                ],
            }
        if action == "start":
            return self.run(data)
        if action == "stop" and self.job and self.job.poll() is None:
            os.killpg(self.job.pid, signal.SIGTERM)
        if action in ("stop", "status"):
            return self.status()
        raise ValueError("Unknown request")


HTML = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>CP2K · Workflows</title><link rel="stylesheet" href="/workflows.css"><body><header><b>CP2K</b><span>Workflows</span><small id="source"></small></header><main><nav><input type="search" aria-label="Filter workflows" placeholder="Find a workflow"><div id="list"></div></nav><section><h1></h1><p id="desc"></p><form id="form"></form></section><aside><h2>Results</h2><p id="status" role="status">Ready</p><div id="files"></div><div id="plots"></div><pre id="result"></pre></aside></main><script src="/workflows.js"></script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, mime, body, code=200):
        raw = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; object-src 'none'",
        )
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.headers.get("Host") != self.server.authority:
            return self.send_error(403)
        if self.path == "/":
            return self.reply("text/html", HTML)
        if self.path not in ("/workflows.js", "/workflows.css"):
            return self.send_error(404)
        return self.reply(
            "text/css" if self.path.endswith(".css") else "text/javascript",
            files("vibe_cp2k").joinpath(self.path[1:]).read_text(),
        )

    def do_POST(self):
        if (
            self.path != "/api"
            or self.headers.get("Host") != self.server.authority
            or self.headers.get("Origin") != "http://" + self.server.authority
            or not hmac.compare_digest(
                self.headers.get("X-Session", "").encode(), self.server.token.encode()
            )
        ):
            return self.send_error(403)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16 * 1024 * 1024:
                raise ValueError("Use a file for large data")
            data = json.loads(self.rfile.read(length))
            self.server.last = time.monotonic()
            with self.server.session.lock:
                result = self.server.session.request(data)
            self.reply("application/json", json.dumps(result, allow_nan=False))
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            RuntimeError,
            IndexError,
        ) as exc:
            self.reply("application/json", json.dumps({"error": str(exc)}), 422)


def serve(session):
    from http.server import ThreadingHTTPServer

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.token = secrets.token_urlsafe(32)
    srv.authority = "127.0.0.1:" + str(srv.server_port)
    srv.session = session
    srv.last = time.monotonic()
    srv.timeout = 5
    return srv


def main():
    from .portable import open_url

    parser = argparse.ArgumentParser(description="CP2K desktop workflows")
    default = (
        runtime.PROJECT / "build/vibyverse/workflows" if runtime.LOCAL else Path.cwd() / "workflows"
    )
    parser.add_argument(
        "--jobs", type=Path, default=Path(os.environ.get("VIBE_CP2K_JOBS", default))
    )
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--snapshot", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    session = Session(args.jobs, json.load(sys.stdin) if args.snapshot else {})
    with serve(session) as srv:
        url = "http://" + srv.authority + "/#" + srv.token
        if args.no_browser:
            print(url, flush=True)
        else:
            open_url(url)
        while time.monotonic() - srv.last < 3600 or (session.job and session.job.poll() is None):
            srv.handle_request()


if __name__ == "__main__":
    main()
