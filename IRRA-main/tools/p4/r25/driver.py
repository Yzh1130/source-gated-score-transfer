# 这是公开仓库专用版本，与开发仓库 0819ccf2 的 driver.py 相比，只放宽了对作者开发分支名与父提交的核对。
# 开发版 SHA-256 f104aa04f136d1e81426e64acacdbe266f5fd7dc2f494b7f5c3dd8e837de8e1e。
# 论文中的结果由开发仓库的原版驱动得到。
"""CPU stages for the R25 post hoc analysis."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import uuid
from collections import deque

CODE = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE))

from tools.p4.r19 import driver as r19
from tools.p4.r22.driver import exclusive
from tools.p4.r23.r10_exchange import SCOPES as HISTORICAL
from tools.p4.r23 import stage_process
from tools.p4.r25.common import METHODS, MIXES, SCOPES, SOURCE_SHA256
from tools.p4.r25.launch import dispatch

STAGES = ("P0", "E", "S", "PACK", "STATUS")
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
FROZEN = "tools/p4/transfer/r19_variants.py"
EVALUATOR = "tools/p4/transfer/r25_strata.py"
LAUNCHER = Path(__file__).with_name("p4_r25.sh")


def git(*args):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    return subprocess.check_output(["git", "-c", "core.quotepath=false", *args], cwd=CODE, env=env,
                                   encoding="utf-8").strip()


def source_hashes():
    paths = set(r19.source_signature(CODE)) | {str(CODE / EVALUATOR), str(LAUNCHER)}
    paths.update(str(path) for path in LAUNCHER.parent.glob("*.py"))
    paths.update(str(CODE / name) for name in (
        "tools/p4/r22/driver.py", "tools/p4/r22/core.py", "tools/p4/r23/r10_exchange.py", "tools/p4/r23/stage_process.py"))
    return {str(path): r19.sha256(path) for path in sorted(paths)}


def code_state():
    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain=v1"):
        raise ValueError("R25 requires a clean checkout")
    digest = r19.sha256(CODE / FROZEN)
    if digest != SOURCE_SHA256:
        raise ValueError(f"Frozen evaluator SHA-256 differs: {digest}")
    return dict(commit=commit, frozen_sha256=digest, code=source_hashes())


def output(root):
    out = root / "p4_r25_out"
    if out.resolve() != out:
        raise ValueError(f"Redirected output: {out}")
    if not out.exists():
        out.mkdir()
        (out / ".r25_output").write_text("R25\n", encoding="ascii")
    elif not (out / ".r25_output").is_file():
        raise ValueError(f"Existing output lacks R25 marker: {out}")
    for path in out.rglob("*"):
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(f"Redirected output: {path}")
    return out


def put(out, path, payload):
    if path.exists():
        if path.read_bytes() == payload:
            return
        stale = out / "_stale" / uuid.uuid4().hex / path.relative_to(out)
        stale.parent.mkdir(parents=True)
        path.rename(stale)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)


def status_file(out, stage):
    return out / f"STATUS_{stage}"


def require(out, stage):
    if not status_file(out, stage).is_file() or status_file(out, stage).read_text(encoding="utf-8").strip() != "COMPLETE":
        raise ValueError(f"{stage} must be COMPLETE")


def locate(directory, pattern, optional, issues):
    matches = sorted(path for path in directory.glob(pattern) if path.is_file())
    if len(matches) == 1:
        return str(matches[0])
    if not matches and optional:
        return None
    issues.append(f"{directory}/{pattern}: expected one, found {len(matches)}")
    return None


def plan(root, out, verbose=True):
    requested = tuple(x.strip() for x in os.environ.get("R25_SCOPES", "rgbt,rgbnt").split(","))
    if requested != SCOPES:
        raise ValueError("This release supports rgbt,rgbnt in that order; enc2 is not implemented")
    spec = r19.default_specs(root)
    hashes = code_state()
    issues, units = [], []
    for scope in SCOPES:
        for seed in r19.SEEDS:
            cfg = spec["datasets"][scope][str(seed)]
            for fit in r19.FITS:
                name = f"s{seed}_f{fit}"
                directory = out / "e" / scope / name
                selection = locate(Path(cfg["selection_root"]) / name, "*_selection.json", False, issues)
                legacy = locate(root / HISTORICAL[scope][1] / name, "r17*perq_ext.pkl", False, issues)
                ctx = locate(root / "p4_r19_out/s1" / scope / name, "r17_*_perq_ext.pkl", True, issues)
                inputs = dict(dev=cfg["dev"], test=cfg["test"], train_ir=cfg["train_ir"],
                              selection=selection, legacy=legacy, ctx=ctx)
                states = {key: {"path": path, "exists": bool(path and Path(path).is_file())}
                          for key, path in inputs.items()}
                for key in ("dev", "test", "train_ir"):
                    if not states[key]["exists"]:
                        issues.append(f"{scope}/{name} {key}: {inputs[key]}")
                short = " ".join(f"{key}={state['path'] or '(未找到)'} [{'OK' if state['exists'] else '缺'}]"
                                 for key, state in states.items())
                if verbose:
                    print(f"{scope}/{name} {short}", flush=True)
                commands = []
                if all(states[key]["exists"] for key in inputs if key != "ctx"):
                    cmd, _ = r19.evaluation_commands(argparse.Namespace(code=CODE), dict(cfg, selection=selection),
                                                     seed, fit, directory, METHODS, MIXES, r19.ASSIGN_SEEDS,
                                                     fixed=True, lam_curve=True)
                    cmd[cmd.index(str(CODE / FROZEN))] = str(CODE / EVALUATOR)
                    if cfg["guarded"]:
                        cmd[cmd.index("--expect_sha") + 1] = hashes["code"][str(CODE / EVALUATOR)]
                    commands = [[*cmd, "--r25_out", directory / "records"]]
                units.append(dict(scope=scope, seed=seed, fit=fit, directory=str(directory), legacy=legacy, ctx=ctx,
                                  inputs=[path for path in inputs.values() if path], paths=states,
                                  commands=[[str(arg) for arg in cmd] for cmd in commands]))
    return dict(**hashes, units=units, issues=issues)


def resources(root):
    avail = None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) * 1024
                break
    groups = Path("/sys/fs/cgroup")
    memory_max, memory_current, cpu_max = (groups / name for name in ("memory.max", "memory.current", "cpu.max"))
    if memory_max.is_file() and memory_current.is_file():
        limit = memory_max.read_text().strip()
        if limit != "max":
            current = int(memory_current.read_text())
            remaining = max(0, int(limit) - current)
            avail = min(avail, remaining) if avail is not None else remaining
    cpu_quota = cpu_max.read_text().strip() if cpu_max.is_file() else None
    return dict(cpu_count=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
                cpu_quota=cpu_quota, memory_available_bytes=avail, disk_free_bytes=shutil.disk_usage(root).free)


def p0(root, out):
    hardware = resources(root)
    print(f"CPU / available memory / disk: {json.dumps(hardware)}", flush=True)
    current = plan(root, out)
    current["resources"] = hardware
    if not current["issues"]:
        current["inputs"] = r19.files_of(sorted({path for unit in current["units"] for path in unit["inputs"]}))
    put(out, out / "plan.json", r19.canonical(current))
    if current["issues"]:
        raise ValueError("Missing required inputs:\n" + "\n".join(dict.fromkeys(current["issues"])))
    print(f"COMPLETE P0 {len(current['units'])} units", flush=True)


class Runner(r19.Runner):
    def __init__(self, root, out, stage, state):
        self.root, self.out, self.code, self.stage = root, out, CODE, stage
        self.par = r19.positive_integer(os.environ.get("R25_PAR", "1"))
        self.min_free_gb = 0
        self.guard_lock, self.dispatch_lock, self.event_lock = (threading.RLock() for _ in range(3))
        self.stop_event = threading.Event()
        self.first_error, self.events, self.records = None, [], {}
        self.commit, self.code_hashes = state["commit"], state["code"]
        self.env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES="-1",
                        PYTHONDONTWRITEBYTECODE="1", **{key: "1" for key in THREADS})

    def inside(self, path):
        absolute = Path(path).resolve()
        if absolute == self.out or not absolute.is_relative_to(self.out):
            raise ValueError(f"R25 output goes outside its root: {path}")
        return absolute

    def guard(self):
        with self.guard_lock:
            if self.out.resolve() != self.out:
                raise ValueError("R25 output root redirected")


def load_plan(root, out):
    require(out, "P0")
    state = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    current = plan(root, out, verbose=False)
    if any(state[key] != current[key] for key in current):
        raise ValueError("P0 code or input plan changed; rerun P0")
    if state["issues"] or state["inputs"] != r19.files_of(state["inputs"]):
        raise ValueError("P0 input hashes differ; review and rerun P0")
    return state


def evaluate(runner, state):
    units = [r19.Unit(f"{u['scope']}/s{u['seed']}_f{u['fit']}", Path(u["directory"]), u["inputs"], u["commands"])
             for u in state["units"]]
    r19.run_units(runner, units)
    counts = {item: sum(entry["status"] == item for entry in runner.events) for item in ("complete", "reused")}
    put(runner.out, runner.out / "E_units.json", r19.canonical(counts))
    print(f"COMPLETE E {counts}", flush=True)


def verify_unit(runner, directory, inputs, commands=None):
    manifest = directory / "manifest.json"
    payload = manifest.read_bytes()
    signature = json.loads(payload)
    run = json.loads((directory / "driver_run_record.json").read_text(encoding="utf-8"))
    current = hashlib.sha256(payload).hexdigest()
    if ((directory / ".done").read_text().strip() != current or run["manifest_sha256"] != current
            or run["status"] != "complete" or run["git_commit"] != runner.commit
            or signature["git_commit"] != runner.commit or signature["code"] != runner.code_hashes
            or signature["inputs"] != inputs or (commands is not None and signature["commands"] != commands)
            or run["outputs"] != runner.output_hashes(directory)):
        raise ValueError(f"Unverified unit: {directory}")


def summarize(runner, state):
    require(runner.out, "E")
    directories = [runner.inside(u["directory"]) for u in state["units"]]
    for directory, unit in zip(directories, state["units"]):
        facts = {str(r19.resolved_path(path)): state["inputs"][str(r19.resolved_path(path))] for path in unit["inputs"]}
        verify_unit(runner, directory, facts, unit["commands"])
    report = runner.out / "reports"
    runner.unit("S", report, [runner.out / "plan.json", *directories],
                [[sys.executable, "-B", CODE / "tools/p4/r25/strata_agg.py", "--plan", runner.out / "plan.json",
                  "--out", report]])
    print((report / "r25_verdict.md").read_text(encoding="utf-8"), end="", flush=True)


def pack(runner, state):
    out = runner.out
    require(out, "S")
    require(out, "E")
    report = out / "reports"
    inputs = r19.files_of([out / "plan.json", *(u["directory"] for u in state["units"])])
    verify_unit(runner, report, inputs)
    safe_names = ("counts.csv", "pooled_counts.csv", "strata.csv", "pairs.csv", "fixed.csv",
                  "fixed_pairs.csv", "retention.csv", "r25_verdict.json", "r25_verdict.md", "DIGEST25.txt")
    digest = r19.sha256(report / "DIGEST25.txt")
    package = out / f"r25_small_{digest[:16]}.tar.gz"
    if package.exists():
        with tarfile.open(package, "r:gz") as stream:
            if stream.getnames() != list(safe_names) or any(
                    stream.extractfile(name).read() != (report / name).read_bytes() for name in safe_names):
                raise ValueError(f"Existing archive differs: {package}")
    else:
        with tarfile.open(package, "x:gz") as stream:
            for name in safe_names:
                stream.add(report / name, arcname=name, recursive=False)
    print(f"PACK {package} files={len(safe_names)} bytes={package.stat().st_size} sha256={r19.sha256(package)}", flush=True)


def run_stage(root, out, stage):
    with exclusive(out / ".driver.lock"):
        try:
            if stage == "P0":
                p0(root, out)
            else:
                state = load_plan(root, out)
                runner = Runner(root, out, stage, state)
                if stage == "E":
                    evaluate(runner, state)
                elif stage == "S":
                    summarize(runner, state)
                else:
                    pack(runner, state)
        except Exception as error:
            put(out, status_file(out, stage), f"STOPPED\n{error}\n".encode())
            print(f"STOPPED {stage}: {error}", file=sys.stderr, flush=True)
            return 1
        put(out, status_file(out, stage), b"COMPLETE\n")
    return 0


def status(root):
    out = root / "p4_r25_out"
    if out.resolve() != out:
        raise ValueError("Redirected output root")
    print(f"Disk free: {resources(root)['disk_free_bytes']} bytes")
    for stage in STAGES[:-1]:
        pid = stage_process.read_pid(out / "logs" / f"{stage}.pid")
        label = "running" if stage_process.is_live(pid) else "stale" if pid else "idle"
        path = status_file(out, stage)
        value = path.read_text(encoding="utf-8").strip() if path.is_file() else "(no stage status)"
        print(f"{stage} {label} {pid or ''} {value}")
        path = out / "logs" / f"{stage}.log"
        if path.is_file():
            with path.open(encoding="utf-8", errors="replace") as stream:
                print("".join(deque(stream, maxlen=20)), end="")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=STAGES, required=True)
    ap.add_argument("--root", type=Path, default=Path("/root/autodl-tmp"))
    args = ap.parse_args(argv)
    try:
        root = args.root.resolve(strict=True)
        if args.stage == "STATUS":
            return status(root)
        out = output(root)
        return dispatch(out, args.stage, lambda: run_stage(root, out, args.stage), exclusive, LAUNCHER)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"STOPPED {args.stage}: {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
