# 这是公开仓库专用版本，与开发仓库 5e9359d6 的 driver.py 相比，只放宽了对作者开发分支名与父提交的核对。
# 开发版 SHA-256 a83c85faac10e4c09f62a53bd7bc7e35fda766bc90be6ae1d3f545ba15d343c4。
# 论文中的结果由开发仓库的原版驱动得到。
"""Run the CPU-only R26 allocation analysis."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tarfile
import threading
from collections import deque

CODE = Path(__file__).resolve().parents[3]
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE))

from tools.p4.r19 import driver as r19
from tools.p4.r22.driver import exclusive
from tools.p4.r23 import stage_process
from tools.p4.r25 import common
from tools.p4.r25.driver import git, locate, put, require, resources, source_hashes, status_file, verify_unit

STAGES = ("P0", "E", "S", "PACK", "STATUS")
THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
FROZEN = "tools/p4/transfer/r19_variants.py"
R25 = "tools/p4/transfer/r25_strata.py"
R25_SHA256 = "9a251d31b0e1449fdc4948148e4a6088ec833b6b48838dabd874d34b43fc02f2"
EVALUATOR = "tools/p4/transfer/r26_alloc.py"
LAUNCHER = Path(__file__).with_name("p4_r26.sh")
METHODS = ("QE-DBA", "QE+CtxOnly", "QE+M")


def code_state():
    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain=v1"):
        raise ValueError("R26 requires a clean checkout")
    frozen = {**r19.FROZEN, FROZEN: common.SOURCE_SHA256, R25: R25_SHA256}
    hashes = source_hashes()
    for relative, expected in frozen.items():
        actual = hashes[str(CODE / relative)]
        if actual != expected:
            raise ValueError(f"Frozen SHA-256 differs for {relative}: {actual} (expected {expected})")
    paths = [CODE / EVALUATOR, LAUNCHER, *LAUNCHER.parent.glob("*.py")]
    hashes.update({str(path): r19.sha256(path) for path in sorted(paths)})
    return dict(commit=commit, frozen=frozen, code=hashes)


def output(root, create=True):
    out = root / "p4_r26_out"
    if out.resolve() != out:
        raise ValueError(f"Redirected output: {out}")
    if create and not out.exists():
        out.mkdir()
        (out / ".r26_output").write_text("R26\n", encoding="ascii")
    if out.exists() and not (out / ".r26_output").is_file():
        raise ValueError(f"Existing output lacks R26 marker: {out}")
    for path in out.rglob("*"):
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(f"Redirected output: {path}")
    return out


def evaluation_command(cfg, seed, fit, directory, label, digest):
    command, inputs = r19.evaluation_commands(
        argparse.Namespace(code=CODE), cfg, seed, fit, directory, METHODS, common.MIXES,
        common.ASSIGN, fixed=True, lam_curve=True,
    )
    command[command.index(str(CODE / FROZEN))] = str(CODE / EVALUATOR)
    if cfg["guarded"]:
        command[command.index("--expect_sha") + 1] = digest
    command += ["--r25_out", str(directory / "records"), "--r25_methods", *METHODS, "--r25_fix",
                "--r26_alloc", "gmean", "perm", "--r26_permutations", "5", "--r26_seed_tag", label]
    return command, inputs


def plan(root, out, verbose=True):
    hashes = code_state()
    digest = hashes["code"][str(CODE / EVALUATOR)]
    spec = r19.default_specs(root)
    units, issues = [], []
    for scope in common.SCOPES:
        for seed in common.SEEDS:
            cfg = spec["datasets"][scope][str(seed)]
            for fit in common.FITS:
                name = f"s{seed}_f{fit}"
                directory = out / "e" / scope / name
                archive = root / "p4_r25_out" / "e" / scope / name / "records"
                archived = [archive / common.cell_name(fit, mix, assignment)
                            for mix in common.MIXES for assignment in common.ASSIGN]
                selection = locate(Path(cfg["selection_root"]) / name, "*_selection.json", False, issues)
                inputs = {key: cfg[key] for key in ("dev", "test", "train_ir")}
                inputs["selection"] = selection
                states = {key: dict(path=path, exists=bool(path and Path(path).is_file()))
                          for key, path in inputs.items()}
                missing = [str(path) for path in archived if not path.is_file()]
                for key, facts in states.items():
                    if key != "selection" and not facts["exists"]:
                        issues.append(f"{scope}/{name} {key}: {facts['path']}")
                issues.extend(f"{scope}/{name} R25 record: {path}" for path in missing)
                if verbose:
                    locations = " ".join(
                        f"{key}={facts['path'] or '(未找到)'} [{'OK' if facts['exists'] else '缺'}]"
                        for key, facts in states.items()
                    )
                    print(f"{scope}/{name} {locations} R25={archive} "
                          f"[{len(archived) - len(missing)}/{len(archived)}]", flush=True)
                label = f"r26-{scope}-s{seed}"
                commands = []
                if all(facts["exists"] for facts in states.values()) and not missing:
                    command, _ = evaluation_command(dict(cfg, selection=selection), seed, fit, directory,
                                                    label, digest)
                    commands.append(command)
                units.append(dict(scope=scope, seed=seed, fit=fit, directory=str(directory),
                                  archive=str(archive), paths=states, archive_missing=missing,
                                  inputs=[*(path for path in inputs.values() if path), *map(str, archived)],
                                  label=label, commands=commands))
    return dict(**hashes, units=units, issues=issues)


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


def load_plan(root, out):
    require(out, "P0")
    state = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    current = plan(root, out, verbose=False)
    if any(state.get(key) != value for key, value in current.items()):
        raise ValueError("P0 code or input plan changed; rerun P0")
    if state["issues"] or state["inputs"] != r19.files_of(state["inputs"]):
        raise ValueError("P0 input hashes differ; review and rerun P0")
    return state


class Runner(r19.Runner):
    def __init__(self, root, out, stage, state):
        self.root, self.out, self.code, self.stage = root, out, CODE, stage
        self.par = r19.positive_integer(os.environ.get("R26_PAR", "1"))
        self.min_free_gb = 0
        self.guard_lock, self.dispatch_lock, self.event_lock = (threading.RLock() for _ in range(3))
        self.stop_event = threading.Event()
        self.first_error, self.events, self.records = None, [], {}
        self.commit, self.code_hashes = state["commit"], state["code"]
        self.env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", CUDA_VISIBLE_DEVICES="-1",
                        PYTHONDONTWRITEBYTECODE="1", **{key: "1" for key in THREADS})

    def inside(self, path):
        original = Path(path)
        absolute = original.resolve()
        if absolute != original or not absolute.is_relative_to(self.out) or absolute == self.out:
            raise ValueError(f"Redirected or out-of-tree R26 output: {path}")
        return absolute

    def guard(self):
        with self.guard_lock:
            if self.out.resolve() != self.out:
                raise ValueError("R26 output root redirected")


def verify_evaluation(runner, state):
    directories = []
    for unit in state["units"]:
        directory = runner.inside(unit["directory"])
        inputs = {str(r19.resolved_path(path)): state["inputs"][str(r19.resolved_path(path))]
                  for path in unit["inputs"]}
        verify_unit(runner, directory, inputs, unit["commands"])
        directories.append(directory)
    return directories


def evaluate(runner, state):
    units = [r19.Unit(f"{u['scope']}/s{u['seed']}_f{u['fit']}", Path(u["directory"]), u["inputs"], u["commands"])
             for u in state["units"]]
    r19.run_units(runner, units)
    verify_evaluation(runner, state)
    counts = {item: sum(entry["status"] == item for entry in runner.events) for item in ("complete", "reused")}
    put(runner.out, runner.out / "E_units.json", r19.canonical(counts))
    print(f"COMPLETE E {counts}", flush=True)


def summarize(runner, state):
    out = runner.out
    require(out, "E")
    directories = verify_evaluation(runner, state)
    report = out / "reports"
    runner.unit("S", report, [out / "plan.json", *directories], summary_commands(out))
    print((report / "r26_verdict.md").read_text(encoding="utf-8"), end="", flush=True)


def summary_commands(out):
    return [[sys.executable, "-B", str(CODE / "tools/p4/r26/alloc_agg.py"), "--plan",
             str(out / "plan.json"), "--out", str(out / "reports"), "--quiet"]]


def pack(runner, state):
    from tools.p4.r26.alloc_agg import REPORT_FILES

    out = runner.out
    require(out, "S")
    require(out, "E")
    directories = verify_evaluation(runner, state)
    report = out / "reports"
    verify_unit(runner, report, r19.files_of([out / "plan.json", *directories]), summary_commands(out))
    digest = r19.sha256(report / "DIGEST26.txt")
    package = out / f"r26_small_{digest[:16]}.tar.gz"
    if package.exists():
        with tarfile.open(package, "r:gz") as stream:
            if stream.getnames() != list(REPORT_FILES) or any(
                    not member.isfile() or stream.extractfile(member).read() != (report / member.name).read_bytes()
                    for member in stream.getmembers()):
                raise ValueError(f"Existing archive differs: {package}")
    else:
        with tarfile.open(package, "x:gz") as stream:
            for name in REPORT_FILES:
                stream.add(report / name, arcname=name, recursive=False)
    print(f"PACK {package} files={len(REPORT_FILES)} bytes={package.stat().st_size} "
          f"sha256={r19.sha256(package)}", flush=True)


def run_stage(root, out, stage):
    with exclusive(out / ".driver.lock"):
        try:
            if stage == "P0":
                p0(root, out)
            else:
                state = load_plan(root, out)
                runner = Runner(root, out, stage, state)
                {"E": evaluate, "S": summarize, "PACK": pack}[stage](runner, state)
        except Exception as error:
            put(out, status_file(out, stage), f"STOPPED\n{error}\n".encode())
            print(f"STOPPED {stage}: {error}", file=sys.stderr, flush=True)
            return 1
        put(out, status_file(out, stage), b"COMPLETE\n")
    return 0


def status(root):
    out = output(root, create=False)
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


def dispatch(out, stage, task, lock, launcher):
    detached = os.environ.pop("R26_DETACH", None)
    inherited = os.environ.pop("R23_DETACH", None)
    if detached == "1":
        os.environ["R23_DETACH"] = "1"
    try:
        return stage_process.dispatch(out, stage, task, lock, launcher)
    finally:
        for key, value in (("R26_DETACH", detached), ("R23_DETACH", inherited)):
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp"))
    args = parser.parse_args(argv)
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
