"""Stage 2 and Stage 3. All compute is local to CPU subprocesses."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
from zipfile import BadZipFile

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.p4.r19 import driver as old
from tools.p4.r22.driver import exclusive
from tools.p4.r23 import stage_process as process
from tools.p4.r27 import driver as host
from tools.p4.r30 import driver as prev
from tools.p4.r31 import freeze as f, parity, replay

PROTECTED = (*prev.PROTECTED, "p4_r28_out", "p4_r29_out", "p4_r30_out")
DEPS = dict(PRE=[], FZ=["PRE"], T0=["FZ"], T1=["T0"], T1b=["T1"], T2=["T0"], J=["T1", "T1b", "T2"])
GB = 2**30


def resources():
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    if Path("/proc/meminfo").is_file():
        line, = [x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:")]
        memory = int(line.split()[1])*1024
    else:
        import ctypes
        buf = ctypes.create_string_buffer(64)
        ctypes.c_uint32.from_buffer(buf).value = 64
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(buf):
            raise OSError("Cannot query available memory")
        memory = ctypes.c_uint64.from_buffer(buf, 16).value
    return cpus, memory


def parallel(cpus, available, peak):
    reserve = max(3*GB, peak*1.5)
    return max(1, min(15, cpus-1, int((available-6*GB)//reserve)))


def space(root, minimum, extra=0):
    free = shutil.disk_usage(root).free
    short = minimum*GB + extra - free
    if short > 0:
        raise RuntimeError(f"Additional disk needed: {short/GB:.3f} GiB")
    return free


def guard(root):
    # Per-file digests protect consumed inputs. Do not scan archives for unrelated encoders.
    for name in PROTECTED:
        folder = f.allowed(root / name)
        if not folder.is_dir():
            raise FileNotFoundError(folder)


def estimate(plan, parallelism):
    result = {}
    for stage in ("T0", "T1", "T1b", "T2", "J"):
        rows = ([r for r in plan["main"] if r["stage"] == stage] if stage in ("T1", "T1b")
                else [r for r in plan["history"] if r["stage"] != "R23T2"] + plan["checks"]
                if stage == "T2" else [])
        metrics = []
        for row in rows:
            ref = row.get("reference") or (row["path"] if stage == "T2" else None)
            if not ref or not Path(ref).is_dir():
                continue
            location = f.allowed(ref)
            size = sum(p.stat().st_size for p in location.rglob("*") if p.is_file())
            records = sorted(location.glob("*run_record.json"))
            records.sort(key=lambda p: p.name != "driver_run_record.json")
            for path in records:
                record = f.read(path)
                if record.get("wall_seconds"):
                    metrics.append((float(record["wall_seconds"]), size, record.get("peak_rss_bytes") or 0))
                    break
        if not metrics and stage == "T1b":
            result[stage] = dict(result["T1"], units=len(rows), proxy="T1")
            for k in ("seconds", "bytes"):
                if result[stage][k]:
                    result[stage][k] *= len(rows)/len([r for r in plan["main"] if r["stage"] == "T1"])
            continue
        scale = len(rows)/max(1, len(metrics))
        result[stage] = dict(units=len(rows), samples=len(metrics),
                             seconds=sum(t for t, _, _ in metrics)*scale/parallelism if metrics else None,
                             bytes=int(sum(b for _, b, _ in metrics)*scale) if metrics else None,
                             peak_rss_bytes=max((rss for _, _, rss in metrics), default=0) or None)
    return result


def inside(out, path):
    path = f.allowed(Path(path))
    if path == out or not path.is_relative_to(out) or ".." in path.parts:
        raise ValueError(f"Outside output tree: {path}")
    return path


def retire(out, path):
    if inside(out, path).exists():
        stale = inside(out, out / "_stale")
        stale.mkdir(exist_ok=True)
        path.rename(stale / (path.name + "_" + uuid.uuid4().hex))


def execute(argv, log):
    start = time.monotonic()
    with log.open("wb") as stream:
        child = subprocess.Popen(argv, cwd=replay.CODE, stdout=stream, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1"))
        peak = None
        if hasattr(os, "wait4"):
            _, status, usage = os.wait4(child.pid, 0)
            child.returncode = os.waitstatus_to_exitcode(status)
            peak = usage.ru_maxrss * 1024
        else:
            child.wait()
    elapsed = time.monotonic()-start
    if child.returncode:
        raise RuntimeError(f"Exit {child.returncode}, see {log}")
    return dict(wall_seconds=elapsed, peak_rss_bytes=peak)


def product(path, log=False):
    path = f.allowed(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {'log' if log else 'data product'}: {path}")
    size = path.stat().st_size
    if not size and not log:
        raise ValueError(f"Empty data product: {path}")
    return dict(bytes=size, sha256=f.sha(path))


def hashes(folder):
    log = folder / "driver.log"
    result = {"driver.log": product(log, log=True)}
    for file in sorted(folder.rglob("*")):
        if file.is_file() and file not in (log, folder / "manifest.json"):
            result[str(file.relative_to(folder))] = product(file)
    return result


def declared(row):
    argv = row["argv"]
    folder = Path(row["path"])
    for name in row.get("outputs", ()):
        yield folder / name
    for flag in ("--output", "--log"):
        if flag in argv:
            yield Path(f.option(argv, flag))
    if "--test_npz" not in argv:
        return
    tag = f.option(argv, "--tag")
    for suffix in ("summary.csv", "cells.csv", "diag_cells.csv", "selection.json", "run_record.json",
                   "neardup.csv", "ctxlog.csv", "maplog.csv", "nnlog.csv"):
        yield folder / f"r12_{tag}_{suffix}"
    if row.get("stage") in ("R22S0", "R22S1"):
        yield folder / f"r22_{tag}_donor_mass.csv"
    else:
        yield folder / f"r12_{tag}_perq.pkl"
    if "QE+M-xcam" in argv:
        yield folder / f"r12_{tag}_xcam_cov.csv"
    if "--perq_ext" in argv:
        yield folder / f"r17_{tag}_perq_ext.pkl"
        yield folder / f"r17_{tag}_r17log.json"
    if "--r25_out" in argv:
        from tools.p4.r25.common import cell_name
        for mix in replay.strata.MIXES:
            for seed in old.ASSIGN_SEEDS:
                yield Path(f.option(argv, "--r25_out")) / cell_name(row["fit"], mix, seed)


def outputs(row):
    folder = Path(row["path"])
    result = hashes(folder)
    for file in declared(row):
        if str(inside(folder, file).relative_to(folder)) not in result:
            raise FileNotFoundError(f"Missing data product: {file}")
    if "--test_npz" in row["argv"]:
        parity.cells(folder)
    return result


def unit_spec(out, row, frozen, signature):
    files = f.sources(row["argv"])
    if "--regress_against" in row["argv"]:
        files.append(parity.cells(f.option(row["argv"], "--regress_against")))
    facts = {str(p): f.fact(p) for p in files}
    for name, identity in facts.items():
        if not Path(name).is_relative_to(out) and frozen["inputs"].get(name) != identity:
            raise ValueError(f"Changed or unregistered input {name}")
    return dict(command=row["argv"], inputs=facts, freeze_sha256=signature)


def camera_orphan(row, frozen, files):
    # The old driver reached hashing only after exit 0. Its empty log prevented
    # publication of the manifest. Reconstruct the expected slice in memory.
    import numpy as np
    argv = row["argv"]
    if (row.get("stage") != "R19S2" or "subset-cams" not in argv
            or row not in frozen.get("plan", {}).get("prepare", [])
            or set(files) != {"driver.log", "subset.npz"} or files["driver.log"]["bytes"]):
        return False
    full, subset, cams, dest = (Path(f.option(argv, flag)) for flag in ("--full", "--subset", "--cams", "--output"))
    if dest != Path(row["path"]) / "subset.npz":
        return False
    whole, smaller = old.gallery_keys(full), old.gallery_keys(subset)
    index = {key: i for i, key in enumerate(whole)}
    if len(index) != len(whole) or not smaller or not all(k in index for k in smaller):
        return False
    with np.load(cams, allow_pickle=False) as src, np.load(dest, allow_pickle=False) as saved:
        if len(src["test_cams"]) != len(whole) or sorted(saved.files) != ["dev_cams", "test_cams"]:
            return False
        expected = dict(dev_cams=src["dev_cams"], test_cams=src["test_cams"][[index[k] for k in smaller]])
        return all(saved[k].dtype == v.dtype and np.array_equal(saved[k], v) for k, v in expected.items())


def probe(out, row, frozen, signature):
    path = inside(out, Path(row["path"]))
    manifest = inside(out, path / "manifest.json")
    spec = unit_spec(out, row, frozen, signature)
    try:
        if manifest.exists():
            previous = f.read(manifest)
            if (isinstance(previous, dict) and isinstance(previous.get("usage"), dict)
                    and previous.get("spec") == spec and previous.get("outputs") == outputs(row)):
                return spec, previous["usage"], None
        elif "subset-cams" in row["argv"] and path.exists():
            files = outputs(row)
            if camera_orphan(row, frozen, files):
                usage = dict(wall_seconds=None, peak_rss_bytes=None, recovered=True)
                return spec, usage, files
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        # Incomplete or corrupt output. The input checks above must still pass.
        pass
    return spec, None, None


def unit(out, row, frozen, signature, minimum, run=execute):
    path = inside(out, Path(row["path"]))
    spec, usage, recovered = probe(out, row, frozen, signature)
    manifest = path / "manifest.json"
    if usage is not None:
        if recovered is not None:
            old.save(manifest, dict(spec=spec, outputs=recovered, usage=usage))
        return dict(usage, path=str(path), reused=True)
    space(out, minimum)
    retire(out, path)
    path.mkdir(parents=True)
    usage = run(row["argv"], path / "driver.log")
    old.save(manifest, dict(spec=spec, outputs=outputs(row), usage=usage))
    return dict(usage, path=str(path), reused=False)


def require(out, stage):
    for dep in DEPS[stage]:
        status = f.read(out / ("STATUS_" + dep))
        if status["status"] != "COMPLETE" and not (stage == "J" and dep == "T2" and status["status"] == "PARTIAL"):
            raise ValueError(f"{stage} requires {dep}")
        if status["result_sha256"] != f.sha(out / (dep + ".json")):
            raise ValueError(f"Invalid {dep} record")
        if dep != "PRE" and status["freeze_sha256"] != f.sha(out / "freeze.json"):
            raise ValueError(f"{dep} uses a different freeze")


def failed_parents(stage, states):
    return [p for p in replay.DEPS[stage] if states.get(p, {}).get("status") != "COMPLETE"]


def report_outputs(stage, cmds, target):
    if stage == "X1":
        return [target / "p4_r23_out/r10x"]
    paths = []
    for argv in cmds:
        for flag in ("--out", "--out_dir", "--json", "--core_out"):
            if flag in argv:
                paths.append(Path(f.option(argv, flag)))
    return paths


def readout(out, stage, cmds, rows):
    target = out / "T2"
    outputs = report_outputs(stage, cmds, target)
    for path in outputs:
        retire(out, path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path == target / "p4_r23_out/reports/T2":
            path.mkdir()
    if stage in ("R25", "R26"):
        old.save(target / f"p4_r{stage[1:]}_out/plan.json", replay.analysis_plan(stage, rows, target))
    times = []
    for i, cmd in enumerate(cmds):
        log = out / "logs" / f"{stage}_report_{i}.log"
        times.append(execute(cmd, log))
    return dict(paths=list(map(str, outputs)), usage=times)


def prior(out):
    record = f.read(out / "T2.json")
    states = record["stages"]
    if set(states) != set(replay.DEPS) or states != f.read(out / "T2_progress.json"):
        raise ValueError("Expected matching T2 and progress records for all 14 stages")
    return record


def check_valid(runner, check, entry):
    return (entry.get("rebuild") == check["encoder"] and entry.get("differences") == []
            and probe(runner.out, check, runner.data, runner.signature)[1] is not None)


def report_products(stage, paths):
    directories = {
        "R19S1": ["report.json", "tables.md"],
        "R19S2": ["report.json", "tables.md"],
        "R19S4": ["report.json", "tables.md", *[f"V5_{ds}_posthoc.json" for ds in replay.SCOPES]],
        "R22S1": ["r22_judge.json", "r22_judge.md"],
        "R23T2": ["r23_judge.json", "r23_judge.md"],
        "X1": ["r10_exchange.json", "r10_exchange.csv", "r10_exchange.md"],
        "R25": ["r25_verdict.json", "r25_verdict.md", "DIGEST25.txt",
                *[n+".csv" for n in "counts pooled_counts strata pairs fixed fixed_pairs retention".split()]],
        "R26": ["r26_verdict.json", "r26_verdict.md", "DIGEST26.txt",
                *[n+".csv" for n in "absolute pairs shares strata strata_pairs mixtures coefficients".split()]],
    }
    for path in paths:
        if stage in directories:
            for name in directories[stage]:
                yield path / name
        else:
            yield path


def reports_valid(stage, commands, paths, entry):
    saved = entry.get("reports", {})
    return (entry.get("status") == "COMPLETE" and saved.get("paths") == list(map(str, paths))
            and len(saved.get("usage", [])) == len(commands)
            and all(f.allowed(p).is_file() and p.stat().st_size for p in report_products(stage, paths)))


def plan(root, only="R19S2"):
    """Inspect frozen commands and current files without entering the stage launcher."""
    out = root / "p4_r31_out"
    require(out, "T2")
    require(out, "J")
    if not (out / ".sealed_opened").is_file():
        raise ValueError("Missing T0 opening record")
    data = f.locked(out, verify_inputs=True)
    runner = Runner(root, data, 1, 0, False)
    graph = runner.plan
    states = prior(out)["stages"]
    excluded = f.read(out / "T0.json")["excluded"]
    counts = defaultdict(lambda: dict(reuse=0, run=0, stale=0))
    blocked, pending = [], []

    def add(stage, name, valid, stale, protected=False):
        for key in ([stage] if stage in ("T1", "T1b") else ["T2/"+stage, "T2"]):
            counts[key]["reuse" if valid else "run"] += 1
            counts[key]["stale"] += int(not valid and stale)
        if not valid:
            label = f"{stage} {name}"
            if protected or stage != only or states[stage]["status"] == "COMPLETE":
                blocked.append(label)
            else:
                pending.append(label)

    for group in ("main", "checks", "prepare", "replay"):
        for row in graph[group]:
            stage = row["stage"]
            if group == "main" and row["encoder"] in excluded:
                continue
            if group == "replay" and stage == "R23T2":
                continue  # R19S4/rgbt provides these same nine units.
            folder = inside(out, Path(row["path"]))
            try:
                if group == "checks":
                    valid = check_valid(runner, row, states[stage])
                else:
                    _, usage, recovered = probe(out, row, data, runner.signature)
                    valid = usage is not None
                    if recovered is not None:
                        print("Recoverable camera slice", folder)
            except (ValueError, OSError, KeyError) as error:
                valid = False
                print(folder, error)
            add(stage, f"{group} {folder.relative_to(out)}", valid, folder.exists(),
                group in ("main", "checks"))
    for stage, entry in states.items():
        cmds = graph["reports"][stage]
        paths = report_outputs(stage, cmds, out / "T2")
        if cmds:
            valid = reports_valid(stage, cmds, paths, entry)
            add(stage, "readout", valid, any(p.exists() for p in paths))
        elif entry["status"] != "COMPLETE":
            add(stage, "stage checks", False, False)
    for name, row in counts.items():
        print(name, " ".join(f"{k}={v}" for k, v in row.items()))
    for name in pending:
        print("RUN", name)
    print(f"R31_ONLY={only} total={len(pending)}")
    for name in blocked:
        print("BLOCKED", name)
    if failed_parents(only, states) or only in data["unavailable"]:
        print("BLOCKED", only, "missing dependency or reference")
        return 1
    return int(bool(blocked))


class Runner:
    def __init__(self, root, data, par, minimum, smoke):
        self.root, self.data, self.par, self.minimum, self.smoke = root, data, par, minimum, smoke
        self.out = root / "p4_r31_out"
        self.plan = data["plan"]
        self.signature = f.sha(self.out / "freeze.json")
        self.usage = []

    def batch(self, rows):
        def worker(row):
            if f.methods() != self.data["methods"]:
                raise ValueError("Method changed during stage")
            if row["ds"] in ("rgbnt", "rgbnt_sparse") and "--test_npz" in row["argv"]:
                parity.cameras(self.root, row["seed"], f.option(row["argv"], "--test_npz"))
            record = unit(self.out, row, self.data, self.signature, self.minimum)
            self.usage.append(record)
            print(json.dumps(record), flush=True)
        # Resolve shared ancestors before parallel workers validate their own paths.
        # A concurrent mkdir during realpath can give a transient mismatch on Windows.
        for parent in {inside(self.out, Path(row["path"])).parent for row in rows}:
            parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=self.par) as pool:
            list(pool.map(worker, rows))

    def table(self, stage):
        excluded = f.read(self.out / "T0.json")["excluded"]
        rows = [r for r in self.plan["main"] if r["stage"] == stage and r["encoder"] not in excluded]
        self.batch(rows[:1] if self.smoke else rows)
        failures = defaultdict(list)
        for row in (rows[:1] if self.smoke else rows):
            if row.get("reference"):
                diffs = parity.regression(row["path"], row["reference"])
                if diffs:
                    print("REGRESSION_FAIL", row["path"], diffs, flush=True)
                    failures[row["encoder"]].append(dict(unit=row["path"], differences=diffs))
        return dict(excluded=excluded, REGRESSION_FAIL=dict(failures), units=len(rows))

    def history(self, only=None):
        previous = prior(self.out) if only else {}
        states = previous.get("stages", {})
        if only:
            if only not in replay.DEPS or self.smoke:
                raise ValueError(f"Invalid R31_ONLY={only}")
            if states[only]["status"] == "COMPLETE":
                return previous
            self.usage.extend(previous.get("usage", []))
        for stage in ([only] if only else replay.DEPS):
            saved = states.get(stage, {})
            checks = [r for r in self.plan["checks"] if r["stage"] == stage]
            rows = [r for r in self.plan["replay"] if r["stage"] == stage]
            blocked = failed_parents(stage, states)
            if blocked and not self.smoke:
                states[stage] = dict(status="BLOCKED", dependencies=blocked)
                continue
            entry = states[stage] = dict(status="RUNNING", units=len(rows))
            try:
                if stage in self.data["unavailable"]:
                    raise ValueError(f"Missing reference {self.data['unavailable'][stage]}")
                if checks and only:
                    check, = checks
                    if not check_valid(self, check, saved):
                        raise ValueError(f"Cannot reuse prior reconstruction {check['path']}")
                    entry.update(rebuild=saved["rebuild"], differences=saved["differences"])
                elif checks:
                    check, = checks
                    self.batch(checks)
                    errors = parity.regression(check["path"], check["reference"], strict=True)
                    entry.update(rebuild=check["encoder"], differences=errors)
                    if errors:
                        raise ValueError(errors)
                if not self.smoke:
                    if only == "R19S2":
                        for row in self.plan["prepare"]:
                            if row["stage"] == "R18" and probe(self.out, row, self.data, self.signature)[1] is None:
                                raise ValueError(f"Invalid R18 subset: {row['path']}")
                    self.batch([r for r in self.plan["prepare"] if r["stage"] == stage])
                    if stage == "R23T2":
                        # After substitution the RGB-T commands equal S4 modulo --out.
                        for row in rows:
                            dest = self.out / "T2/p4_r19_out/mlm1/eval/rgbt" / Path(row["path"]).name
                            source, = [r for r in self.plan["replay"] if r["path"] == str(dest)]
                            if replay.redirect(row, dest)["argv"] != source["argv"]:
                                raise ValueError("S4/T2 arguments differ")
                        entry["shared"] = "R19S4/rgbt"
                    else:
                        self.batch(rows)
                    if stage == "R19S0":
                        entry["regression"] = [old.check_m0(Path(row["path"])) for row in rows]
                    if stage == "R22S0":
                        entry["regression"] = [replay.donor.compare_s0(Path(row["path"]),
                                               Path(f.option(row["argv"], "--regress_against"))) for row in rows]
                    entry["reports"] = readout(self.out, stage, self.plan["reports"][stage], rows)
                    if only:
                        for file in report_products(stage, map(Path, entry["reports"]["paths"])):
                            product(inside(self.out, file))
                entry["status"] = "COMPLETE"
            except Exception as error:
                entry.update(status="FAILED", error=str(error))
                print(stage, entry, flush=True)
            if not only:
                old.save(self.out / ("T2_progress_smoke.json" if self.smoke else "T2_progress.json"), states)
        if only:
            old.save(self.out / "T2_progress.json", states)
            return previous
        count = sum(r["stage"] != "R23T2" for r in self.plan["replay"]) + len(self.plan["checks"])
        return dict(stages=states, units=count)


def status(out):
    for stage in (*DEPS, "T1_smoke", "T2_smoke"):
        path = out / ("STATUS_" + stage)
        pid = process.read_pid(out / "logs" / (stage + ".pid"))
        value = f.read(path) if path.is_file() else dict(status="IDLE")
        print(stage, value["status"], "pid", pid if process.is_live(pid) else None)
    for name in ("T2_progress", "T2_progress_smoke"):
        path = out / (name + ".json")
        if path.is_file():
            print(name, {stage: row["status"] for stage, row in f.read(path).items()})


def dispatch(out, label, task):
    if os.name == "nt":
        os.environ["R27_DETACH"] = os.environ.get("R31_DETACH", "0")
        return host.dispatch(out, label, task)
    os.environ["R23_DETACH"] = "0" if process.GATE in os.environ else os.environ.get("R31_DETACH", "0")
    return process.dispatch(out, label, task, exclusive, replay.HERE / "p4_r31.sh")


def run(root, stage, label, head, minimum, smoke, stats=None):
    out = root / "p4_r31_out"
    require(out, stage)
    guard(root)
    cpus, mem = resources()
    peak = 0
    for name in ("T1", "T2"):
        path = out / (name + "_smoke.json")
        if path.exists():
            peak = max(peak, f.read(path)["max_rss_bytes"])
    par = old.positive_integer(os.environ["R31_PAR"]) if os.environ.get("R31_PAR") else parallel(cpus, mem, peak)
    metadata = dict(git_head=head, peripheral=f.perimeter(), stage=label, par=par, cpu=cpus,
                    available_bytes=mem, free_bytes=space(root, minimum))
    signature = None
    metadata["started"] = old.now_iso()
    old.save(out / "manifests" / (label + ".json"), metadata)
    if stage in ("PRE", "FZ"):
        data = f.proposal(root, head)
        if stage == "PRE":
            estimates = estimate(data["plan"], par)
            result = dict(inputs=data["inputs"], missing_references=data["unavailable"], estimates=estimates,
                          proposal_sha256=f.digest(data), **metadata)
            old.save(out / "PRE.json", result)
            print(json.dumps(dict(estimates=estimates, cpu=cpus, memory=mem, free=metadata["free_bytes"],
                                  missing_references=data["unavailable"]), ensure_ascii=False))
            space(root, minimum, sum(x.get("bytes") or 0 for x in estimates.values()))
        else:
            if f.digest(data) != f.read(out / "PRE.json")["proposal_sha256"]:
                raise ValueError("PRE inventory changed")
            signature = f.publish(out, data)
            print("freeze.json SHA256", signature, flush=True)
            result = dict(freeze_sha256=signature)
    else:
        data = f.locked(out, verify_inputs=True)
        signature = f.sha(out / "freeze.json")
        runner = Runner(root, data, par, minimum, smoke)
        if stage == "T0":
            result = parity.check(root, out)
            print(result["label"])
        elif stage == "J":
            from tools.p4.r31 import digest, enc_judge
            previous = digest.backup(out)
            result = enc_judge.summary(out)
            old.save(out / "J.json", result)
            counts = digest.write(out, result)
            if stats is not None:
                stats.update(counts)
            digest.compare(out, previous)
        else:
            if not (out / ".sealed_opened").is_file():
                raise ValueError("Missing T0 opening record")
            only = os.environ.get("R31_ONLY")
            result = runner.history(only) if stage == "T2" else runner.table(stage)
            if only:
                used = {r["path"]: r for r in runner.usage}
                if used:
                    result["usage"] = list(used.values())
            else:
                result["usage"] = runner.usage
            if smoke:
                total = sum(r["wall_seconds"] for r in runner.usage)
                peak = max((r["peak_rss_bytes"] or 0 for r in runner.usage), default=0)
                result.update(max_rss_bytes=peak, estimated_seconds=total/max(1, len(runner.usage))*result["units"]/par)
                print("estimate seconds (mean measured unit time x units / parallelism)", result["estimated_seconds"])
        f.locked(out, verify_inputs=True)
    guard(root)
    metadata.update(freeze_sha256=signature)
    old.save(out / (label + ".json"), result)
    old.save(out / "manifests" / (label + ".json"), metadata)
    return signature, result


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, default="/root/autodl-tmp")
    parser.add_argument("--stage", required=True, choices=(*DEPS, "PLAN", "STATUS"))
    parser.add_argument("--min_free_gb", type=old.minimum_free, default=10.)
    args = parser.parse_args()
    stage, root = args.stage, args.root.resolve()
    os.environ["STAGE"] = stage
    out = f.allowed(root / "p4_r31_out")
    for folder in ("logs", "manifests", "_stale", "T1", "T1b", "T2"):
        inside(out, out / folder)
    only = os.environ.get("R31_ONLY")
    if only is not None and (only not in replay.DEPS or stage not in ("T2", "PLAN")
                             or os.environ.get("R31_SMOKE") == "1"):
        parser.error(f"Invalid R31_ONLY={only} for {stage}")
    if stage == "PLAN":
        return plan(root, only or "R19S2")
    if stage == "STATUS":
        return status(out)
    if stage == "J" and f.allowed(out / "prev_J").exists():
        raise FileExistsError(f"Backup already exists: {out / 'prev_J'}")
    out.mkdir(exist_ok=True)
    smoke = os.environ.get("R31_SMOKE") == "1"
    if smoke and stage not in ("T1", "T2"):
        parser.error("Smoke is only defined for T1 and T2")
    label = stage + ("_smoke" if smoke else "")

    def task():
        head = host.head(replay.CODE)
        with exclusive(out / ".stage.lock"), old.stage_lock(out, label, head):
            if only:
                require(out, "J")
                previous = prior(out)
                if previous["stages"][only]["status"] == "COMPLETE":
                    print(only, "already complete")
                    return int(any(x["status"] != "COMPLETE" for x in previous["stages"].values()))
            flag = out / ("STATUS_" + label)
            start = time.monotonic()
            old.save(flag, dict(status="RUNNING"))
            try:
                stats = {}
                stamp, result = run(root, stage, label, head, args.min_free_gb, smoke, stats)
                partial = any(x["status"] != "COMPLETE" for x in result.get("stages", {}).values())
                old.save(flag, dict(status="PARTIAL" if partial else "COMPLETE", freeze_sha256=stamp,
                                    wall_seconds=time.monotonic()-start, result_sha256=f.sha(out / (label + ".json")), **stats))
                print(label, "PARTIAL" if partial else "COMPLETE")
                return int(partial)
            except Exception:
                old.save(flag, dict(status="FAILED", wall_seconds=time.monotonic()-start))
                raise

    return dispatch(out, label, task)


if __name__ == "__main__":
    raise SystemExit(main())
