"""MLM1-only CPU stages, isolated from the concurrent R31 job."""
import os
import sys
from pathlib import Path
import json
import time
from concurrent.futures import ThreadPoolExecutor
import subprocess
import shutil
import tempfile
import re

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
from tools.p4.r31 import driver as prev, freeze as f, replay, parity
from tools.p4.r19 import driver as old, core
from tools.p4.r32 import baselines as b

HERE = Path(__file__).resolve().parent
METHODS = ("B* DB QE-DBA QE+M QE+Const QE+CtxOnly QEir A-2f-ctxn KR RVN KRir RVNir GP-same "
           "QE+GP-same GSRW GSRWir QE+GSRW MBSOS MBSOS-cal MBSOSir-cal QE+M-k10 QE+M-k50").split()
DEPS = {"PRE": (), "S0": ("PRE",), "E": ("S0",), "TM": ("PRE",), "J": ("E", "TM")}
GB = 2**30


def check_idle(commands=None):
    if commands is None:
        if os.name == "nt":
            commands = subprocess.check_output([
                "powershell.exe", "-NoProfile", "-Command",
                "Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%.exe'\" | "
                "Select-Object -ExpandProperty CommandLine"], errors="replace", text=True).splitlines()
        else:
            commands = []
            for file in Path("/proc").glob("[0-9]*/cmdline"):
                try:
                    args = file.read_bytes().decode(errors="replace").split("\0")
                except (ProcessLookupError, FileNotFoundError, PermissionError):
                    continue
                if args and "python" in Path(args[0]).name:
                    commands.extend(args[1:])
    for cmd in commands:
        if re.search(r"tools(?:/|\.)p4(?:/|\.)r31(?:/|\.)driver(?:\.py)?(?:$|[\s\"'])", cmd.replace(chr(92), "/")):
            raise RuntimeError("R31 driver is running. Wait for it to finish.")


def limits(cpus, memory, base=Path("/sys/fs/cgroup")):
    def field(*paths):
        for path in paths:
            file = base/path
            if file.is_file():
                return file.read_text().strip()
        return "max"

    mem = field("memory.max", "memory/memory.limit_in_bytes", "memory.limit_in_bytes")
    cpu = field("cpu.max").split()
    if len(cpu) == 1:
        cpu = [field("cpu/cpu.cfs_quota_us", "cpu,cpuacct/cpu.cfs_quota_us", "cpu.cfs_quota_us"),
               field("cpu/cpu.cfs_period_us", "cpu,cpuacct/cpu.cfs_period_us", "cpu.cfs_period_us")]
    if mem not in ("max", "-1"):
        memory = min(memory, int(mem))
    if cpu[0] not in ("max", "-1"):
        cpus = min(cpus, max(1, int(cpu[0])//int(cpu[1])))
    return dict(cpus=cpus, memory_bytes=memory, memory_max=mem, cpu_max=cpu)


def plan(root, limits_by_set):
    rows = []
    for ds in replay.DATA:
        for s in old.SEEDS:
            for fit in old.FITS:
                c = replay.cfg(root, "mlm1", ds, s, fit)
                dest = root / f"p4_r32_out/E/{ds}/s{s}_f{fit}"
                mixes = old.MIXES + (["Mcam1", "Mcam2"] if ds == "rgbnt" else []) + list(b.MIX)
                argv = replay.command(c, s, fit, dest, METHODS, "r32_eval", False, mixes, cams=c["cams"],
                                      extra=["--nogate_rmax", "--bridge_limit", limits_by_set[ds]])
                rows.append(replay.job("E", ds, s, fit, dest, argv))
    return rows


def reference(root, row):
    return root/"p4_r31_out/T1/mlm1"/row["ds"]/Path(row["path"]).name


def inventory(rows):
    return {str(p): f.fact(b.allowed(p)) for p in sorted({p for r in rows for p in f.sources(r["argv"])})}


def benchmark():
    rng = np.random.default_rng(7)
    x = rng.random((32, 512), dtype=np.float32)
    g = rng.random((512, 512), dtype=np.float32)
    av = np.arange(512) % 2
    b.bridge(x, g, av, .95)
    start = time.perf_counter()
    for _ in range(3):
        b.bridge(x, g, av, .95)
    return (time.perf_counter()-start)/(3*32*512**2)


def prepare(root, par):
    rows = plan(root, dict.fromkeys(replay.DATA, 0))
    inputs = inventory(rows)
    rate = benchmark()
    estimates, bridge = {}, {}
    for ds in replay.DATA:
        units = [r for r in rows if r["ds"] == ds]
        history, work, shapes = [], [], {}
        for r in units:
            folder = b.allowed(reference(root, r))
            manifest = b.allowed(folder/"manifest.json")
            if manifest.is_file():
                usage = f.read(manifest)["usage"]
                size = sum(b.allowed(p).stat().st_size for p in folder.rglob("*") if p.is_file())
                history.append(dict(file=str(manifest), size=size, **usage))
            if r["fit"] != 7001:
                continue
            c = replay.cfg(root, "mlm1", ds, r["seed"], 7001)
            count = 0
            for key, factor in (("dev", 5*len(b.BRIDGE)), ("test", len(old.ASSIGN_SEEDS)*
                                (r["argv"].index("--skip_joint")-r["argv"].index("--mixes")-1))):
                with np.load(b.allowed(c[key]), allow_pickle=False) as z:
                    q, n = len(z["clean/txt_pids"]), len(z["clean/img_pids"])
                shapes[c[key]] = [q, n]
                count += (3*factor + (6*len(b.BRIDGE) if key == "dev" else 0))*q*n*n
            work.append(count)
        mean = sum(x["wall_seconds"] for x in history)/len(history) if history else 0
        seconds = rate*max(work)
        bridge[ds] = 200 if seconds+mean > 1800 else 0
        estimates[ds] = dict(samples=history, query_gallery=shapes, history_seconds=mean or None,
                             full_bridge_seconds=seconds, estimated_unit_seconds=seconds+mean,
                             history_total_seconds=mean*len(units)/par if mean else None,
                             bytes=int(sum(x["size"] for x in history)*len(units)/len(history)) if history else None)
    return dict(inputs=inputs, plan=plan(root, bridge), estimates=estimates, bridge_limit=bridge,
                seconds_per_triplet=rate)


def normalized(folder):
    files = {}
    for p in folder.iterdir():
        if p.name == "driver.log":
            continue
        if p.name.endswith(("_run_record.json", "_r17log.json")):
            data = f.read(p)
            for key in ("wall_seconds", "finished", "times"):
                data.pop(key, None)
            if "args" in data:
                data["args"].pop("out")
            files[p.name] = f.digest(data)
        else:
            files[p.name] = f.sha(p)
    return files


def regression(root, out, pre):
    row = pre["plan"][0]
    cfg = replay.cfg(root, "mlm1", "rgbt", 101, 7001)
    runs = []
    # R31 only accepts its frozen full command at the original archive path.
    # Stage the identical bytes for the two reduced invocations.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        source = b.allowed(cfg["test"])
        dest = Path(tmp)/source.name
        shutil.copyfile(source, dest)
        if f.fact(dest) != pre["inputs"][str(source)]:
            raise ValueError("S0 archive differs")
        cfg["test"] = str(dest)
        for script in ("r31_eval", "r32_eval"):
            folder = out/"S0"/script
            prev.retire(out, folder)
            folder.mkdir(parents=True)
            argv = replay.command(cfg, 101, 7001, folder, METHODS[:1]+METHODS[2:5], script, False, ["M0", "M4"],
                                  [7031], extra=["--nogate_rmax"])
            usage = prev.execute(argv, folder/"driver.log")
            runs.append(dict(argv=argv, usage=usage, outputs=normalized(folder)))
    a, z = [r["outputs"] for r in runs]
    diff = [k for k in a.keys() | z.keys() if a.get(k) != z.get(k)]
    if diff:
        raise ValueError(f"S0 outputs differ {diff}")
    ref = b.allowed(reference(root, row))
    state = "skipped: no R31 T1 cells"
    if list(ref.glob("*_cells.csv")):
        path = b.allowed(parity.cells(ref))
        errors = core.compare_cells(parity.cells(out/"S0/r32_eval"), path, tolerance=1e-6)
        if errors:
            raise ValueError(errors)
        state = dict(path=str(path), sha256=f.sha(path), differences=errors)
    return dict(runs=runs, identical=True, historical=state)


def require(out, stage, signature):
    for dep in DEPS[stage]:
        status = f.read(out/("STATUS_"+dep))
        if (status["status"] != "COMPLETE" or status["signature"] != signature or
                status["sha256"] != f.sha(out/(dep+".json"))):
            raise ValueError(f"{stage} requires current {dep}")


def execute(root, stage, label, head, minimum, smoke):
    out = root/"p4_r32_out"
    code = [*HERE.glob("*.py"), HERE/"p4_r32.sh", replay.TRANSFER/"r31_eval.py",
            replay.TRANSFER/"r32_eval.py", replay.P4/"r18/run_frozen.py"]
    files = {str(p): f.sha(p) for p in code}
    sig = f.digest([head, files])
    require(out, stage, sig)
    cpu, mem = prev.resources()
    caps = limits(cpu, mem)
    peak = f.read(out/"E_smoke.json")["peak"] if (out/"E_smoke.json").exists() else 0
    par = (old.positive_integer(os.environ["R32_PAR"]) if os.getenv("R32_PAR")
           else prev.parallel(caps["cpus"], caps["memory_bytes"], peak))
    manifest = dict(stage=label, head=head, files=files, host_cpu=cpu, host_available=mem,
                    cgroup=caps, parallel=par, free=prev.space(root, minimum))
    old.save(out/"manifests"/(label+".json"), manifest)
    if stage == "PRE":
        result = dict(prepare(root, par), **manifest)
        print(json.dumps(result, ensure_ascii=False))
        need = sum(v["bytes"] or 0 for v in result["estimates"].values())
        prev.space(root, minimum, need)
    else:
        pre = f.read(out/"PRE.json")
        if inventory(pre["plan"]) != pre["inputs"]:
            raise ValueError("Inputs changed since PRE")
        if stage == "S0":
            result = regression(root, out, pre)
        elif stage == "E":
            def worker(row):
                check_idle()
                usage = prev.unit(out, row, pre, sig, minimum)
                print(json.dumps(usage), flush=True)
                return usage
            with ThreadPoolExecutor(max_workers=par) as pool:
                used = list(pool.map(worker, pre["plan"][:1] if smoke else pre["plan"]))
            result = dict(usage=used, peak=max(r["peak_rss_bytes"] or 0 for r in used),
                          estimate_seconds=sum(r["wall_seconds"] for r in used)*18/len(used)/par)
            print("Mean unit seconds x 18 / parallelism", result["estimate_seconds"], "peak RSS", result["peak"])
        elif stage == "TM":
            from tools.p4.r32 import timing32
            result = timing32.suite()
        else:
            from tools.p4.r32 import judge32
            for row in pre["plan"]:
                folder = Path(row["path"])
                record = f.read(folder/"manifest.json")
                if record["spec"]["command"] != row["argv"] or record["outputs"] != prev.hashes(folder):
                    raise ValueError(f"Invalid E unit {folder}")
            result = judge32.write(out)
        if inventory(pre["plan"]) != pre["inputs"]:
            raise ValueError("Read-only inputs changed")
    old.save(out/(label+".json"), result)
    return sig


def dispatch(out, label, task):
    if os.name == "nt":
        os.environ["R27_DETACH"] = os.getenv("R32_DETACH", "0")
        return prev.host.dispatch(out, label, task)
    os.environ["R23_DETACH"] = "0" if prev.process.GATE in os.environ else os.getenv("R32_DETACH", "0")
    return prev.process.dispatch(out, label, task, prev.exclusive, HERE/"p4_r32.sh")


def main():
    check_idle()
    root = b.allowed(os.getenv("P4_ROOT", "/root/autodl-tmp"))
    out = b.allowed(root/"p4_r32_out")
    stage = os.environ["STAGE"]
    for name in ("logs", "manifests", "_stale", "E", "S0", "reports"):
        prev.inside(out, out/name)
    if stage == "STATUS":
        for label in (*DEPS, "E_smoke"):
            flag = b.allowed(out/("STATUS_"+label))
            pid = prev.process.read_pid(out/"logs"/(label+".pid"))
            print(label, f.read(flag)["status"] if flag.exists() else "IDLE",
                  "pid", pid if prev.process.is_live(pid) else None)
        return 0
    smoke = os.getenv("R32_SMOKE") == "1"
    if stage not in DEPS or (smoke and stage != "E"):
        raise ValueError("Invalid stage or smoke flag")
    label = stage + ("_smoke" if smoke else "")
    minimum = old.minimum_free(os.getenv("R32_MIN_FREE_GB", "10"))
    out.mkdir(exist_ok=True)

    def task():
        head = prev.host.head(replay.CODE)
        with prev.exclusive(out/".stage.lock"), old.stage_lock(out, label, head):
            flag = out/("STATUS_"+label)
            old.save(flag, dict(status="RUNNING"))
            start = time.monotonic()
            try:
                sig = execute(root, stage, label, head, minimum, smoke)
                old.save(flag, dict(status="COMPLETE", signature=sig, sha256=f.sha(out/(label+".json")),
                                    wall_seconds=time.monotonic()-start))
                print(label, "COMPLETE")
                return 0
            except Exception:
                old.save(flag, dict(status="FAILED"))
                raise
    return dispatch(out, label, task)


if __name__ == "__main__":
    raise SystemExit(main())
