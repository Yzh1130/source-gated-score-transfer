"""Canonical paths and per-item inventories for the two generations of outputs."""
from pathlib import Path
import re
from tools.p4.r31 import freeze as f, replay
from tools.p4.r32.guard import allowed

HERE = Path(__file__).resolve().parent
VENDOR = HERE/"vendor"
SEEDS, FITS = (101, 102, 103), (7001, 7002, 7003)
SETS = ("rgbt", "rgbnt", "rgbnt_subset")
UNITS = [(s, t) for s in SEEDS for t in FITS]
ITEMS = tuple("X"+str(i) for i in range(1, 9))
CONSTS = ("p4_r17_out/const", "p4_r18_out/const", "p4_r18_out/subset/const")
DIAG = ("p4_r18_out/test/constrained", CONSTS[1], "p4_r18_out/xcam",
        "p4_r18_out/subset/test/constrained", CONSTS[2], CONSTS[0])


def safe(file):
    p = allowed(file)
    if "p4_r32_out" in [x.lower() for x in p.parts] or ".." in p.parts:
        raise ValueError("Outside R33 input scope")
    return p


def target(root, file):
    p = safe(file)
    out = safe(root/"p4_r33_out")
    if (not p.is_relative_to(out) or (p.is_file() and p.stat().st_nlink > 1)
            or any(re.fullmatch(r"p4_r(?:1[3-9]|2[0-9]|3[0-2])_out", x.lower()) for x in p.parts)):
        raise ValueError("Write outside R33")
    return p


def read(p):
    return f.read(safe(p))


def unit(parent, s, t):
    return safe(parent/f"s{s}_f{t}")


def phases(root):
    return (root, root/"p4_r31_out/T2")


def fit_inputs(root, old, ds, s):
    cfg = replay.cfg(root, "mlm2" if old else "mlm1", ds, s, 7001)
    return safe(cfg["dev"]), safe(cfg["train_ir"])


def archives(root, old, ds, s):
    cfg = replay.cfg(root, "mlm2" if old else "mlm1", ds, s, 7001)
    if not old and ds == "rgbnt_subset":
        cfg["test"] = root/f"p4_r31_out/T2/subset/s{s}/rgbnt_testnov_s{s}.npz"
    return tuple(safe(cfg[k]) for k in ("dev", "test", "train_ir"))


def annotation(root):
    manifest = root/"p4_r19_out/checks/data_rgbt.json"
    data = read(manifest)
    path = safe(data["annotation_path"])
    if path.name not in ("Caption.json", "caption.json") or path.parent != safe(data["data_dir"]):
        raise ValueError("Unexpected RGBT annotation")
    return path


def logs(root, s):
    folder = safe(root/f"p4_r19_out/mlm1/runs/rgbnt_s{s}")
    files = [safe(root/f"p4_r19_out/mlm1/health/rgbnt_s{s}/health.json"),folder/"driver_run_record.json"]
    for run in sorted(safe(folder/"RGBNT201-PEDES").glob("*")):
        if safe(run).is_dir():
            files.extend(safe(run/name) for name in ("train_log.txt","run_record.json") if safe(run/name).is_file())
    return files


def inputs(root, item):
    current = root/"p4_r31_out"
    for old, base in zip((True, False), phases(root)):
        if item in ("X1", "X2", "X4", "X7"):
            indices = {"X1": (0, 1) if old else (0, 1, 2), "X2": (0,) if old else (0, 1),
                       "X4": (0,), "X7": (1,)}[item]
            if item == "X7" and not old:
                yield base/"p4_r17x/r17x_report.json"
                yield base/"p4_r18_out/report_const_full.json"
            if item == "X4" and not old:
                yield root/"p4_r19_out/checks/data_rgbt.json"
                if safe(root/"p4_r19_out/checks/data_rgbt.json").is_file():
                    yield annotation(root)
            for i in indices:
                for s, t in (UNITS[:1] if item == "X4" or (old and item == "X2") else UNITS):
                    folder = unit(base/CONSTS[i], s, t)
                    if item == "X2":
                        dev, train = fit_inputs(root,old,SETS[i],s)
                        yield dev
                        yield train
                        if not old:
                            directory = unit(current/"T1/mlm1"/SETS[i], s, t)
                            for suffix in ("selection.json", "run_record.json", "ctxlog.csv"):
                                yield directory/f"r12_r19_s{s}_f{t}_{suffix}"
                            yield directory/f"r17_r19_s{s}_f{t}_r17log.json"
                            yield directory/"driver.log"
                            if i:
                                yield directory/"degenerate_fits.json"
                        continue
                    yield folder/f"r12_c_s{s}_f{t}_run_record.json"
                    yield folder/f"r17_c_s{s}_f{t}_perq_ext.pkl"
                    yield from archives(root, old, SETS[i], s)[:2]
                    if item == "X7":
                        yield folder/f"r12_c_s{s}_f{t}_summary.csv"
                        yield folder/f"r12_c_s{s}_f{t}_cells.csv"
        elif item == "X3":
            for sub in DIAG:
                tag = "c" if sub.endswith("const") else "x" if sub.endswith("xcam") else "t_constrained"
                for s,t in UNITS:
                    yield unit(base/sub, s, t)/f"r12_{tag}_s{s}_f{t}_diag_cells.csv"
        elif item == "X5":
            for sub in DIAG[:-1]:
                for s,t in UNITS:
                    yield unit(base/sub, s, t)/"degenerate_fits.json"
            if not old:
                for ds in SETS[:2]:
                    for s,t in UNITS:
                        folder = unit(current/"T1/mlm1"/ds,s,t)
                        yield folder/f"r12_r19_s{s}_f{t}_selection.json"
                        if ds == "rgbnt":
                            yield folder/"degenerate_fits.json"
    if item == "X6":
        for s in SEEDS:
            yield from logs(root,s)
    if item == "X8":
        for letter in "AB":
            yield current/f"DIGEST31_{letter}.txt"
        for ds in SETS[:2]:
            for s,t in UNITS:
                for sub in ("T1/mlm1", "T1b/curve"):
                    yield unit(current/sub/ds,s,t)/f"r12_r19_s{s}_f{t}_cells.csv"


def inventory(root, item, cache=None):
    cache = {} if cache is None else cache
    result = {}
    for path in inputs(root,item):
        path = safe(path)
        if path not in cache:
            cache[path] = dict(bytes=path.stat().st_size,sha256=f.sha(path)) if path.is_file() else None
        result[str(path)] = cache[path]
    return result
