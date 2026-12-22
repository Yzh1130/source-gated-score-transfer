"""T0 archive checks and keyed output comparisons."""
import csv
from pathlib import Path

import numpy as np
from tools.p4.r18.workflow import KEYS12
from tools.p4.r19 import core
from tools.p4.r31 import freeze, replay


def weights(path):
    import torch
    state = torch.load(freeze.allowed(path), map_location="cpu", weights_only=True)["model"]
    return {k.removeprefix("module."): v for k, v in state.items()
            if not k.removeprefix("module.").startswith("fusion_module.")}


def parameters(a, b):
    import torch
    left, right = weights(a), weights(b)
    if not left or left.keys() != right.keys():
        return "parameter keys differ"
    for name, x in left.items():
        if not torch.equal(x, right[name]):
            return "parameter differs: " + name
    return None


def archive(path):
    path = freeze.allowed(path)
    if "sealed_test" in path.parts:
        out = path.parents[3] / "p4_r31_out"
        locked = freeze.locked(out)
        if not (out / ".sealed_opened").exists() or locked["inputs"].get(str(path)) != freeze.fact(path):
            raise ValueError("Missing T0 opening record or changed archive")
    return np.load(path, allow_pickle=False)


def compare(a, b):
    rows = {}
    with archive(a) as ref, archive(b) as new:
        for k in KEYS12:
            if k not in ref or k not in new or ref[k].shape != new[k].shape:
                rows[k] = dict(ok=False, reason="missing or shape")
                continue
            x, y = ref[k], new[k]
            if k.endswith("pids"):
                rows[k] = dict(ok=np.array_equal(x, y))
                continue
            x, y = x.astype(float), y.astype(float)
            den = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
            if not len(x) or not np.isfinite(den).all() or not (den > 0).all():
                rows[k] = dict(ok=False, reason="undefined cosine")
                continue
            value = float(np.min((x*y).sum(axis=1) / den))
            rows[k] = dict(ok=value >= .9999, min_cosine=value, max_absolute=float(np.max(np.abs(x-y))))
    return rows


def decision(rows):
    premise = all(not x["reason"] for x in rows.values())
    ok = all(key["ok"] for x in rows.values() for key in x["features"].values())
    label = ("前提不成立，不作判据" if not premise else "第三十轮导出路径与标准导出一致" if ok
             else "第三十轮导出路径未通过核验")
    return dict(label=label, excluded=["dcalignf", "vitl"] if premise and not ok else [], seeds=rows)


def check(root, out):
    data = freeze.locked(out)
    paths, rows = {}, {}
    for s in replay.old.SEEDS:
        base, fused = [replay.cfg(root, e, "rgbt", s, 7001) for e in ("s1", "dcalignf")]
        ck, = [k for k in freeze.read(fused["seal"]) if k.endswith("/last.pth") or k.endswith("\\last.pth")]
        names = [base["checkpoint"], ck, base["test"], fused["test"]]
        if any(freeze.fact(k) != data["inputs"][k] for k in names):
            raise ValueError("T0 inputs changed")
        rows[str(s)] = dict(reason=parameters(*names[:2]), sources=names)
        paths[str(s)] = names[2:]
    freeze.mark_open(out)
    for s, (a, b) in paths.items():
        rows[s]["features"] = compare(a, b)
    return decision(rows)


def cameras(root, seed, test):
    meta = freeze.read(root / f"p4_r18_out/exports/r201_test_s{seed}/item_meta.json")
    cams = root / f"p4_r18_out/feats/cams_s{seed}.npz"
    with np.load(freeze.allowed(cams), allow_pickle=False) as c, archive(test) as z:
        if (core.raw_gallery(z).tolist() != meta["gallery_raw_pids"] or
                z["clean/query_raw_pids"].tolist() != meta["query_raw_pids"] or
                c["test_cams"].tolist() != meta["gallery_cameras"]):
            raise ValueError("Test camera order mismatch")
        for key in ("clean/gallery_file_paths", "gallery_file_paths"):
            if key in z and [Path(x).name for x in z[key]] != meta["gallery_filenames"]:
                raise ValueError("Test camera filenames differ")


def cells(directory):
    return replay.old.unique(freeze.allowed(directory), "*_cells.csv")


def regression(current, reference, strict=False):
    left, right = cells(current), cells(reference)
    errors = core.compare_cells(left, right, tolerance=1e-6)

    def keys(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = {tuple(row[k] for k in ("evalset", "mixture", "aseed", "method")) for row in reader}
            return rows, reader.fieldnames

    a, cols = keys(left)
    b, other = keys(right)
    if strict and cols != other:
        errors.append("Different cell columns")
    if not strict:
        b = {k for k in b if k[0] == "test"}
    missing = a ^ b if strict else b - a
    errors.extend(f"Missing cell {k}" for k in sorted(missing))
    return errors
