"""CPU equivalence and intervention checks on generated archives."""
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from test_r17_archives import archive
from test_r25 import CLOCK, TRANSFER, read_files, run
from tools.p4.r19.r19_judge import extract_function
from tools.p4.r31 import replay

SCRIPT = TRANSFER / "r31_eval.py"


def evaluate(root, script=SCRIPT, extra=(), dim=16, fusion=True, union=False):
    for part, i in (("dev", 1), ("test", 2)):
        z = archive(i, i * 100, dim=dim)
        if fusion:
            for key in list(z):
                state = key.split("/")[0]
                if "missing" not in state:
                    z[state + "/f_fused"] = -z["clean/f_rgb"]
        np.savez(root / (part + ".npz"), **z)
    np.savez(root / "train.npz", f_ir=np.random.default_rng(3).normal(size=(36, dim)),
             raw_pids=np.repeat(np.arange(300, 312), 3))
    out = root / "out"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir()
    np.savez(root / "cams.npz", dev_cams=np.tile(["cam1", "cam2", "cam3"], 12), test_cams=np.tile(["cam1", "cam2", "cam3"], 12))
    args = replay.generalization(root, root)[-4 if union else 3]["argv"]
    args = args[args.index("--b12"):]
    for opt, val in (("--feats", root), ("--out", out), ("--adapter", "dev"), ("--base", "dev"),
                     ("--train_ir_npz", root / "train.npz"), ("--test_npz", root / "test.npz")):
        args[args.index(opt)+1] = val
    args[args.index("--assign_seeds")+1:args.index("--mixes")] = [7031]
    args[args.index("--mixes")+1:args.index("--skip_joint")] = ["M0", "M4", "Mcam1", "Mcam2"] if union else ["M0", "M4"]
    if union:
        args[args.index("--item_cams")+1] = root / "cams.npz"
    else:
        args[args.index("--methods")+1:args.index("--grid_preset")] = ["B*", "QE-DBA", "QE+M", "QE+EM", "QE+Const", "QEir"]
    if "--em_curve" in args:
        args.remove("--em_curve")
    if "--fused_complete" in args:
        args.remove("--fused_complete")
    result = run(["-c", CLOCK, script, *args, *extra])
    if fusion:
        assert not result.returncode, result.stdout[-500:] + result.stderr
    else:
        assert result.returncode and "f_fused" in result.stderr
        return
    return read_files(out)


def test_default_and_curves(tmp_path):
    before = evaluate(tmp_path, TRANSFER / "r26_alloc.py")
    assert before == evaluate(tmp_path)
    evaluate(tmp_path, extra=["--em_curve"])
    with next((tmp_path/"out").glob("*_cells.csv")).open() as f:
        rows = {(r["mixture"], r["method"]): r for r in csv.DictReader(f)}
    for mx in ("M0", "M4"):
        for k, method in (("0", "QE-DBA"), ("1", "QE+EM")):
            for metric in ("mAP", "R1", "R5", "R10", "mINP"):
                assert rows[mx, "QE+EM@"+k][metric] == rows[mx, method][metric]


def test_fusion(tmp_path):
    before = evaluate(tmp_path)
    after = evaluate(tmp_path, extra=["--fused_complete"])
    for suffix in ("_maplog.csv", "_ctxlog.csv"):
        name, = [k for k in before if k.endswith(suffix)]
        assert before[name] == after[name]
    assert before != after
    evaluate(tmp_path, extra=["--fused_complete"], fusion=False)


@pytest.mark.parametrize("space", ["L1", "L2"])
def test_projection(tmp_path, space):
    evaluate(tmp_path, extra=["--link_space", space])
    def norm(x):
        return x / np.linalg.norm(x, axis=1, keepdims=True)
    fn = extract_function(TRANSFER / "r27_s0.py", "link_projection", {"l2n": norm})
    with np.load(tmp_path/"train.npz") as z:
        x = z["f_ir"]
    proj = fn(space, x, None, .5)
    np.testing.assert_allclose(proj(x), norm(x if space == "L1" else x-x.mean(0)))
    with np.load(tmp_path/"test.npz") as z:
        fe = proj(z["clean/f_ir"])
        ids = z["clean/img_pids"]
    sim = fe @ fe.T
    np.fill_diagonal(sim, -np.inf)
    with next((tmp_path/"out").glob("*_maplog.csv")).open() as f:
        row = next(csv.DictReader(f))
    assert float(row["acc_train_id_wccn"]) == pytest.approx(np.mean(ids[sim.argmax(1)] == ids))


def test_wide(tmp_path):
    evaluate(tmp_path, dim=768)


def test_union(tmp_path):
    evaluate(tmp_path, union=True)
