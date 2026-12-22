import os
from pathlib import Path
import subprocess
import sys
import time
import shutil

import numpy as np
import pytest
from tools.p4.r32 import driver as d


def test_limits(tmp_path):
    for name, val in (("cpu.max", "2500000 100000"), ("memory.max", 90*d.GB)):
        (tmp_path/name).write_text(str(val))
    caps = d.limits(208, 684*d.GB, tmp_path)
    assert (caps["cpus"], caps["memory_bytes"]) == (25, 90*d.GB)
    v1 = tmp_path/"legacy"
    (v1/"cpu").mkdir(parents=True)
    (v1/"memory").mkdir()
    (v1/"memory/memory.limit_in_bytes").write_text(str(12*d.GB))
    (v1/"cpu/cpu.cfs_quota_us").write_text("400000")
    (v1/"cpu/cpu.cfs_period_us").write_text("100000")
    caps = d.limits(208, 684*d.GB, v1)
    assert (caps["cpus"], caps["memory_bytes"]) == (4, 12*d.GB)
    assert d.prev.parallel(25, 90*d.GB, 0) == 15
    assert d.prev.parallel(25, 18*d.GB, 4*d.GB) == 2


def test_guard_and_commands(tmp_path):
    for path in ("test_b1_rgbt_s101.npz", "sealed_test/abc", "p4_r30_out/b", "b1.npz"):
        with pytest.raises(ValueError):
            d.b.allowed(tmp_path/path)
    with pytest.raises(RuntimeError):
        d.check_idle(["python /repo/IRRA-main/tools/p4/r31/driver.py --stage E"])
    d.check_idle(["python tools/p4/r32/driver.py"])
    plan = d.plan(tmp_path, dict(rgbt=200, rgbnt=0))
    assert len(plan) == 18
    for row in plan:
        args = row["argv"]
        assert args[args.index("--methods")+1:args.index("--grid_preset")] == d.METHODS
        assert "mlm1" in d.f.option(args, "--test_npz")
        assert ("--item_cams" in args) == (row["ds"] == "rgbnt")
        assert set(d.b.MIX) <= set(args)


def test_gate_resume(tmp_path):
    out = tmp_path/"p4_r32_out"
    out.mkdir()
    with pytest.raises(FileNotFoundError):
        d.require(out, "E", "a")
    row = dict(path=str(out/"test"), argv=["fake"])
    def worker(args, log):
        log.write_text("run")
        return dict(wall_seconds=.1, peak_rss_bytes=1)
    def call():
        return d.prev.unit(out, row, {}, "a", 0, worker)
    assert not call()["reused"]
    assert call()["reused"]
    (out/"test/driver.log").write_text("changed")
    assert not call()["reused"] and len(list((out/"_stale").iterdir())) == 1


def launch(path, **kwargs):
    shell = shutil.which("bash") if os.name != "nt" else "C:/Program Files/Git/bin/bash.exe"
    env = dict(os.environ, PYTHON=Path(sys.executable).as_posix(), SKIP_CONDA="1",
               P4_ROOT=path.as_posix(), R32_MIN_FREE_GB="0", **kwargs)
    return subprocess.run([shell, (d.HERE/"p4_r32.sh").as_posix()], cwd=path, env=env,
                          capture_output=True, text=True, timeout=80)


def test_status_and_detach(tmp_path):
    r = launch(tmp_path, STAGE="STATUS")
    assert "E IDLE" in r.stdout and r.returncode == 0, r.stderr
    out = tmp_path/"p4_r32_out"
    assert not out.exists()
    r = launch(tmp_path, STAGE="E", R32_SMOKE="1", R32_DETACH="1")
    assert r.returncode == 0, r.stderr
    for _ in range(500):
        if not (out/"logs/E_smoke.pid").exists():
            break
        time.sleep(.1)
    assert "STATUS_S0" in (out/"logs/E_smoke.log").read_text(encoding="utf-8")
    assert d.f.read(out/"STATUS_E_smoke")["status"] == "FAILED"


def test_pipeline(tmp_path, monkeypatch):
    from test_r17_archives import archive
    for ds in d.replay.DATA:
        for s in d.old.SEEDS:
            c = d.replay.cfg(tmp_path, "mlm1", ds, s, 7001)
            for k, i in (("dev", 1), ("test", 2)):
                path = Path(c[k])
                path.parent.mkdir(parents=True)
                np.savez(path, **archive(i, i*100))
            Path(c["train_ir"]).parent.mkdir(parents=True)
            np.savez(c["train_ir"], f_ir=np.random.default_rng(3).normal(size=(36, 16)),
                     raw_pids=np.repeat(np.arange(300, 312), 3))
            if c["cams"]:
                Path(c["cams"]).parent.mkdir(parents=True, exist_ok=True)
                np.savez(c["cams"], dev_cams=np.tile(["cam1", "cam2"], 18), test_cams=np.tile(["cam1", "cam2"], 18))
    monkeypatch.setenv("P4_ROOT", str(tmp_path))
    monkeypatch.setenv("R32_MIN_FREE_GB", "0")
    monkeypatch.setenv("R32_PAR", "1")
    out = tmp_path/"p4_r32_out"
    for stage in ("PRE", "S0", "E", "E"):
        monkeypatch.setenv("STAGE", stage)
        monkeypatch.setenv("R32_SMOKE", str(int(stage == "E")))
        assert d.main() == 0
    assert d.f.read(out/"S0.json")["identical"]
    assert d.f.read(out/"E_smoke.json")["usage"][0]["reused"]


def test_cli_paths(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tools.p4.r32.guard import check_cli
    source = tmp_path/"p4_r19_out/mlm1"
    source.mkdir(parents=True)
    args = SimpleNamespace(feats=source, out=tmp_path/"p4_r32_out/E", base="dev", adapter="dev",
                           tag="run", test_npz=source/"test.npz")
    args.test_npz.touch()
    for stage in ("E","S0"):
        monkeypatch.setenv("STAGE", stage)
        check_cli(args)
    sealed = tmp_path/"p4_r30_out/sealed_test"
    sealed.mkdir(parents=True)
    for bad in (sealed/"test.npz", source/"test_b1_example.npz", tmp_path/"other.npz"):
        bad.touch()
        args.test_npz = bad
        with pytest.raises(ValueError):
            check_cli(args)
    try:
        (source/"link").symlink_to(sealed, target_is_directory=True)
    except OSError:
        pytest.skip("Symbolic links unavailable")
    args.test_npz = source/"link/test.npz"
    with pytest.raises(ValueError):
        check_cli(args)
