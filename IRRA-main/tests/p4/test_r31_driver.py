import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import pytest
from tools.p4.r31 import driver as d


def test_gate_and_resume(tmp_path):
    root = tmp_path.resolve()
    out = root/"p4_r31_out"
    out.mkdir()
    with pytest.raises(FileNotFoundError):
        d.require(out, "T1")
    path = out/"T1"/"unit"
    row = dict(path=str(path), argv=["fake"])
    calls = []

    def run(cmd, log):
        calls.append(cmd)
        log.write_bytes(b"test")
        return dict(wall_seconds=1., peak_rss_bytes=5)

    def apply():
        return d.unit(out, row, dict(inputs={}), "locked", 0, run)

    assert not apply()["reused"] and apply()["reused"]
    (path/"driver.log").write_bytes(b"other")
    assert not apply()["reused"] and len(calls) == 2
    assert len(list((out/"_stale").iterdir())) == 1
    assert d.parallel(16, 90*d.GB, 0) == 15
    assert d.parallel(16, 30*d.GB, 4*d.GB) == 4


def test_outside(tmp_path):
    bash = shutil.which("bash") if os.name != "nt" else "C:/Program Files/Git/bin/bash.exe"
    if not bash or not Path(bash).exists():
        pytest.skip("Bash unavailable")
    env = dict(os.environ, SKIP_CONDA="1", PYTHON=sys.executable.replace(chr(92), "/"),
               STAGE="STATUS", P4_ROOT=tmp_path.as_posix())
    result = subprocess.run([bash, (d.replay.HERE/"p4_r31.sh").as_posix()], cwd=tmp_path,
                            env=env, capture_output=True, text=True)
    assert result.returncode == 0 and "T1b IDLE" in result.stdout, result.stderr
    assert not (tmp_path/"p4_r31_out").exists()


def test_background(tmp_path, capsys):
    directory = tmp_path/"a/b/c/d"
    directory.mkdir(parents=True)
    script = directory/"fake.py"
    script.write_text(f"""import sys, time
from pathlib import Path
sys.path.insert(0, {str(d.replay.CODE)!r})
from tools.p4.r31 import driver
driver.__file__ = __file__
driver.replay.HERE = Path(__file__).parent
def work():
    time.sleep(2)
    return 0
raise SystemExit(driver.dispatch(Path({str(tmp_path)!r}), "T1", work))
""", encoding="utf-8")
    (directory/"p4_r31.sh").write_text('exec "$PYTHON" -B "' + str(script) + '"\n', newline="\n")
    subprocess.run([sys.executable, "-B", script], env=dict(os.environ, R31_DETACH="1"), check=True)
    pid = tmp_path/"logs/T1.pid"
    assert d.process.is_live(d.process.read_pid(pid))
    d.status(tmp_path)
    assert "T1 IDLE pid " in capsys.readouterr().out
    for _ in range(300):
        if not pid.exists():
            break
        time.sleep(.1)
    assert not pid.exists() and (tmp_path/"logs/T1.log").read_text().strip().endswith("EXIT 0")


@pytest.mark.skipif(os.name == "nt", reason="Uses the Linux background launcher")
@pytest.mark.parametrize("stage", ["T1", "T2"])
def test_detached_smoke_gate(tmp_path, stage):
    env = dict(os.environ, SKIP_CONDA="1", PYTHON=sys.executable, STAGE=stage,
               P4_ROOT=str(tmp_path), R31_DETACH="1", R31_SMOKE="1", R31_MIN_FREE_GB="0")
    subprocess.run(["bash", d.replay.HERE/"p4_r31.sh"], cwd=tmp_path, env=env, check=True)
    label = stage + "_smoke"
    out = tmp_path/"p4_r31_out"
    for _ in range(300):
        if not (out/"logs"/(label+".pid")).exists():
            break
        time.sleep(.1)
    # The child must reach the T0 prerequisite even with the separate smoke PID label.
    assert json.loads((out/("STATUS_"+label)).read_text())["status"] == "FAILED"
    assert "STATUS_T0" in (out/"logs"/(label+".log")).read_text()
    assert not (out/("STATUS_"+stage)).exists()


def test_pre_to_smoke(tmp_path, monkeypatch):
    import torch
    import numpy as np
    from test_r31_freeze import mock_tree
    from test_r17_archives import archive

    root = tmp_path.resolve()
    out = mock_tree(root)
    for item in d.PROTECTED:
        (root/item).mkdir(exist_ok=True)
    (out/"logs").mkdir()
    manifest = root/"p4_r30_out/sealed_test/manifest.json"
    sealed = d.f.read(manifest)
    for s in d.old.SEEDS:
        base, fused = [d.replay.cfg(root, e, "rgbt", s, 7001) for e in ("s1", "dcalignf")]
        seal = d.f.read(fused["seal"])
        ck, = [p for p in seal if p.endswith("last.pth")]
        torch.save(dict(model={"w": torch.ones(3)}), base["checkpoint"])
        torch.save(dict(model={"w": torch.ones(3), "fusion_module.w": torch.ones(2)}), ck)
        seal[ck] = d.f.fact(ck)
        d.old.save(fused["seal"], seal)
        arrays = archive(4, 200)
        np.savez(base["test"], **arrays)
        np.savez(fused["test"], **arrays)
        sealed["units"][Path(fused["test"]).stem].update(**d.f.fact(fused["test"]), checkpoint_sha256=d.f.sha(ck))
    d.old.save(manifest, sealed)
    c = d.replay.cfg(root, "mlm1", "rgbt", 101, 7001)
    np.savez(c["dev"], **archive(2, 100))
    np.savez(c["test"], **archive(3, 200))
    np.savez(c["train_ir"], f_ir=np.random.default_rng(4).normal(size=(36, 16)),
             raw_pids=np.repeat(np.arange(3000, 3012), 3))
    (Path(c["reference"])/"r12_mock_cells.csv").write_text(
        "evalset,mixture,aseed,method,mAP\ntest,M4,7031,B*,-10\n")
    with pytest.raises(FileNotFoundError):
        d.parity.archive(fused["test"])
    monkeypatch.setenv("R31_PAR", "1")
    monkeypatch.setenv("R31_DETACH", "0")
    for stage in ("PRE", "FZ", "T0", "T1"):
        monkeypatch.setattr(sys, "argv", ["driver.py", "--root", str(root), "--stage", stage, "--min_free_gb", "0"])
        monkeypatch.setenv("R31_SMOKE", "1" if stage == "T1" else "0")
        assert d.main() == 0
        assert (out/".sealed_opened").exists() == (stage in ("T0", "T1"))
    assert d.f.read(out/"T0.json")["excluded"] == []
    assert "mlm1" in d.f.read(out/"T1_smoke.json")["REGRESSION_FAIL"]
    assert not (out/"STATUS_T1").exists()
    assert d.main() == 0
    assert d.f.read(out/"T1_smoke.json")["usage"][0]["reused"]
