import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from tools.p4.r29 import driver as d
from tools.p4.r29.s1a_judge import decision


def test_require(tmp_path):
    for stage, deps in d.DEPS.items():
        with pytest.raises(ValueError):
            d.require(tmp_path, stage)
        for dep in deps:
            (tmp_path / ("STATUS_" + dep)).write_text("COMPLETE")
        d.require(tmp_path, stage)
        for dep in deps:
            (tmp_path / ("STATUS_" + dep)).unlink()
    assert d.DEPS["TL"] == d.DEPS["TD"] == ["PRE"]
    assert d.DEPS["G"] == ["XL", "XD"] and d.DEPS["J"] == ["G", "E"]


def test_inputs_and_plan(tmp_path):
    assert len(d.PROTECTED) == 10
    assert d.jobs("vitl", True) == d.jobs("dcalignf", True) == [("rgbt", 101)]
    assert len(d.jobs("vitl")) == 6 and len(d.jobs("dcalignf")) == 3
    for cmd in (["--split", "test"], ["--split=test"], ["--test_npz", "a"], ["rgbt_test_s101.npz"]):
        with pytest.raises(ValueError):
            d.validate_command(cmd)
    for enc in ("vitl", "dcalignf"):
        unit, = d.plan(SimpleNamespace(out=tmp_path, code=d.CODE, smoke=True), enc)
        cmd, = unit.commands
        assert ("--fused_complete" in cmd) == (enc == "dcalignf")
        assert "--b2a" not in cmd and "--frontend_grid_s0" not in cmd
        assert unit.parameters["mixes"] == ["M4", "M4id"]


def test_guard_and_manifest(tmp_path):
    for name in d.PROTECTED:
        (tmp_path / name).mkdir()
    r = d.Runner(tmp_path, "H", 1, 0)
    path = r.out / "dummy"
    for text in ("first", "first", "next"):
        r.unit("dummy", path, [], [[sys.executable, "-c", f"print('{text}')"]])
    assert len(list((r.out / "_stale").iterdir())) == 1
    (tmp_path / d.PROTECTED[-1] / "change").write_text("x")
    with pytest.raises(ValueError):
        r.guard()


def test_gates():
    assert decision("vitl", [50]*3, [51]*3)["result"] == "进主表"
    assert decision("vitl", [50]*3, [50.999]*3)["result"] == "只进补充材料"
    assert decision("dcalignf", [50]*3, [49]*3)["result"] == "进主表"
    assert decision("dcalignf", [50]*3, [80]*3, False)["result"] == "DCAlign-F 不进主表"


def test_detach(tmp_path):
    folder = tmp_path / "a/b/c/d"
    folder.mkdir(parents=True)
    script = folder / "fake.py"
    script.write_text(f"""import sys, time
from pathlib import Path
sys.path.insert(0, {str(d.CODE)!r})
from tools.p4.r29 import driver
driver.__file__ = __file__
def fake():
    time.sleep(1)
    return 0
raise SystemExit(driver.dispatch(Path({str(tmp_path)!r}), "H", fake))
""", encoding="utf-8")
    (folder / "p4_r29.sh").write_text('exec "$PYTHON" -B "' + str(script) + '"\n', newline="\n")
    subprocess.run([sys.executable, "-B", script], env=dict(os.environ, R29_DETACH="1"), check=True)
    pid, log = tmp_path / "logs/H.pid", tmp_path / "logs/H.log"
    assert d.process.is_live(d.process.read_pid(pid))
    for _ in range(300):
        if not pid.exists():
            break
        time.sleep(.1)
    assert not pid.exists() and log.read_text().strip().endswith("EXIT 0")


def test_summary(tmp_path, monkeypatch):
    import numpy as np
    from tools.p4.r20.r20_judge import A, B, SeedData
    from tools.p4.r29 import s1a_judge as judge

    out = tmp_path / "p4_r29_out"
    for enc, ds in judge.PAIRS:
        for seed in d.base.SEEDS:
            label = f"{enc}_{ds}_s{seed}"
            if enc == "vitl":
                mlm = tmp_path / "p4_r19_out/mlm1"
                saved = mlm / f"runs/{ds}_s{seed}/dataset/stamp/configs.yaml"
                saved.parent.mkdir(parents=True)
                saved.touch()
                ref = mlm / f"exports/{ds}_dev_s{seed}/export/metrics.tsv"
                dest = out / "exports" / label / "export/metrics.tsv"
            else:
                ref = d.s1(tmp_path, seed) / "dev/export/metrics.tsv"
                dest = out / "exports" / label / "metrics.tsv"
                d.shared.save(out / "train" / label / "run/train_record.json", {"epochs": [{"mean_loss": 1}] * 10})
            for path, r1 in [(ref, 50), (dest, 50.999)]:
                path.parent.mkdir(parents=True)
                path.write_text(f"scenario\tR1\tmAP\nclean\t{r1}\t45\n")
    records = {}
    for mix in A + B:
        for method in ("QE+M", "QE+Const", "QEir", "QE-DBA"):
            vals = np.array([1, 1, 0, 0])
            records[2026, 0, "half", mix, 2026, method] = dict(
                q=np.arange(4), qid=[0, 0, 1, 1], AP=vals + int(method == "QE+M"),
                R1=vals, R5=vals, R10=vals, mINP=vals)
    monkeypatch.setattr(judge, "load_seed", lambda *_: (SeedData(records), None))
    judge.gates(tmp_path, out)
    judge.summary(out)
    digest = (out / "DIGEST29_S1A.txt").read_text(encoding="utf-8")
    assert digest == (out / "reports/S1A/summary.md").read_text(encoding="utf-8")
    assert digest.startswith(judge.TITLE + "\n")
    assert "50.999" in digest and "1.00 [1.00, 1.00]" in digest
