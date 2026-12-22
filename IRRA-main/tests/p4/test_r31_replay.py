from pathlib import Path
from types import SimpleNamespace

from tools.p4.r31 import driver, parity, replay as r


def test_plans(tmp_path):
    root, out = tmp_path, tmp_path/"p4_r31_out"
    plan = r.plans(root, out)
    assert len(plan["main"]) == 72 + 54 and len(plan["checks"]) == 12
    assert len(plan["history"]) == len(plan["replay"]) == 232
    for x, y in zip(plan["history"], plan["replay"]):
        assert "test_b1_" not in str(y)
        assert x["stage"] == y["stage"] and y["encoder"] == "mlm1"
        if "--fixed_selection" in y["argv"]:
            assert "mlm1" in driver.f.option(y["argv"], "--fixed_selection")
        if x["stage"] == "R23T2":
            a, = [a for a in plan["replay"] if a["stage"]=="R19S4" and a["ds"]=="rgbt"
                  and a["seed"]==x["seed"] and a["fit"]==x["fit"]]
            assert r.redirect(y, a["path"])["argv"] == a["argv"]
    for check in plan["checks"]:
        source, = [x for x in plan["history"] if x["path"] == check["reference"]]
        assert r.redirect(check, source["path"])["argv"] == source["argv"]
    for row in plan["main"]:
        args = row["argv"]
        assert ("--fixed_selection" in args) == (row["encoder"] == "mlm2")
        assert ("--item_cams" in args) == (row["ds"] == "rgbnt")
        assert ("--fused_complete" in args) == (row["encoder"] == "dcalignf")
        assert "--cam_homophily" not in args and "--perq_ext" in args


def test_exact_history(tmp_path):
    root = tmp_path
    old = r.historic(root, root, False)
    for stage in ("R19S1", "R26"):
        for row in (x for x in old if x["stage"]==stage):
            s, fit, ds = row["seed"], row["fit"], row["ds"]
            c = r.cfg(root, "mlm2", ds, s, fit)
            path = Path(row["path"])
            if stage == "R19S1":
                expected, _ = r.old.evaluation_commands(SimpleNamespace(code=r.CODE), c, s, fit, path,
                    r.old.METHODS1, r.old.MIXES, r.old.ASSIGN_SEEDS, lam_curve=True)
            else:
                expected, _ = r.alloc.evaluation_command(c, s, fit, path, f"r26-{ds}-s{s}",
                                                         r.old.sha256(r.TRANSFER/"r26_alloc.py"))
            assert row["argv"] == list(map(str, expected))


def test_mismatch_blocks_dependency(tmp_path, monkeypatch):
    out = tmp_path/"p4_r31_out"
    out.mkdir()
    (out/"freeze.json").write_bytes(b"test")
    old = tmp_path/"old"
    now = out/"now"
    text = "evalset,mixture,aseed,method,mAP\ntest,M4,7031,B*,"
    for path in (old, now):
        path.mkdir()
        (path/"r12_unit_cells.csv").write_text(text+"10\n")
    assert not parity.regression(now, old, True)
    (now/"r12_unit_cells.csv").write_text(text+"10.01\n")
    monkeypatch.setattr(r, "DEPS", {"R15": (), "R17": ("R15",)})
    plan = dict(checks=[dict(stage="R15", path=str(now), reference=str(old), encoder="mlm2")], replay=[])
    runner = driver.Runner(tmp_path, dict(plan=plan, unavailable={}), 1, 0, False)
    monkeypatch.setattr(runner, "batch", lambda rows: None)
    result = runner.history()["stages"]
    assert result["R15"]["status"] == "FAILED" and result["R17"]["status"] == "BLOCKED"
