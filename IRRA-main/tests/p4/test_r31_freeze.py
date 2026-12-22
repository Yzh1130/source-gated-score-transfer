import json
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.p4.r31 import freeze as f, replay


def test_lock(tmp_path, monkeypatch):
    folder = tmp_path.resolve()
    with pytest.raises(FileNotFoundError):
        f.locked(folder)
    method = folder / "method.py"
    method.write_bytes(b"a")
    monkeypatch.setattr(f, "methods", lambda: {str(method): f.sha(method)})
    data = dict(inputs={}, methods=f.methods())
    identity = f.publish(folder, data)
    assert f.locked(folder) == data
    method.write_bytes(b"b")
    with pytest.raises(ValueError):
        f.locked(folder)
    method.write_bytes(b"a")
    f.mark_open(folder)
    assert f.read(folder/".sealed_opened")["sha256"] == identity
    method.write_bytes(b"c")
    with pytest.raises(ValueError):
        f.publish(folder, dict(inputs={}, methods=f.methods()))
    with pytest.raises(ValueError):
        f.locked(folder)


def test_perimeter(tmp_path):
    folder = tmp_path.resolve()
    data = dict(inputs={}, methods=f.methods())
    f.publish(folder, data)
    with patch.object(f, "perimeter", return_value={"digest.py": "changed"}):
        assert f.locked(folder) == data


def test_b1(tmp_path):
    file = tmp_path / "test_b1_rgbt_R1_s101.npz"
    for op in (f.read, f.fact, f.sha, f.allowed):
        with pytest.raises(ValueError, match="B1"):
            op(file)
    with pytest.raises(ValueError):
        f.sources(["--test_npz", str(file)])


def test_seal(tmp_path):
    src = tmp_path / "test_vitl_rgbt_s101.npz"
    src.write_bytes(b"opaque")
    data = {str(src): f.fact(src)}
    row = dict(data[str(src)], path=str(src), exit_code=0, checkpoint_sha256=f.sha(src), config_sha256=f.sha(src))
    f.check_seal(row, src, data, src, src)
    row["sha256"] = "d"*64
    with pytest.raises(ValueError):
        f.check_seal(row, src, data, src, src)


def mock_tree(root):
    out = root / "p4_r31_out"
    out.mkdir()
    plan = replay.plans(root, out)
    for row in plan["main"] + plan["history"] + plan["replay"] + plan["checks"]:
        for p in f.sources(row["argv"]):
            if not p.is_relative_to(out):
                p.parent.mkdir(exist_ok=True, parents=True)
                p.write_bytes(b"opaque")
        if row in plan["history"]:
            folder = Path(row["path"])
            folder.mkdir(parents=True, exist_ok=True)
            (folder/"r12_mock_cells.csv").write_bytes(b"csv")
    units = {}
    for s in replay.old.SEEDS:
        for p in (Path(replay.cfg(root, "s1", "rgbt", s, 7001)["checkpoint"]),
                  root/f"p4_r18_out/exports/r201_test_s{s}/item_meta.json"):
            p.parent.mkdir(exist_ok=True, parents=True)
            p.write_bytes(b"opaque")
        for ds in replay.DATA:
            for enc in set(replay.ENCODERS[ds]) & {"dcalignf", "vitl"}:
                c = replay.cfg(root, enc, ds, s, 7001)
                path = Path(c["test"])
                run = root / f"p4_r29_out/train/{enc}_{ds}_s{s}/run"
                run.mkdir(parents=True)
                ck, cfg = run/"last.pth", run/"configs.yaml"
                ck.write_bytes(b"weight")
                cfg.write_bytes(b"cfg")
                replay.old.save(c["seal"], {str(p): f.fact(p) for p in (ck, cfg)})
                units[path.stem] = dict(f.fact(path), path=str(path), exit_code=0,
                                        checkpoint_sha256=f.sha(ck), config_sha256=f.sha(cfg))
    replay.old.save(root/"p4_r30_out/sealed_test/manifest.json", dict(units=units))
    return out


def test_fz_inventory(tmp_path):
    root = tmp_path.resolve()
    out = mock_tree(root)
    with patch("numpy.load", side_effect=AssertionError("early array access")):
        data = f.proposal(root, "commit")
        assert data["route"] == "fallback_A" and data["method_changed"] is False
        assert not data["unavailable"]
        assert f.publish(out, data) == f.sha(out/"freeze.json")
        f.locked(out, verify_inputs=True)
        assert not (out/".sealed_opened").exists()
        src = Path(replay.cfg(root, "vitl", "rgbt", 101, 7001)["test"])
        src.write_bytes(b"changed")
        with pytest.raises(ValueError, match="seal"):
            f.proposal(root, "commit")
