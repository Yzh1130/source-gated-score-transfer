"""Synthetic stage, integrity and isolation checks."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

import pytest

from tools.p4.r30 import driver as d


def test_seal(tmp_path):
    weight, config = tmp_path / "last.pth", tmp_path / "configs.yaml"
    weight.write_bytes(b"weight")
    config.write_bytes(b"config")
    seal = tmp_path / "seal.json"
    d.shared.save(seal, d.shared.files_of([weight, config]))
    d.verify_seal(seal, weight, config)
    for p in (weight, config):
        old = p.read_bytes()
        p.write_bytes(b"x"*len(old))
        with pytest.raises(ValueError):
            d.verify_seal(seal, weight, config)
        p.write_bytes(old)


def test_units_and_collapsed(tmp_path):
    assert [k for k, *_ in d.jobs()] == ["xt0"]*2 + ["dcalignf"]*3 + ["vitl"]*6 + ["b1"]*12
    assert len(d.PROTECTED) == 10
    assert not {"p4_r28_out", "p4_r29_out"}.intersection(d.PROTECTED)
    record = tmp_path / "run_record.json"
    d.shared.save(record, dict(dataset="rgbt", recipe="R1", seed=101, epochs=60, status="collapsed"))
    assert not d.training_status(tmp_path, "rgbt", "R1", 101)
    job = dict(unit="test_b1_rgbt_R1_s101", kind="collapsed", files={"record": str(record)},
               hashes={"record": d.shared.sha256(record)})
    row = d.unit(tmp_path, job, {}, "hash", execute=lambda *_: pytest.fail("unexpected export"))
    assert row["status"] == "collapsed" and "path" not in row
    record.write_text("changed")
    with pytest.raises(ValueError):
        d.verify_inputs(job)


def test_isolation(tmp_path):
    out = d.sealed(tmp_path)
    for name in ("bad", "../test_other", "test_../other", "test_a/b"):
        with pytest.raises(ValueError):
            d.target_for(out, name)
    for path in (tmp_path / "test_file.npz", out / "features.npz", out / "../test_escape.npz"):
        with pytest.raises(ValueError):
            d.check_target(out, path)
    target = d.target_for(out, "test_vitl_rgbt_s101")
    for old in (d.b1, d.stage1):
        with pytest.raises(ValueError):
            old.validate_command([], [target])


def test_receipts_and_reuse(tmp_path, monkeypatch, capsys):
    out = d.sealed(tmp_path)
    out.mkdir(parents=True)
    name = "test_tiny"
    path = d.target_for(out, name)
    fake = "private_field=918.734"
    job = dict(unit=name, kind="vitl", dataset="rgbt", files={}, hashes={"checkpoint": "a"*64, "config": "b"*64})
    monkeypatch.setattr(d, "gallery_digest", lambda _: "c"*64)
    plan = dict(git_commit="hash", units=[job])
    d.shared.save(out.parent / "checks/pre.json", plan)
    d.shared.save(out.parent / "STATUS_PRE", dict(exit_code=0, sha256=d.digest(plan)))
    monkeypatch.setattr(d, "guard", lambda *_: None)

    def child(cmd, **kwargs):
        assert kwargs["stderr"] == subprocess.DEVNULL
        (path.parent / "metrics.tsv").write_text(fake)
        path.write_bytes(b"synthetic")
        return subprocess.CompletedProcess(cmd, 0, stdout=(fake + '\n{"count": 24}\n').encode())

    with patch.object(d.subprocess, "run", side_effect=child) as run:
        d.xt(tmp_path, out.parent, "hash", 0)
        with patch.object(d, "fingerprint", side_effect=AssertionError("sealed bytes read")):
            d.xt(tmp_path, out.parent, "hash", 0)
        assert run.call_count == 1
        path.write_bytes(b"changed")
        d.xt(tmp_path, out.parent, "hash", 0)
        assert run.call_count == 2
    d.status(out.parent)
    manifest = (out / "manifest.json").read_text()
    logged = capsys.readouterr().out
    assert fake not in logged + manifest and "metrics.tsv" not in manifest
    assert all(set(json.loads(line)) == {"unit", "count", "exit_code", "sha256"} for line in logged.splitlines())
    assert len(list((out / "_stale").iterdir())) == 1
    assert json.loads(manifest)["units"][name]["sha256"] == d.shared.sha256(path)


def test_xt_gallery_digest(tmp_path):
    annotation = tmp_path / "anno.json"
    job = {"files": {"annotation": str(annotation)}}
    rows = [dict(split="test", file_path=k) for k in ["b.png", "a.png"]]
    rows.append(dict(split="train", file_path="absent.png"))
    d.shared.save(annotation, rows)
    for folder in ("RGB", "T"):
        (tmp_path / folder).mkdir()
        for name in ("b.png", "a.png"):
            (tmp_path / folder / name).write_bytes(name.encode())
    first = d.gallery_digest(job)
    d.shared.save(annotation, rows[::-1])
    assert first != d.gallery_digest(job)
    d.shared.save(annotation, rows)
    (tmp_path / "T/b.png").write_bytes(b"new")
    assert first != d.gallery_digest(job)


def test_launcher_outside_repo(tmp_path):
    bash = "C:/Program Files/Git/bin/bash.exe" if os.name == "nt" else shutil.which("bash")
    launcher = Path(d.__file__).with_name("p4_r30.sh")
    env = dict(os.environ, STAGE="STATUS", SKIP_CONDA="1", PYTHON=Path(sys.executable).as_posix(),
               P4_ROOT=tmp_path.as_posix(), P4_REPO="invalid", PYTHONPATH="")
    process = subprocess.run([bash, launcher.as_posix()], env=env, cwd=tmp_path, capture_output=True)
    assert process.returncode == 0, process.stderr
    assert b'"XT"' in process.stdout and not (tmp_path / "p4_r30_out").exists()


def test_background(tmp_path):
    folder = tmp_path / "a/b/c/d"
    folder.mkdir(parents=True)
    script = folder / "fake.py"
    script.write_text(f"""import sys, time
from pathlib import Path
sys.path.insert(0, {str(d.CODE)!r})
from tools.p4.r30 import driver
driver.__file__ = __file__
def fake():
    time.sleep(2)
    return 0
raise SystemExit(driver.dispatch(Path({str(tmp_path)!r}), "XT", fake))
""", encoding="utf-8")
    (folder / "p4_r30.sh").write_text('exec "$PYTHON" -B "' + str(script) + '"\n', newline="\n")
    env = dict(os.environ, R30_DETACH="1")
    subprocess.run([sys.executable, "-B", script], env=env, check=True)
    pid, log = tmp_path / "logs/XT.pid", tmp_path / "logs/XT.log"
    assert d.process.is_live(d.process.read_pid(pid))
    d.status(tmp_path)
    for _ in range(300):
        if not pid.exists():
            break
        time.sleep(.1)
    assert not pid.exists() and log.read_text().strip().endswith("EXIT 0")


def test_inventory_and_preflight(tmp_path, monkeypatch):
    from model.clip_model import _MODELS
    root = tmp_path.resolve()
    save = d.shared.save
    for name in d.PROTECTED:
        (root / name).mkdir()
    clip = root / "local.pt"
    clip.write_bytes(b"synthetic")
    for model in ("ViT-B/16", "ViT-L/14"):
        monkeypatch.setitem(_MODELS, model, "local/" + d.shared.sha256(clip) + "/local.pt")
    monkeypatch.setattr(d.stage1, "weights", lambda *_: clip)
    monkeypatch.setenv("RGBT_ROOT_DIR", str(root))

    def produce(folder):
        save(folder / "driver_run_record.json",
             dict(status="complete", outputs=d.shared.Runner.output_hashes(folder)))

    def make_run(run, kind, ds, seed):
        cfg = dict(root_dir=str(root), dev_split_file=str(d.b1.split_file(d.CODE, ds)),
                   pretrain_choice="ViT-L/14" if kind == "vitl" else "ViT-B/16",
                   train_seed=seed, dataset_name=d.DATASETS[ds])
        if kind == "dcalignf":
            cfg["stage_two"] = {}
        save(run / "configs.yaml", cfg)
        (run / "last.pth").write_bytes(b"weight")

    for ds, dataset in d.DATASETS.items():
        data = root / ("RGBNT201" if ds == "rgbnt" else "RGBT-PEDES")
        (data / "T").mkdir(parents=True)
        (data / "RGB").mkdir()
        save(data / ("captionform0_8B.json" if ds == "rgbnt" else "Caption.json"), [])
        name = "base_mlm1_rgbnt_s101" if ds == "rgbnt" else "base_mlm1_s101"
        folder = root / f"p4_r19_out/mlm1/runs/{ds}_s101"
        make_run(folder / dataset / ("date_" + name), "mlm1", ds, 101)
        produce(folder)
        for seed in (101, 102, 103):
            archive = d.archive_path(root, ds, seed)
            archive.parent.mkdir(parents=True)
            archive.write_bytes(b"opaque")
            produce(archive.parent)
    for kind, ds, seed, recipe in d.jobs():
        if kind == "xt0":
            continue
        if kind == "b1":
            run = root / "p4_r28_out/t" / d.b1.label(ds, recipe, seed)
            collapsed = (ds, recipe, seed) == ("rgbnt", "R1", 101)
            save(run / "run_record.json", dict(dataset=ds, recipe=recipe, seed=seed, epochs=60,
                 status="collapsed" if collapsed else "complete"))
            if not collapsed:
                (run / "last.pth").write_bytes(b"b1")
            produce(run)
        else:
            label = f"{kind}_{ds}_s{seed}"
            folder = root / "p4_r29_out/train" / label
            run = folder / "run"
            make_run(run, kind, ds, seed)
            if kind == "vitl":
                save(folder / "training.json", dict(seed=seed, epochs=60, run=str(run)))
            save(root / "p4_r29_out/sealed" / (label + ".json"),
                 d.shared.files_of([run / "configs.yaml", run / "last.pth"]))

    original = Path.open

    def deny_archives(path, *args, **kw):
        assert path.suffix != ".npz", path
        return original(path, *args, **kw)

    with patch.object(Path, "open", deny_archives):
        plan = d.inventory(root)
        d.guard(root, root / "checks")
    assert len(plan["units"]) == 23
    assert [j["unit"] for j in plan["units"] if j["kind"] == "collapsed"] == ["test_b1_rgbnt_R1_s101"]
    for job in plan["units"]:
        d.verify_inputs(job)
    record = Path(plan["units"][-1]["files"]["record"])
    original_record = record.read_bytes()
    save(record, dict(d.read(record), status="collapsed"))
    with pytest.raises(ValueError):
        d.inventory(root)
    record.write_bytes(original_record)
    (root / "p4_r28_out/ongoing").touch()
    d.guard(root, root / "checks")
    (root / "p4_r27_out/change").touch()
    with pytest.raises(ValueError):
        d.guard(root, root / "checks")
    Path(plan["units"][2]["files"]["checkpoint"]).write_bytes(b"tamper")
    with pytest.raises(ValueError):
        d.inventory(root)
