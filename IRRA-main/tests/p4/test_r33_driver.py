import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import pytest
from tools.p4.r33 import driver as d

p = d.p


def test_guard(tmp_path):
    for file in ("p4_r30_out/sealed_test/x", "test_b1_file.npz", "p4_r32_out/a"):
        with pytest.raises(ValueError):
            p.safe(tmp_path/file)
    for i in range(13,33):
        with pytest.raises(ValueError):
            p.target(tmp_path,tmp_path/f"p4_r{i}_out/file")
        base = tmp_path/f"p4_r{i}_out"
        with pytest.raises(ValueError):
            p.target(base,base/"p4_r33_out/file")
    assert p.target(tmp_path,tmp_path/"p4_r33_out/out")


def test_symlinks(tmp_path):
    for name in ("sealed_test","test_b1_abc"):
        bad = tmp_path/name
        bad.mkdir()
        link = tmp_path/(name.replace("_","")+"link")
        try:
            link.symlink_to(bad,target_is_directory=True)
        except OSError:
            pytest.skip("Symbolic links unavailable")
        with pytest.raises(ValueError):
            p.safe(link/"ok")


def test_cgroup_and_timeout(tmp_path,monkeypatch):
    (tmp_path/"memory.max").write_text(str(90*d.GB))
    (tmp_path/"memory.current").write_text(str(80*d.GB))
    assert d.available(tmp_path)==10*d.GB
    v1 = tmp_path/"v1/memory"
    v1.mkdir(parents=True)
    (v1/"memory.limit_in_bytes").write_text(str(90*d.GB))
    (v1/"memory.usage_in_bytes").write_text(str(60*d.GB))
    assert d.available(v1.parent)==30*d.GB
    waits = []
    monkeypatch.setattr(d,"check_idle",lambda:None)
    monkeypatch.setattr(d,"available",lambda:10*d.GB)
    monkeypatch.setattr(d.time,"sleep",waits.append)
    with pytest.raises(TimeoutError):
        d.wait_memory()
    assert waits==[60]*120


def test_pre(tmp_path,monkeypatch):
    proc = d.check_idle
    monkeypatch.setattr(d,"check_idle",lambda:proc(["python tools/p4/r31/driver.py"]))
    with pytest.raises(RuntimeError,match="R31 driver"):
        d.ready(tmp_path,0)
    monkeypatch.setattr(d,"check_idle",lambda:proc(["python tools/p4/r32/driver.py"]))
    with pytest.raises(ValueError,match="incomplete"):
        d.ready(tmp_path,0)
    folder = tmp_path/"p4_r31_out"
    folder.mkdir()
    for label in ("PRE","FZ","T0","T1","T1b","T2","J"):
        (folder/("STATUS_"+label)).write_text('{"status":"COMPLETE"}')
    (folder/"DIGEST31_A.txt").write_text("test")
    monkeypatch.setattr(d,"available",lambda:11*d.GB)
    with pytest.raises(RuntimeError,match="memory"):
        d.ready(tmp_path,0)
    monkeypatch.setattr(d,"available",lambda:12*d.GB)
    with pytest.raises(RuntimeError,match="disk"):
        d.ready(tmp_path,10**9)
    assert d.ready(tmp_path,0)
    (folder/"T2_progress.json").write_text('{"R18":{"status":"FAILED"}}')
    with pytest.raises(ValueError,match="progress"):
        d.ready(tmp_path,0)


def test_resume_and_j(tmp_path,monkeypatch):
    monkeypatch.setattr(d,"check_idle",lambda:None)
    monkeypatch.setattr(d,"available",lambda:20*d.GB)
    inputs = {k:k for k in p.ITEMS}
    monkeypatch.setattr(p,"inventory",lambda root,item:dict(hash=inputs[item]))
    calls = []
    def run(item,root,work):
        calls.append(item)
        if item=="X1":
            raise d.extract.RebuildError("actual differs")
        if item!="X6":
            raise ValueError("unavailable")
        return dict(mlm1={"101":dict(epochs=60)})
    monkeypatch.setattr(d.extract,"execute",run)
    first = d.run_all(tmp_path,0)
    assert first["X1"]["status"]=="REBUILD_FAIL" and first["X6"]["status"]=="COMPLETE"
    assert d.run_all(tmp_path,0)["X6"]["reused"] and calls.count("X6")==1
    inputs["X6"]="changed"
    assert not d.run_all(tmp_path,0)["X6"]["reused"]
    out = tmp_path/"p4_r33_out"
    assert list((out/"_stale").glob("X6_*"))
    d.summarize(tmp_path)
    assert len((out/"DIGEST33.txt").read_text(encoding="utf-8").splitlines()) <= 300
    lines = (out/"EXACT33.jsonl").read_text(encoding="utf-8").splitlines()
    for line in lines:
        assert line.startswith("R18J ") and set(json.loads(line[5:]))=={"src","set","seed","key","v"}
    assert d.extract.tab.rounded(1.005)=="1.01"


def test_launch(tmp_path):
    bash = "C:/Program Files/Git/bin/bash.exe" if os.name=="nt" else shutil.which("bash")
    env = dict(os.environ,SKIP_CONDA="1",PYTHON=Path(sys.executable).as_posix(),STAGE="STATUS",
               P4_ROOT=tmp_path.as_posix(),PYTHONPATH="")
    result = subprocess.run([bash,(p.HERE/"p4_r33.sh").as_posix()],cwd=tmp_path,env=env,
                            text=True,capture_output=True,timeout=100)
    assert result.returncode==0 and "X8" in result.stdout, result.stderr
    assert not (tmp_path/"p4_r33_out").exists()
