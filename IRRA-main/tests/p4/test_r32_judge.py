import json
import numpy as np
from tools.p4.r32 import judge32 as j


def test_conditional():
    class Data:
        q = np.arange(3)
        units = {}
        bd = {}
    for fit in j.base.FITS:
        rows = Data.units[fit] = {}
        for a in j.base.ASSIGN_SEEDS:
            rows["BD10", a, "QE+M"] = dict(AP=[2, a-7030, 4], positive_rgb_only=[False, a==7031, True])
            Data.bd[fit,"test","BD10",a] = rows["BD10", a, "QE+M"]
            rows["BD10", a, "QE-DBA"] = dict(AP=[1, 0, 2])
    np.testing.assert_allclose(j.conditional(Data, "BD10", "AP"), [np.nan, 1, 2])
    assert j.band(np.array([np.nan]), np.array([1]))["n"] == 0


def test_full(tmp_path, monkeypatch):
    import csv
    import pickle
    for seed in j.base.SEEDS:
        for fit in j.base.FITS:
            folder = tmp_path/f"E/rgbt/s{seed}_f{fit}"
            folder.mkdir(parents=True)
            (folder/"r12_x_selection.json").write_text(json.dumps([dict(method=m, chosen="(50,0,.1)") for m in j.NEW]))
            (folder/"r12_x_diag_cells.csv").write_text("evalset,method\n")
            rec = {}
            with (folder/"r12_x_cells.csv").open("w", newline="") as file:
                w = csv.writer(file)
                w.writerow("evalset split fold mixture aseed method mAP R1 R5 R10 mINP".split())
                for mx in (*j.base.A, *j.base.B, *j.b.MIX):
                    for a in j.base.ASSIGN_SEEDS:
                        for name in j.METHODS:
                            v = seed-100 if name=="QE+M" else 1
                            w.writerow(["test",fit,0,mx,a,name,v,0,0,0,0])
                            rec[fit,"test",mx,a,name] = dict(q=np.arange(6), qid=np.repeat(np.arange(3), 2),
                                AP=np.full(6,v), unchanged=True, positive_rgb_only=np.arange(6)<4,
                                **{k:np.zeros(6) for k in j.base.METRICS[1:]})
            with (folder/"r17_x_perq_ext.pkl").open("wb") as file:
                pickle.dump(dict(records=rec, meta=dict(bd={k[:4]: v for k,v in rec.items() if k[-1]=="QE+M"})), file)
    r = j.summarize(tmp_path/"E/rgbt")
    assert r["absolute"]["A QE+M"]["mAP"]["std_ddof1"] == 1
    assert r["pairs"]["BD10 positive_rgb_only QE+M - QE-DBA"]["mAP"]["mean"]["n"] == 4
    assert r["pairs"]["B QE+M-k50 - QE+M"]["mAP"]["mean"]["mean"] == -1
    monkeypatch.setattr(j, "summarize", lambda _: r)
    j.old.save(tmp_path/"TM.json", {"1000":{"gate":dict(median_ms=1,peak_alloc_bytes=20)}})
    j.write(tmp_path)
    assert len((tmp_path/"DIGEST32.txt").read_text(encoding="utf-8").splitlines()) < 250
    for line in (tmp_path/"EXACT32.jsonl").read_text(encoding="utf-8").splitlines():
        assert line.startswith("R18J ") and set(json.loads(line[5:])) == {"src","set","seed","key","v"}
