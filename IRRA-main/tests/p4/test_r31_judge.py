import json
import numpy as np
import pytest
from tools.p4.r31 import enc_judge as j, digest


@pytest.mark.parametrize("a,b,label", [
    ([1, 1.5, 2], 0, "重现"), ([1, 1, 1], -.4, "有损失"), ([-1, 1, 1], .1, "有损失"),
    ([.2, .3, .4], 0, "未观察到增益"), ([0, 1, 2], 0, "不一致")])
def test_v9(a, b, label):
    def group(mean):
        return dict(metrics={k: dict(mean=mean, lo=mean-.1, hi=mean+.1) for k in ("AP", "R1")})
    pairs = {str(101+i): {"QE+M - QE-DBA": dict(A=group(v), B=group(b)),
                          "QE+M - QE+Const": dict(A=group(.6), B=group(0))}
             for i,v in enumerate(a)}
    assert j.classify(pairs)["label"] == label
    assert j.classify(pairs)["V9-3"]
    for row in pairs.values():
        row["QE+M - QE+Const"] = dict(A=group(0), B=group(.3))
    assert j.classify(pairs)["V9-3"]
    pairs["101"]["QE+M - QE+Const"] = dict(A=group(0), B=group(0))
    assert not j.classify(pairs)["V9-3"]


def test_interval_and_exact():
    x = np.arange(12.)**2
    ids = np.repeat(np.arange(4), 3)
    assert j.interval(x, ids) == j.interval(x, ids)
    data = j.describe([1.005]*3)
    line = digest.exact("file.json", "rgbt", "mean", "mAP", data)
    assert line.startswith("R18J ")
    assert json.loads(line[5:]) == dict(src="file.json", set="rgbt", seed="mean", key="mAP", v=data)
    assert data["mean_2dp_HALF_UP"] == "1.01" and data["std_ddof1"] == 0


def test_full_table_and_digest(tmp_path):
    import csv
    import pickle
    from tools.p4.r31 import replay as r
    root = tmp_path.resolve()
    table = root/"table"
    ids = np.repeat(np.arange(4), 2)
    methods = ["B*", "QE+M", *j.COMPARATORS, "A-2f-ctxn", "QE+M@1", "QE+Const@1", "QE+EM@1"]
    for seed in j.base.SEEDS:
        for fit in j.base.FITS:
            folder = table / f"s{seed}_f{fit}"
            folder.mkdir(parents=True)
            (folder/"r12_unit_selection.json").write_text("[]")
            (folder/"r12_unit_diag_cells.csv").write_text("evalset,method\n")
            records = {}
            with (folder/"r12_unit_cells.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow("evalset split fold mixture aseed method mAP R1 R5 R10 mINP".split())
                for mx in ("M0", *j.base.A, *j.base.B):
                    for a in j.base.ASSIGN_SEEDS:
                        for name in methods:
                            if name == "A-2f-ctxn" and mx == "M0":
                                continue
                            value = 3 if name.startswith("QE+M") else 1
                            writer.writerow(["test", fit, 0, mx, a, name, value, 0, 0, 0, 0])
                            records[fit, "test", mx, a, name] = dict(q=np.arange(8), qid=ids, AP=np.full(8,value),
                                                                     **{m:np.zeros(8) for m in j.METRICS[1:]})
            with (folder/"r17_unit_perq_ext.pkl").open("wb") as stream:
                pickle.dump(dict(records=records), stream)
    main = j.aggregate(table)
    assert main["V9"]["label"] == "重现"
    assert main["absolute"]["mean"]["M0"]["A-2f-ctxn"]["mAP"]["mean"] == 1
    curve = j.aggregate(table, "curve", main)
    assert curve["frontier"]["mean"]["QE+EM@"]["S2"] == -2
    link = j.aggregate(table, "L1", main)
    r.old.save(root/"T2.json", dict(stages={}))
    r.old.save(root/"T0.json", dict(label="ok"))
    result = dict(tables={"rgbt": {"mlm1": main}}, regression={},
                  supplement={"rgbt": dict(L1=link, L2=link, curve=curve)})
    r.old.save(root/"J.json", result)
    digest.write(root, result)
    assert len((root/"DIGEST31_A.txt").read_text(encoding="utf-8").splitlines()) <= 200
    assert len((root/"DIGEST31_B.txt").read_text(encoding="utf-8").splitlines()) <= 300
    assert all(line.startswith("R18J ") for line in (root/"EXACT31.jsonl").read_text(encoding="utf-8").splitlines())
