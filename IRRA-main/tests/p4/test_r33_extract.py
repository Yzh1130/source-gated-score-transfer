import csv
import json
import numpy as np
import pytest
from tools.p4.r33 import extract, rankings as rank, paths as p, tables as tab, refit


def test_vendor():
    expected = {"ir10.py":"8b061f096153cc9fa41767b4482bdb107b1021184b7768780db646c2546f4931",
                "r17x_readout.py":"421cae2bcd9303470dba01cfa9f9cbfe3972fc0c4271b14c9a693397a38f5132",
                "b8_recompute2.py":"e0c5b79bcd2bfcad4c285bc9dc0fae86dabff483d494b8a3c83cf566c434535c",
                "r18_diag_read.py":"0905b60a68caa481accbc6553cdf47ba027c10358381e9849e140ab491bbc413"}
    assert {f.name:p.f.sha(f) for f in p.VENDOR.glob("*.py")} == expected


def test_eligibility():
    ids = np.array([10,10,20,30,40,50])
    q = np.array([10,10,20,30,40,50])
    known = {1:np.array([0,1,0,1,-1,0])}
    hits = np.array([[1,0,0,0,0,0],[0,1,0,1,0,0],[1,1,0,1,0,0]],bool)
    row = rank.eligible_stats(ids,0,known,[(1,(q,hits))])
    assert row["eligible"]==3 and row["unknown"]==1
    assert row["QE-DBA"][0]==pytest.approx(100/3)
    assert row["QE+Const"][0]==pytest.approx(200/3)
    assert row["QE+M - QE-DBA"]["up"]==2
    assert row == rank.eligible_stats(ids,0,known,[(1,(q,hits))])


def test_top_ten_and_ties():
    ids = np.array([1,1,2,2,3,4,5,6,7,8,9,10])
    av = np.array([1,0,0,1,0,0,0,0,0,0,0,0])
    def record(seq):
        top = np.array(seq)[None,:]
        pos = ids[top]==1
        return dict(top10=top,top10_pos=pos,top10_av=av[top],qid=np.array([1]),q=np.array([42]),
                    R5=pos[:,:5].any(1))
    miss = record([2,4,5,6,7,0,1,3,8,9])
    good = record([0,2,4,5,6,7,1,3,8,9])
    loss = record([2,3,4,5,6,7,0,1,8,9])
    assert rank.case_masks(miss,good,ids)[0][0]
    assert rank.case_masks(good,loss,ids)[1][0]
    st,_ = rank.x7.pair_stats(good,loss,ids[good["top10"]],ids[loss["top10"]])
    assert st["cat_a1"].sum()==st["loss"].sum()==1
    # Saved order breaks ties. A later full item does not qualify.
    reverse = record([3,2,4,5,6,7,0,1,8,9])
    assert not rank.case_masks(good,reverse,ids)[1][0]
    av[1] = 1
    only = record([0,2,4,5,6,7,1,3,8,9])
    assert not rank.case_masks(miss,only,ids)[0][0]
    assert rank.case_masks(only,only,ids)[2][0]
    with pytest.raises(ValueError):
        rank.case_masks(only,record([1,2,3]),ids)


def test_series(tmp_path):
    names = [f"{prefix}{i}" for prefix,n in zip(tab.CURVES,(11,8,11)) for i in range(n)]
    for s,t in p.UNITS:
        for sub,methods in (("T1/mlm1",tab.WORK),("T1b/curve",names)):
            folder = tmp_path/sub/"rgbt"/f"s{s}_f{t}"
            folder.mkdir(parents=True)
            with (folder/f"r12_r19_s{s}_f{t}_cells.csv").open("w",newline="") as fp:
                w = csv.writer(fp)
                w.writerow("split evalset mixture aseed method mAP R10".split())
                for mx in set(tab.A)|set(tab.CORR):
                    for a in tab.ASSIGN_SEEDS:
                        for i,method in enumerate(["QE-DBA",*methods]):
                            w.writerow([t,"test",mx,a,method,42+i*(s-100),75-i])
    series = tab.plot(tmp_path,"rgbt")
    for i,name in enumerate(names,1):
        assert series[name]["mAP"] == tab.stats([i,2*i,3*i])
        assert series[name]["R10"]["mean"] == -i
    for key,c in tab.CORR.items():
        assert series[key]["c"]==c and series[key]["mAP"]["mean"]==2
    assert series["A-2f-ctxn"]["mAP"]["mean"]==4
    (tmp_path/"DIGEST31_A.txt").write_text("rgbt mlm1 title\nA QE+M - QE-DBA AP=2.00/1/3 R10=-1.00/0/0")
    b = tmp_path/"DIGEST31_B.txt"
    b.write_text("rgbt A QE+M@0 AP=2.00/1/3")
    assert len(tab.check_digest(tmp_path,"rgbt",series))==3
    b.write_text("rgbt A QE+M@0 AP=2.01/1/3")
    with pytest.raises(ValueError):
        tab.check_digest(tmp_path,"rgbt",series)


def test_only_development(tmp_path):
    from test_r17_archives import archive
    dev,test,train = p.archives(tmp_path,False,"rgbt",101)
    for path in (dev,train):
        path.parent.mkdir(parents=True)
    np.savez(dev,**archive(1,100))
    np.savez(train,f_ir=np.random.default_rng(3).normal(size=(36,16)),raw_pids=np.repeat(np.arange(300,312),3))
    row = refit.fit(tmp_path,False,"rgbt",101,7001)
    assert not test.exists() and "--test_npz" not in row["argv"]
    assert len(row["gate_main"]["coef"][0])==4 and "QE+Const" in row["chosen"]
    folder = tmp_path/"p4_r31_out/T1/mlm1/rgbt/s101_f7001"
    folder.mkdir(parents=True)
    sel = folder/"r12_r19_s101_f7001_selection.json"
    sel.write_text(json.dumps(row["selection"]))
    rec = dict(inputs={x.name:p.f.sha(x) for x in (dev,train)},args=dict(const_grid=row["grid"],**row["settings"]))
    (folder/"r12_r19_s101_f7001_run_record.json").write_text(json.dumps(rec))
    log = dict(ka_fitted=row["kappa"]["ka_fitted"],ka_used=row["kappa"]["ka"],chosen=row["chosen"])
    (folder/"r17_r19_s101_f7001_r17log.json").write_text(json.dumps(dict(const_grid=row["grid"],r17log=[log])))
    stdout = folder/"driver.log"
    k = row["kappa"]
    line = f"done  kappa_a={k['ka']} kb={k['kb']} kc={k['kc']}  chosen={row['chosen']}  1s"
    stdout.write_text(line)
    matched = refit.compare(tmp_path,"rgbt",101,7001,row)
    assert {"stdout.ka","stdout.kb","stdout.kc","args.grid_preset","ka_used"} <= set(matched)
    stdout.write_text(line.replace("kb=","kb=9"))
    with pytest.raises(ValueError,match="stdout.kb"):
        refit.compare(tmp_path,"rgbt",101,7001,row)
    stdout.write_text(line)
    sel.write_text("[]")
    with pytest.raises(ValueError,match="selection"):
        refit.compare(tmp_path,"rgbt",101,7001,row)


def test_check_before_readout(tmp_path,monkeypatch):
    monkeypatch.setattr(rank,"cases",lambda root,old:dict(a=dict(count=6),b=dict(count=58),c=dict(count=54))
                        if old else pytest.fail("should not read MLM1"))
    with pytest.raises(extract.RebuildError,match="actual=6"):
        extract.execute("X4",tmp_path,tmp_path/"p4_r33_out/X4")


def test_diagnostics_events_training(tmp_path):
    for i,sub in enumerate(p.DIAG):
        tag = "c" if sub.endswith("const") else "x" if sub.endswith("xcam") else "t_constrained"
        for s,t in p.UNITS:
            folder = p.unit(tmp_path/sub,s,t)
            folder.mkdir(parents=True)
            (folder/"degenerate_fits.json").write_text('{"events":[{"head":"anyh"}]}')
            with (folder/f"r12_{tag}_s{s}_f{t}_diag_cells.csv").open("w",newline="") as fp:
                writer = csv.writer(fp)
                writer.writerow("evalset method mixture n_ironly frac_src coverage wrong_mass cover50 leak auc".split())
                for method in ("QE+M","QE+Const","QE+NoGate","QE+M-xcam"):
                    writer.writerow(["test",method,"M4",10,.5,.4,.2,.75,.1,.8])
                    writer.writerow(["test",method,"M4id",10,0,None,.2,None,.2,None])
    assert extract.historical("X5",tmp_path,None)["rgbnt_subset"]["102"]["anyh"]==6
    data = tab.diagnostics(tmp_path)
    for ds in p.SETS:
        row = data[ds]["QE+M"]
        assert row["M4"]["mean"]["r_src"]==pytest.approx(.7)
        assert row["M4"]["mean_2dp"]["wrong_src"]=="0.30"
        assert extract.clean(row)["M4id"]["mean"]["r_src"] is None
    health = p.logs(tmp_path,101)[0]
    health.parent.mkdir(parents=True)
    health.write_text('{"epochs":60,"steps":500,"last_dev_metrics":{"R1":22}}')
    history = tab.training(tmp_path)
    assert history["101"]["steps"]==500 and history["102"]["status"]=="未找到"


def test_saved_ranks_and_annotations(tmp_path,monkeypatch):
    base = tmp_path/"p4_r31_out/T2/p4_r17_out/const/s101_f7001"
    base.mkdir(parents=True)
    dev, test, _ = p.archives(tmp_path,False,"rgbt",101)
    gallery = np.array([1,1,2,2,3,4,5,6,7,8,9,10])
    for file,ids in ((dev,np.array([90])),(test,gallery)):
        file.parent.mkdir(parents=True)
        np.savez(file,**{"clean/img_pids":ids,"clean/txt_pids":ids,"clean/query_raw_pids":ids})
    rec = dict(args=dict(feats=str(dev.parent),base=dev.stem,test_npz=str(test)),
               inputs={x.name:p.f.sha(x) for x in (dev,test)})
    (base/"r12_c_s101_f7001_run_record.json").write_text(json.dumps(rec))
    anno = tmp_path/"Caption.json"
    anno.write_text(json.dumps([dict(split="test",id=int(x),file_path=f"RGB/{i}.png",captions=[f"query {i}"])
                                for i,x in enumerate(gallery)]))
    manifest = tmp_path/"p4_r19_out/checks/data_rgbt.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps(dict(annotation_path=str(anno),annotation_sha256=p.f.sha(anno),data_dir=str(tmp_path))))
    records = {}
    for mx in ("M4","M4id"):
        for method in rank.METHODS:
            seq = [3,5,6,7,8,1,2,4,9,10] if method=="QE-DBA" else [1,3,5,6,7,8,2,4,9,10]
            top = np.tile(seq,(len(gallery),1))
            pos = gallery[top-1]==gallery[:,None]
            records[7001,"test",mx,7031,method] = dict(q=np.arange(1,len(gallery)+1),qid=gallery,
                R5=pos[:,:5].any(1),top10=top,top10_pos=pos,top10_av=(top==1).astype(int))
    import pickle
    (base/"r17_c_s101_f7001_perq_ext.pkl").write_bytes(pickle.dumps(dict(meta=dict(n_dev_q=1),records=records)))
    picks = rank.cases(tmp_path,False)["a"]
    assert picks["count"]==2 and picks["examples"][0]["text"]=="query 0"
    assert picks["examples"][0]["QE+M"][0]["thermal"]=="T/0.png"
    monkeypatch.setattr(rank,"A",("M4",))
    monkeypatch.setattr(rank,"B",("M4id",))
    monkeypatch.setattr(rank,"ASSIGN_SEEDS",(7031,))
    monkeypatch.setattr(p,"UNITS",[(101,7001)])
    monkeypatch.setattr(p,"SEEDS",(101,))
    rates = rank.ir10(tmp_path,False,0)
    for group in rates.values():
        # Only identity 1 has an observed IR-only image. Both queries hit under all three methods.
        assert group["101"]["eligible"]==2 and group["101"]["pairs"]==12
        assert all(group["101"][m][0]==100 for m in rank.METHODS)
        assert group["101"]["QE+M - QE-DBA"]["points"]==[0,0,0]
