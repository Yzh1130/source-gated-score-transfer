"""Statistics on saved rankings only. IDs and offsets come from the recorded archives."""
import contextlib
import io
import pickle
import sys
from unittest.mock import patch
import numpy as np
from tools.p4.r19.r19_judge import extract_function, A, B, ASSIGN_SEEDS
from tools.p4.r31.replay import array_compat
from tools.p4.r33 import paths as p, tables as tab
from tools.p4.r33.vendor import r17x_readout as x7

array_compat()
IR = p.VENDOR/"ir10.py"
ratio = extract_function(IR, "ratio", {"np": np})
reveal = extract_function(IR, "reveal", {"np": np, "stop": x7.stop})
METHODS = ("QE-DBA", "QE+Const", "QE+M")


def verified(root, old, index, s, t):
    folder = p.unit(p.phases(root)[int(not old)]/p.CONSTS[index],s,t)
    rec = p.read(folder/f"r12_c_s{s}_f{t}_run_record.json")
    dev, test, _ = p.archives(root,old,p.SETS[index],s)
    args = rec["args"]
    if (p.safe(args["feats"])/(args["base"]+".npz") != dev or p.safe(args["test_npz"]) != test
            or p.safe(dev) != dev):
        raise ValueError(f"Archive mismatch {folder}")
    return folder, rec


def records(root, old, index, s, t):
    folder, rec = verified(root,old,index,s,t)
    ids, offset = x7.item_identities(rec)
    with p.safe(folder/f"r17_c_s{s}_f{t}_perq_ext.pkl").open("rb") as stream:
        data = pickle.load(stream)
    return ids, offset, data


def eligible_stats(ids, offset, known, cells):
    # Reproduce ir10's observed / unknown distinction across all seeds and fits.
    qid, flags, hits = [], [], []
    for key, (q, h) in cells:
        codes = known[key][offset:]
        raw = ids[offset:]
        eligible = np.isin(q, raw[codes == 1])
        unknown = ~eligible & np.isin(q, raw[codes < 0])
        if np.any(~np.isin(q, raw)) or np.any(h[:, ~eligible]):
            raise ValueError("Inconsistent eligibility")
        qid.append(q)
        flags.append(eligible.astype(int)-unknown)
        hits.append(h)
    q = np.concatenate(qid)
    e = np.concatenate(flags)
    h = np.concatenate(hits, axis=1)
    uq, ix = np.unique(q, return_inverse=True)
    u = len(uq)
    draws = np.random.default_rng(7).integers(0, u, (4000,u))
    w = np.stack([np.bincount(x, minlength=u) for x in draws]).astype(float)
    def count(a):
        return np.bincount(ix, weights=a.astype(float), minlength=u)
    den = count(e==1)
    if not den.sum():
        raise ValueError("No eligible pairs")
    def ci(num):
        return [100*float(x) for x in ratio(count(num),den,w)]
    result = dict(pairs=len(q), eligible=int(den.sum()), unknown=int((e < 0).sum()), identities=u)
    for name, a in zip(METHODS,h):
        result[name] = ci(a)
        result[name+"_all_pct"] = float(100*a.mean())
        result[name+"_unknown_eligible_pct"] = float(100*a.sum()/(e!=0).sum())
    for i,j in ((2,0),(1,0),(2,1)):
        result[METHODS[i]+" - "+METHODS[j]] = dict(
            points=ci(h[i].astype(int)-h[j]), up=int((h[i] & ~h[j]).sum()), down=int((~h[i] & h[j]).sum()))
    return result


def ir10(root, old, index):
    known, cells, ref = {}, {}, None
    for s,t in p.UNITS:
        ids, offset, data = records(root,old,index,s,t)
        if ref is not None and (ref[1] != offset or not np.array_equal(ref[0],ids)):
            raise ValueError("Different gallery order")
        ref = ids, offset
        rows = data["records"]
        for (_,es,m,a,_), row in rows.items():
            if es == "test" and m in A+B:
                codes = known.setdefault((m,a), np.full(len(ids), -1, np.int8))
                for field in ("top1", "top10"):
                    if field in row:
                        reveal(codes,row[field],row[field+"_av"],m)
        for m in A+B:
            for a in ASSIGN_SEEDS:
                hs = []
                for method in METHODS:
                    r = rows[t,"test",m,a,method]
                    x7.check_record(r,ids,offset,method)
                    if hs and not np.array_equal(q, r["q"]):
                        raise ValueError("Query misalignment")
                    q = r["q"]
                    hs.append(((r["top10_pos"]==1) & (r["top10_av"]==1)).any(1))
                cells[s,t,m,a] = (r["qid"], np.array(hs))
        del rows, data
    result = {}
    for group, mixes in (("A",A),("B",B)):
        values = result[group] = {}
        for s in p.SEEDS:
            subset = [((m,a),v) for (seed,t,m,a),v in cells.items() if seed == s and m in mixes]
            values[str(s)] = eligible_stats(ids,offset,known,subset)
        means = {m:tab.stats([v[m][0] for v in values.values()])["mean"] for m in METHODS}
        gain = means["QE+M"]-means["QE-DBA"]
        diff = means["QE+M"]-means["QE+Const"]
        values["mean"] = dict(means, main_minus_constant=diff, main_minus_front=gain,
                              share=diff/gain if gain else None)
        values["mean_2dp"] = {k:tab.rounded(x) if x is not None else None for k,x in values["mean"].items()}
    return result


def case_masks(front, main, ids):
    for r in (front,main):
        if r["top10"].shape[1] != 10:
            raise ValueError("Need ten saved ranks")
        if not np.array_equal(ids[r["top10"]] == r["qid"][:,None], r["top10_pos"]==1):
            raise ValueError("Inconsistent positive labels")
    if not np.array_equal(front["q"],main["q"]) or not np.array_equal(front["qid"],main["qid"]):
        raise ValueError("Different queries")
    a,b = (r["top10_pos"].astype(bool) for r in (front,main))
    f,m = a[:,:5].any(1), b[:,:5].any(1)
    win = ~f & (b[:,:5] & (main["top10_av"][:,:5]==1)).any(1) & (b & (main["top10_av"]==0)).any(1)
    stats,_ = x7.pair_stats(dict(front,R5=f),dict(main,R5=m),ids[front["top10"]],ids[main["top10"]])
    fixed = f & (~a | (front["top10_av"]==1)).all(1) & (front["top10"]==main["top10"]).all(1)
    return win, stats["cat_a1"].astype(bool), fixed


def cases(root, old):
    ids, offset, data = records(root,old,0,101,7001)
    qoff = int(data["meta"]["n_dev_q"])
    if not old:
        annotation = p.annotation(root)
        if p.f.sha(annotation) != p.read(root/"p4_r19_out/checks/data_rgbt.json")["annotation_sha256"]:
            raise ValueError("Annotation changed")
        items = [x for x in p.read(annotation) if x.get("split") == "test"]
        captions = [(int(x["id"]), c) for x in items for c in x["captions"]]
        if [int(x["id"]) for x in items] != ids[offset:].tolist():
            raise ValueError("Annotation order changed")
    result = {}
    for j,mix in enumerate(("M4","M4","M4id")):
        rows = [data["records"][7001,"test",mix,7031,m] for m in ("QE-DBA","QE+M")]
        for r in rows:
            x7.check_record(r,ids,offset,mix)
        mask = case_masks(*rows,ids)[j]
        q = rows[0]["q"]
        order = np.flatnonzero(mask)
        picks = order[np.argsort(q[order],kind="stable")][:3]
        info = result["abc"[j]] = dict(count=len(order), examples=[])
        if old:
            continue
        if not np.array_equal(q,np.arange(qoff,qoff+len(captions))) or not np.array_equal(
                rows[0]["qid"],[x[0] for x in captions]):
            raise ValueError("Caption order changed")
        for i in picks:
            pid, text = captions[q[i]-qoff]
            case = dict(query=int(q[i]), test_index=int(q[i]-qoff), raw_id=pid, text=text)
            for name,r in zip(("QE-DBA","QE+M"),rows):
                top = case[name] = []
                for rank, index in enumerate(r["top10"][i,:5]):
                    file = p.Path(items[index-offset]["file_path"]).name
                    top.append(dict(rank=rank+1, item=int(index), raw_id=int(ids[index]),
                                    availability=("完整","仅红外","仅RGB")[r["top10_av"][i,rank]],
                                    positive=bool(ids[index]==pid), rgb="RGB/"+file, thermal="T/"+file))
            info["examples"].append(case)
    return result


def losses(root, old, work):
    base = p.phases(root)[int(not old)]
    saved = base/"p4_r18_out/report_const_full.json"
    if not old and p.safe(saved).is_file():
        doc = p.read(saved)
        if all({"cat_a1","cat_a2","cat_b","cat_c","loss_pairs","cc_all","cc_loss"}.issubset(
                doc.get("seeds",{}).get(str(s),{}).get("methods",{}).get("QE+M",{})) for s in p.SEEDS):
            return doc
    for s,t in p.UNITS:
        folder, rec = verified(root,old,1,s,t)
        for suffix in ("summary.csv","cells.csv","run_record.json"):
            p.safe(folder/f"r12_c_s{s}_f{t}_{suffix}")
        for prefix,suffix in (("r12","summary.csv"),("r17","perq_ext.pkl")):
            expected = p.safe(folder/f"{prefix}_c_s{s}_f{t}_{suffix}")
            if list(folder.glob(f"{prefix}_*_{suffix}")) != [expected]:
                raise ValueError(f"Unexpected readout file in {folder}")
    dest = p.target(root,work/("historic.json" if old else "rgbnt.json"))
    argv = ["r17x_readout.py","--r17_root",str(base/p.CONSTS[1]),"--out",str(dest)]
    with patch.object(sys,"argv",argv), contextlib.redirect_stdout(io.StringIO()):
        x7.main()
    return p.read(dest)
