"""Descriptive estimates and paired raw-identity intervals from E."""
from collections import defaultdict
import pickle
import ast
import numpy as np
from tools.p4.r19 import r19_judge as base, driver as old
from tools.p4.r31 import digest, enc_judge as enc, freeze, replay
from tools.p4.r32 import baselines as b
from tools.p4.r32.driver import METHODS

NEW = ("QE+GP-same", *b.GRIDS)
PAIRS = [("QE+M", m) for m in NEW if m != "MBSOS"]+[("A-2f-ctxn", m) for m in ("GSRW", "MBSOS-cal")]+[("MBSOS","DB")]
BD = ("BD10", "BD20", "BD30")


def load(path, seed):
    data = base.SeedData(path, seed)
    data.bd = {}
    for fit in base.FITS:
        with base.one(path/f"s{seed}_f{fit}", "r17_*_perq_ext.pkl").open("rb") as stream:
            data.bd.update(pickle.load(stream)["meta"]["bd"])
    return data


def conditional(data, mix, metric):
    total = np.zeros(len(data.q))
    count = np.zeros(len(data.q), int)
    for fit in base.FITS:
        for a in base.ASSIGN_SEEDS:
            x, y = (data.units[fit][mix, a, name] for name in ("QE+M", "QE-DBA"))
            mask = np.asarray(data.bd[fit, "test", mix, a]["positive_rgb_only"], bool)
            total[mask] += (base.metric_values(x, metric)-base.metric_values(y, metric))[mask]
            count += mask
    return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def band(values, ids):
    mask = np.isfinite(values)
    if not mask.any():
        return dict(n=0, mean=None, lo=None, hi=None)
    return dict(n=int(mask.sum()), **enc.interval(values[mask], ids[mask]))


def summarize(path):
    table, differences = defaultdict(list), defaultdict(list)
    inputs, selection, invariant = {}, {}, {}
    for s in base.SEEDS:
        d = load(path, s)
        if s == base.SEEDS[0]:
            q, ids = d.q.copy(), d.qid.copy()
        enc.align((q, ids), d)
        inputs.update(d.inputs)
        for fit in base.FITS:
            key = f"s{s}_f{fit}"
            selection[key] = {r["method"]: r["chosen"] for r in d.selections
                              if r["fitting_seed"] == fit and r["method"] in NEW}
            if set(selection[key]) != set(NEW):
                raise ValueError("Missing development choices")
            invariant[key] = {mx: all(d.bd[fit, "test", mx, a]["unchanged"]
                                      for a in base.ASSIGN_SEEDS) for mx in BD}
            if not all(invariant[key].values()):
                raise ValueError("Non-receiver changed")
        def pair(label, mixes, left, right, metrics):
            for metric in metrics:
                delta = d.means(left, mixes, metric)-d.means(right, mixes, metric)
                differences[label, metric].append(delta)
        for group, mixes in base.GROUPS.items():
            for m in METHODS:
                for metric in base.METRICS:
                    table[group, m, metric].append(d.absolute(m, group, metric))
            for left, right in PAIRS:
                pair(f"{group} {left} - {right}", mixes, left, right,
                     ("AP", "R1", "R10") if group == "A" else ("AP", "R1"))
            for m in b.CUT:
                pair(f"{group} {m} - QE+M", mixes, m, "QE+M", ("AP", "R10"))
        for mx in ("MR20", "M4", "MR80"):
            for m in ("QE+M", "QE+Const"):
                pair(f"{mx} {m} - QE-DBA", [mx], m, "QE-DBA", ("AP", "R10"))
        for mx in BD:
            pair(mx+" all QE+M - QE-DBA", [mx], "QE+M", "QE-DBA", ("AP", "R1", "R10"))
            for metric in ("AP", "R1", "R10"):
                differences[mx+" positive_rgb_only QE+M - QE-DBA", metric].append(conditional(d, mx, metric))
        del d
    seeds = list(map(str, base.SEEDS))
    absolute, pairs = {}, {}
    for (group, m, metric), arr in table.items():
        key = "mAP" if metric == "AP" else metric
        absolute.setdefault(group+" "+m, {})[key] = dict(seeds=dict(zip(seeds, arr)), **enc.describe(arr))
    for (label, metric), arr in differences.items():
        key = "mAP" if metric == "AP" else metric
        counts = np.isfinite(arr).sum(0)
        mean = np.divide(np.nansum(arr, axis=0), counts, out=np.full(len(q), np.nan), where=counts > 0)
        pairs.setdefault(label, {})[key] = {s: band(v, ids) for s, v in zip(seeds+["mean"], [*arr, mean])}
    zero = {m: sum(ast.literal_eval(r[m])[1] == 0 for r in selection.values())
            for m in ("GSRW", "GSRWir", "QE+GSRW")}
    return dict(lambda_zero=zero, inputs=inputs, selection=selection, invariant=invariant, absolute=absolute, pairs=pairs)


def write(out):
    reports = out/"reports"
    lines = ["组内为三种子均值±样本标准差。配对项为均值及身份簇区间。逐种子明细见来源文件。"]
    lines.append("正文表 2 预定列为 QE+GP-same、QE+GSRW、MBSOS-cal。补充材料为 GP-same、GSRW、GSRWir、MBSOS、MBSOSir-cal。")
    files = {}
    for ds in replay.DATA:
        path = reports/(ds+".json")
        row = summarize(out/"E"/ds)
        old.save(path, row)
        files[ds] = path
        src = f" [reports/{path.name}]"
        lines.append(ds+" λ=0 "+str(row["lambda_zero"])+src)
        for unit, values in row["selection"].items():
            lines.append(ds+" "+unit+" "+" ".join(k+"="+v for k, v in values.items())+src)
        lines.append(ds+" 完整和仅 RGB 项逐位不变 "+str(all(all(v.values()) for v in row["invariant"].values()))+src)
        for label, metrics in row["absolute"].items():
            lines.append(ds+" "+label+" "+" ".join(
                k+"="+v["mean_2dp_HALF_UP"]+"±"+v["std_2dp_HALF_UP"] for k,v in metrics.items())+src)
        for label, metrics in row["pairs"].items():
            lines.append(ds+" "+label+" "+" ".join(k+"="+"/".join(
                enc.rounded(v["mean"][x]) if v["mean"][x] is not None else "NA" for x in ("mean","lo","hi"))
                for k,v in metrics.items())+src)
    files["TM"] = out/"TM.json"
    for n, rows in freeze.read(files["TM"]).items():
        for name, values in rows.items():
            lines.append(f"{n} {name} {enc.rounded(values['median_ms'])} ms {values['peak_alloc_bytes']} bytes [TM.json]")
    if len(lines) > 250:
        raise ValueError("Digest exceeds line budget")
    (out/"DIGEST32.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    with (out/"EXACT32.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for scope, file in files.items():
            for key, value in digest.flatten(freeze.read(file)):
                seed = next((s for s in ("101", "102", "103", "mean") if s in key.split(".") or
                             ".s"+s+"_f" in key), "all")
                stream.write(digest.exact(file, scope, seed, key, value)+"\n")
    return {str(p): freeze.sha(p) for p in [*files.values(), out/"DIGEST32.txt", out/"EXACT32.jsonl"]}
