"""Summary tables and plotting series from completed cells."""
from collections import Counter, defaultdict
import csv
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
import re
import numpy as np
import pandas as pd
from tools.p4.r19.r19_judge import extract_function, A, ASSIGN_SEEDS
from tools.p4.r33 import paths as p

CORR = dict(M4=0, M4c25=.25, M4c50=.5, M4c75=.75, M4id=1)
CURVES = ("QE+M@", "QE+Const@", "QE+EM@")
WORK = ("QE+M", "A-2f-ctxn")


def rounded(value, digits=2):
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def stats(values):
    mean = sum(Decimal(str(x)) for x in values)/len(values)
    return dict(seeds=dict(zip(map(str,p.SEEDS),values)),mean=float(mean),mean_2dp=rounded(mean),
                minimum=min(values),maximum=max(values))


def diagnostics(base):
    r_src = extract_function(p.VENDOR/"r18_diag_read.py","r_src",{"np":np})
    frames = []
    for i,sub in enumerate(p.DIAG):
        tag = "c" if sub.endswith("const") else "x" if sub.endswith("xcam") else "t_constrained"
        methods = (("QE+M",), ("QE+NoGate","QE+Const"), ("QE+M-xcam",), ("QE+M",),
                   ("QE+NoGate","QE+Const"), ("QE+M","QE+NoGate","QE+Const"))[i]
        for s,t in p.UNITS:
            file = p.safe(p.unit(base/sub,s,t)/f"r12_{tag}_s{s}_f{t}_diag_cells.csv")
            df = pd.read_csv(file)
            df = df[(df.evalset=="test") & df.method.isin(methods)].copy()
            df["seed"],df["scope"] = s,("rgbt" if i==5 else "rgbnt_subset" if i>=3 else "rgbnt")
            frames.append(df)
    data = pd.concat(frames,ignore_index=True)
    data["r_src"] = data.apply(r_src,axis=1)
    data["wrong_src"] = data.r_src-data.coverage
    cols = ["n_ironly","frac_src","coverage","wrong_mass","cover50","r_src","wrong_src","leak","auc"]
    groups = data.groupby(["scope","method","mixture","seed"])
    table = groups[cols].mean()
    table["n_cells"] = groups.size()
    result = {}
    for (ds,method,mix), rows in table.groupby(level=[0,1,2]):
        item = result.setdefault(ds,{}).setdefault(method,{})
        item[mix] = {str(k[-1]):r.to_dict() for k,r in rows.iterrows()}
        item[mix]["mean"] = rows.mean().to_dict()
        item[mix]["mean_2dp"] = {k:rounded(sum(map(lambda x:Decimal(str(x)),col.dropna()))/col.count())
                                  if col.count() else None for k,col in rows.items()}
        item[mix]["range"] = {"min":rows.min().to_dict(),"max":rows.max().to_dict()}
    return result


def events(base):
    result = {}
    for ds,parts in (("rgbnt",p.DIAG[:3]), ("rgbnt_subset",p.DIAG[3:5])):
        sets = result[ds] = {}
        for s in p.SEEDS:
            counts = Counter(anyh=0,srci=0,gateC=0)
            for sub in parts:
                for t in p.FITS:
                    row = p.read(p.unit(base/sub,s,t)/"degenerate_fits.json")
                    counts.update(x["head"] for x in row["events"])
            sets[str(s)] = dict(counts)
    return result


def selections(current):
    result = {}
    for ds in p.SETS[:2]:
        table = result[ds] = {}
        for s in p.SEEDS:
            methods = defaultdict(list)
            counts = Counter(anyh=0,srci=0,gateC=0)
            for t in p.FITS:
                folder = p.unit(current/"T1/mlm1"/ds,s,t)
                for row in p.read(folder/f"r12_r19_s{s}_f{t}_selection.json"):
                    if row["split"] != t or row["fold"] != 0:
                        raise ValueError("Unexpected fit")
                    methods[row["method"]].append(row["chosen"])
                if ds=="rgbnt":
                    counts.update(e["head"] for e in p.read(folder/"degenerate_fits.json")["events"])
            if not methods or any(len(v)!=3 for v in methods.values()):
                raise ValueError("Incomplete selection table")
            table[str(s)] = dict(choices=dict(methods),events=dict(counts) if ds=="rgbnt" else None)
    return result


def training(root):
    result = {}
    for s in p.SEEDS:
        health, driver, *found = p.logs(root,s)
        row = result[str(s)] = dict(searched=[str(health),str(driver),str(driver.parent/"RGBNT201-PEDES/*/train_log.txt"),
                                            str(driver.parent/"RGBNT201-PEDES/*/run_record.json")])
        if p.safe(health).is_file():
            data = p.read(health)
            row.update({k:data.get(k) for k in ("epochs","steps","elapsed_seconds","iteration_seconds",
                                                "peak_memory_bytes","last_dev_metrics")})
            row["source"] = str(health)
        else:
            for file in found:
                if file.name=="run_record.json":
                    info = p.read(file)
                    steps = info.get("steps",[])
                    row.update(epochs=len(info.get("epochs",[])),steps=len(steps),
                               peak_memory_bytes=max((x.get("peak_memory_bytes",0) for x in steps),default=0) or None,
                               source=str(file))
                    if info.get("ended_at") and info.get("started_at"):
                        row["elapsed_seconds"] = (datetime.fromisoformat(info["ended_at"])-
                                                  datetime.fromisoformat(info["started_at"])).total_seconds()
                else:
                    text = p.safe(file).read_text(encoding="utf-8",errors="replace")
                    row["log"] = str(file)
                    last = text.split("Validation Results - Epoch:")[-1]
                    table = re.search(r"\|\s*t2i\s*\|\s*([^\n]+)",last)
                    if table:
                        row["last_dev_metrics"] = dict(zip(("R1","R5","R10","mAP","mINP"),
                                                    [float(x) for x in table[1].split("|") if x.strip()]))
        if p.safe(driver).exists():
            row["driver_seconds"] = p.read(driver).get("wall_seconds")
        if not ("source" in row or "log" in row):
            row["status"] = "未找到"
    return result


def cells(folder, s, curves):
    values = {}
    for t in p.FITS:
        file = p.safe(p.unit(folder,s,t)/f"r12_r19_s{s}_f{t}_cells.csv")
        with file.open(encoding="utf-8-sig",newline="") as stream:
            for r in csv.DictReader(stream):
                method, mx = r["method"],r["mixture"]
                if r["evalset"]!="test" or (mx not in A and mx not in CORR):
                    continue
                if method!="QE-DBA" and not (method.startswith(CURVES) if curves else method in WORK):
                    continue
                key = method,mx,t,int(r["aseed"])
                if key in values or int(r["split"])!=t:
                    raise ValueError(f"Invalid cell {key}")
                values[key] = np.array([float(r["mAP"]),float(r["R10"])])
    return values


def delta(rows,method,mixes):
    changes = [rows[method,m,t,a]-rows["QE-DBA",m,t,a] for m in mixes for t in p.FITS for a in ASSIGN_SEEDS]
    return np.mean(changes,axis=0)


def plot(current,ds):
    samples = defaultdict(list)
    for s in p.SEEDS:
        main = cells(current/"T1/mlm1"/ds,s,False)
        curves = cells(current/"T1b/curve"/ds,s,True)
        for m in CORR:
            samples[m].append(delta(main,"QE+M",[m]))
        for name in WORK:
            samples[name].append(delta(main,name,A))
        names = sorted({k[0] for k in curves if k[0].startswith(CURVES)})
        if [sum(n.startswith(prefix) for n in names) for prefix in CURVES] != [11,8,11]:
            raise ValueError("Incomplete strength series")
        for name in names:
            samples[name].append(delta(curves,name,A))
    result = {}
    for name,arr in samples.items():
        if len(arr)!=3:
            raise ValueError("Missing seed")
        result[name] = {k:stats([float(x[i]) for x in arr]) for i,k in enumerate(("mAP","R10"))}
        if name in CORR:
            result[name]["c"] = CORR[name]
    return result


def check_digest(current,ds,series):
    checks = {}
    a = p.safe(current/"DIGEST31_A.txt").read_text(encoding="utf-8").splitlines()
    path = p.safe(current/"DIGEST31_B.txt")
    b = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    def verify(key,metric,value):
        raw = series[key][metric]["mean"]
        if abs(raw-float(value)) > .005000001:
            raise ValueError(f"{ds} {key} {metric} {raw} differs from {value}")
        checks[key+" "+metric] = value
    active = False
    absolute = {}
    for line in a:
        if line.startswith(("rgbt ","rgbnt ")):
            active = line.startswith(ds+" mlm1 ")
        if active and line.startswith(("A-2f-ctxn A ","QE-DBA A ","QE+M A ")):
            parts = line.split()
            absolute[parts[0]] = [float(parts[i].split("±")[0]) for i in (2,5)]
        if active and line.startswith("A "):
            for part in line[2:].split(" | "):
                if part.startswith("QE+M - QE-DBA "):
                    for key,value in re.findall(r"(AP|R10)=([-+.0-9]+)/",part):
                        verify("QE+M","mAP" if key=="AP" else key,value)
    for name in WORK:
        if name in absolute and "QE-DBA" in absolute:
            for i,k in enumerate(("mAP","R10")):
                diff = absolute[name][i]-absolute["QE-DBA"][i]
                if abs(series[name][k]["mean"]-diff) > .010000001:
                    raise ValueError(f"{ds} {name} {k} differs from rounded absolutes by more than 0.01")
                checks[name+" absolute difference "+k] = diff
    for line in b:
        if line.startswith(ds+" A ") and line.split()[2].startswith(CURVES):
            for key,value in re.findall(r"(AP|R10)=([-+.0-9]+)/",line):
                verify(line.split()[2],"mAP" if key=="AP" else key,value)
    return checks
