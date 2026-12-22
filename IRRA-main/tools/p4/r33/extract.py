"""Independent reconstruction checks and readouts."""
import math
from decimal import Decimal
from tools.p4.r33 import paths as p, rankings as rank, tables as tab


class RebuildError(ValueError):
    pass


def verify(actual, expected):
    diffs = [f"{k} actual={actual.get(k)} expected={v}" for k,v in expected.items() if actual.get(k)!=v]
    if diffs:
        raise RebuildError("\n".join(diffs))
    return actual


def historical(item, root, work):
    if item=="X1":
        values = {}
        for i,ds in enumerate(p.SETS[:2]):
            row = rank.ir10(root,True,i)["A"]["101"]
            values[ds] = [tab.rounded(row[m][0]) for m in rank.METHODS]
            if not i:
                values["diff"] = [tab.rounded(x) for x in row["QE+M - QE-DBA"]["points"]]
        return verify(values,dict(rgbt=["31.02","38.91","47.34"],rgbnt=["14.39","26.96","33.80"],
                                  diff=["16.32","14.58","18.26"]))
    if item=="X2":
        from tools.p4.r33 import refit
        data = refit.fit(root,True,"rgbt",101,7001)["gate_main"]
        return verify(dict(beta0=tab.rounded(data["intercept"][0],4),beta1=tab.rounded(data["coef"][0][0],4)),
                      dict(beta0="-1.2734",beta1="0.8807"))
    if item=="X3":
        rows = tab.diagnostics(root)["rgbnt"]
        values = [rows["QE+M"][m]["mean"]["frac_src"] for m in ("M4","M4c60")]
        values.extend([rows["QE+NoGate"]["M4"]["mean"]["coverage"],rows["QE+M"]["M4"]["mean"]["r_src"]])
        return verify(dict(H2=[tab.rounded(v,3) for v in values]),dict(H2=["1.000","0.405","0.968","0.999"]))
    if item=="X4":
        return verify({k:v["count"] for k,v in rank.cases(root,True).items()},dict(a=7,b=58,c=54))
    if item=="X5":
        expected = {ds:{str(s):dict(anyh=n,srci=0,gateC=0) for s in p.SEEDS}
                    for ds,n in (("rgbnt",9),("rgbnt_subset",6))}
        return verify(tab.events(root),expected)
    if item=="X7":
        records = rank.losses(root,True,work)["seeds"]
        values = [float(tab.rounded(100*records[str(s)]["methods"]["QE+M"]["cat_a1"][0],1)) for s in p.SEEDS]
        return verify(dict(bounds=[min(values),max(values)],percent=values),dict(bounds=[92.4,94.2]))
    return {"reference":"R31 digests" if item=="X8" else "no historical check"}


def execute(item,root,work):
    p.target(root,work)
    try:
        check = historical(item,root,work)
    except (Exception,SystemExit) as exc:
        raise RebuildError(str(exc)) from exc
    current = root/"p4_r31_out"
    base = current/"T2"
    if item=="X1":
        value = {ds:rank.ir10(root,False,i) for i,ds in enumerate(p.SETS)}
    elif item=="X2":
        from tools.p4.r33 import refit
        value = dict(note=refit.NOTE,units={})
        for ds in p.SETS[:2]:
            for s,t in p.UNITS:
                label = f"{ds}_s{s}_f{t}"
                print("Development fit",label,flush=True)
                row = refit.fit(root,False,ds,s,t)
                try:
                    row["matched"] = refit.compare(root,ds,s,t,row)
                except Exception as exc:
                    raise RebuildError(f"{label}: {exc}") from exc
                value["units"][label] = row
    elif item=="X3":
        value = tab.diagnostics(base)
    elif item=="X4":
        value = rank.cases(root,False)
    elif item=="X5":
        value = dict(T1=tab.selections(current),T2=tab.events(base))
    elif item=="X6":
        value = tab.training(root)
    elif item=="X7":
        value = dict(rgbt=p.read(base/"p4_r17x/r17x_report.json"),rgbnt=rank.losses(root,False,work))
    elif item=="X8":
        value = {ds:tab.plot(current,ds) for ds in p.SETS[:2]}
        for ds,series in value.items():
            try:
                check[ds] = tab.check_digest(current,ds,series)
            except ValueError as exc:
                raise RebuildError(str(exc)) from exc
    else:
        raise ValueError(item)
    return dict(historical=check,mlm1=value)


def clean(data):
    if isinstance(data,dict):
        return {str(k):clean(x) for k,x in data.items()}
    if isinstance(data,(list,tuple)):
        return [clean(x) for x in data]
    if hasattr(data,"item"):
        return clean(data.item())
    if isinstance(data,float) and not math.isfinite(data):
        return None
    return data


def describe(item,value):
    if item=="X1":
        for ds,groups in value.items():
            for group,rows in groups.items():
                v = rows["mean"]
                yield f"{ds} {group} " + " ".join(k+"="+tab.rounded(x) for k,x in v.items() if x is not None)
    elif item=="X2":
        yield value["note"]
        for label,row in value["units"].items():
            gate = row["gate_main"]
            yield label+" β="+str(gate["intercept"]+gate["coef"][0])+" γ="+row["chosen"]["QE+Const"]
    elif item=="X3":
        for ds,methods in value.items():
            for mix,row in methods["QE+M"].items():
                yield f"{ds} {mix} "+" ".join(k+"="+tab.rounded(v,3) for k,v in row["mean"].items() if v is not None)
    elif item=="X4":
        for kind,row in value.items():
            yield kind+" n="+str(row["count"])+" q="+str([x["query"] for x in row["examples"]])
    elif item=="X5":
        for ds,rows in value["T1"].items():
            for seed,row in rows.items():
                yield f"T1 {ds} {seed} {row['choices']} heads={row['events']}"
        for ds,rows in value["T2"].items():
            yield f"T2 {ds} {rows}"
    elif item=="X6":
        for s,row in value.items():
            yield s+" "+str(row)
    elif item=="X7":
        for ds,report in value.items():
            for seed,row in report["seeds"].items():
                x = row["methods"]["QE+M"]
                yield f"{ds} {seed} loss={x['loss_pairs']} a1={x['cat_a1']} RR={x['cc_all']['rr']}"
    elif item=="X8":
        for ds,series in value.items():
            for name,row in series.items():
                yield f"{ds} {name} "+" ".join(m+"="+row[m]["mean_2dp"] for m in ("mAP","R10"))
