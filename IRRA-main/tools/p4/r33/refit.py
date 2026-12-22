"""X2 uses only the development fitting statements of the pinned R31 source."""
import ast
import csv
import gc
import re
import sys
from unittest.mock import patch
import numpy as np
import sklearn.linear_model as linear
from tools.p4.r18 import run_frozen
from tools.p4.r33 import paths as p

SOURCE = p.replay.TRANSFER/"r31_eval.py"
SOURCE_SHA = "4e061b40b5472141999a69f268d91c5284050278493f46e3690ef2297e838f92"
NOTE = "开发集重拟合所得，与 R31 所用参数的一致性依据见报告"


def program():
    if p.f.sha(SOURCE) != SOURCE_SHA:
        raise ValueError("Unexpected R31 source")
    # Preserve source locations for R18's guarded_class. No test branch, assignment
    # generation, inference loop, timing, output writer or joint training.
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    setup = [n for n in tree.body if n.lineno < 886 and
             not (435 <= n.lineno <= 504 or 551 <= n.lineno <= 680 or 794 <= n.lineno < 840 or 849 <= n.lineno <= 868 or n.lineno == 871)]
    outer, = [n for n in tree.body if n.lineno == 886]
    fold, = [n for n in outer.body if n.lineno == 892]
    body = [n for n in fold.body if 913 <= n.lineno <= 1517 and
            n.lineno not in (937, 1007, 1096)]
    return compile(ast.Module(body=setup+body,type_ignores=[]),str(SOURCE),"exec")


def fit(root, old, ds, s, t):
    dev, train = p.fit_inputs(root,old,ds,s)
    # Generate the original T1 parameter vector, then remove all non-fit inputs.
    methods = list(dict.fromkeys(p.replay.old.METHODS4+p.replay.old.METHODS1+
                                 (p.replay.old.METHODS2 if ds=="rgbnt" else [])))
    methods = [m for m in methods if m not in ("QE+M-xcam","QE+M-xcam-refit")]
    argv = [str(SOURCE), "--b12", ".", "--feats", str(dev.parent), "--base", dev.stem, "--adapter", dev.stem,
            "--assign", "none", "--out", str(p.target(root,root/"p4_r33_out/X2")), "--tag", f"r19_s{s}_f{t}",
            "--assign_seeds", *map(str,p.replay.old.ASSIGN_SEEDS), "--mixes", *p.replay.old.MIXES,
            "--skip_joint", "--methods", *methods, "--grid_preset", "v3", "--select_rule", "constrained",
            "--r_max", "0.999999", "--tie_break", "bstar", "--link_map", "train_lda", "--train_ir_npz", str(train),
            "--test_seed", str(t), "--perq_ext", "--nogate_rmax"]
    with np.load(dev,allow_pickle=False) as z:
        qf = np.arange(len(z["clean/txt_pids"]))
        gf = np.arange(len(z["clean/img_pids"]))
    g = dict(__file__=str(SOURCE),ss=t,f=0,qf=qf,gf=gf,eval_sets=[])
    events = []
    lr = run_frozen.guarded_class(SOURCE,events) if ds=="rgbnt" else linear.LogisticRegression
    try:
        with patch.object(sys,"argv",argv), patch.object(sys,"path",sys.path.copy()), patch.object(linear,"LogisticRegression",lr):
            exec(program(),g)
        def head(k):
            return dict(coef=g[k].coef_.tolist(),intercept=g[k].intercept_.tolist(),classes=g[k].classes_.tolist())
        keys = ("assign_seeds","test_seed","grid_preset","select_rule","r_max","tie_break","link_map",
                "lam_grid","wccn_shrink","wccn_shrink_eval","kappa_a_fixed","fixed_selection",
                "ctx_rows","nogate_rmax","no_idlevel_episodes","skip_joint")
        return dict(settings={k:getattr(g["args"],k) for k in keys}, wccn=g["WCCN_DIAG"],
                    fit_rows=len(g["ysrc"]), note=NOTE, dev=str(dev),train_ir=str(train),gate_main=head("src2N"),gate_src2f=head("src2"),
                    gate_context=head("srcCON"),em_prior_pi_t=g["pi_tr"],
                    std_items={k:g[k].tolist() for k in ("mu_x","sd_x")},
                    std_ctx2={k:g[k].tolist() for k in ("mu_c2","sd_c2")},
                    caet_gp_link=dict(kappa=float(g["kap"]),theta=float(g["th"])),
                    kappa={k:float(g[k]) for k in ("ka","ka_fitted","kb","kc")},
                    platt={str(k):list(map(float,v)) for k,v in g["cal"].items()},
                    chosen={k:str(v) for k,v in g["chosen"].items()},selection=g["sel_log"],
                    context=g["ctxlog"],events=events,grid=g["args"].const_grid,argv=argv[1:])
    finally:
        for k in ("zb","za","ztr"):
            if k in g:
                g[k].close()
        g.clear()
        gc.collect()


def compare(root,ds,s,t,result):
    directory = p.unit(root/"p4_r31_out/T1/mlm1"/ds,s,t)
    tag = f"r19_s{s}_f{t}"
    checks, errors = [], []
    def check(k,x,y):
        if isinstance(y,dict) and isinstance(x,dict):
            for a in sorted(x.keys()|y.keys()):
                if a not in x or a not in y:
                    errors.append(f"{ds}/{tag} {k}.{a} missing in " + ("refit" if a not in x else "R31"))
                else:
                    check(k+"."+a,x[a],y[a])
        elif isinstance(y,list) and isinstance(x,list) and len(x)==len(y):
            for i,(a,b) in enumerate(zip(x,y)):
                check(f"{k}[{i}]",a,b)
        elif x != y:
            errors.append(f"{ds}/{tag} {k}: {x!r} vs {y!r}")
        else:
            checks.append(k)
    def saved(suffix):
        return p.read(directory/f"r12_{tag}_{suffix}.json")
    check("selection",result["selection"],saved("selection"))
    rec = saved("run_record")
    for file in ("dev","train_ir"):
        path = p.safe(result[file])
        check(file,p.f.sha(path),rec["inputs"][path.name])
    check("constant grid",result["grid"],rec["args"]["const_grid"])
    for k,v in result["settings"].items():
        if k in rec["args"]:
            check("args."+k,v,rec["args"][k])
    for k in ("n_train_items","n_train_ids","sw_per_item_train","sw_per_item_devonly"):
        if k in rec.get("wccn_diag",{}):
            check("wccn_diag."+k,result["wccn"][k.replace("devonly","dev")],rec["wccn_diag"][k])
    log = p.read(directory/f"r17_{tag}_r17log.json")
    data, = log["r17log"]
    for k in ("fixed_selection","wccn_shrink","wccn_shrink_eval","kappa_a_fixed"):
        if k in log:
            check("r17log."+k,result["settings"][k],log[k])
    for k,v in (("split",t),("fold",0)):
        if k in data:
            check("r17log."+k,v,data[k])
    check("chosen",result["chosen"],data["chosen"])
    check("const_grid",result["grid"],log["const_grid"])
    check("ka_fitted",result["kappa"]["ka_fitted"],data["ka_fitted"])
    check("ka_used",result["kappa"]["ka"],data["ka_used"])
    if "xcam_refit" in data:
        xcam = data["xcam_refit"]
        check("xcam.rows",result["fit_rows"],xcam["rows"])
        # xcam_structure changes only f1F and Delta (columns 0 and 5).
        for name in ("mu","sd"):
            for i,v in enumerate(result["std_items"][name+"_x"]):
                if i not in (0,5):
                    check(f"xcam.{name}[{i}]",v,xcam[name][i])
        for key,other in (("mu_c2","context_mu"),("sd_c2","context_sd")):
            check(other,result["std_ctx2"][key],data["xcam_refit"][other])
    if ds == "rgbnt":
        record = p.read(directory/"degenerate_fits.json")
        for k,v in (("script_sha256",SOURCE_SHA),("guarded_heads",list(run_frozen.GUARDED_HEADS))):
            if k in record:
                check("guard."+k,v,record[k])
        check("single_class",[{k:v for k,v in e.items() if k!="file"} for e in result["events"]],
              [{k:v for k,v in e.items() if k!="file"} for e in record["events"]])
    stdout = p.safe(directory/"driver.log")
    if stdout.is_file():
        for line in stdout.read_text(encoding="utf-8",errors="replace").splitlines():
            match = re.search(r"kappa_a=(\S+) kb=(\S+) kc=(\S+)\s+chosen=(\{.*\})",line)
            if "kappa_a=" in line and "chosen=" in line and not match:
                errors.append("Unparsed fit line in driver.log")
            if match:
                for k,v in zip(("ka","kb","kc"),match.groups()):
                    check("stdout."+k,result["kappa"][k],float(v))
                check("stdout.chosen",result["chosen"],{k:str(v) for k,v in ast.literal_eval(match[4]).items()})
    ctx = p.safe(directory/f"r12_{tag}_ctxlog.csv")
    if ctx.is_file():
        with ctx.open(encoding="utf-8-sig",newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if r["src"]=="episode"]
        check("episodes",[{k:str(v) for k,v in row.items()} for row in result["context"]],rows)
    if errors:
        raise ValueError("\n".join(errors))
    return checks
