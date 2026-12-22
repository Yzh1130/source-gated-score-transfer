"""Pure command planning. No archives are opened while enumerating the graph."""
from pathlib import Path
import sys
from types import SimpleNamespace

from tools.p4.r19 import driver as old
from tools.p4.r22 import driver as donor
from tools.p4.r25 import common as strata
from tools.p4.r26 import driver as alloc

HERE = Path(__file__).resolve().parent
P4 = HERE.parent
CODE = P4.parents[1]
TRANSFER = P4 / "transfer"
PY = [sys.executable, "-B"]
DATA = ("rgbt", "rgbnt")
SCOPES = (*DATA, "rgbnt_subset")
ENCODERS = {"rgbt": ("mlm1", "mlm2", "s1", "dcalignf", "vitl"),
            "rgbnt": ("mlm1", "mlm2", "vitl")}
MAIN = old.METHODS4[:old.METHODS4.index("QE+CtxOnly")]
CONST = "B* QE-DBA QE+M QE+CAET QE+SRC2f QE+EM QE+Const QE+NoGate".split()
LINK = "B* QE-DBA QEir QE+M QE+Const".split()
DEPS = {
    "R15": (), "R17": ("R15",), "R17X": ("R17",),
    "R18": (), "R19S0": ("R17", "R18"), "R19S1": ("R19S0",),
    "R19S2": ("R19S0",), "R19S4": ("R19S0",),
    "R22S0": ("R19S1",), "R22S1": ("R22S0",),
    "R23T2": ("R19S4", "R22S1"), "X1": ("R22S1", "R17", "R18"),
    "R25": ("R17", "R18", "R19S1"), "R26": ("R25",),
}
SCRIPTS = ("r15_test", "r17_const", "r18_xcam", "r19_variants", "r22_donor",
           "r25_strata", "r26_alloc", "r27_s0", "r31_eval")


def cfg(root, enc, ds, seed, fit):
    base = old.default_specs(root)["datasets"][ds][str(seed)]
    unit = f"s{seed}_f{fit}"
    key = f"{ds}_s{seed}"
    mlm = root / "p4_r19_out/mlm1"
    result = dict(base, selection=Path(base["selection_root"]) / unit /
                  f"r12_t_constrained_{unit}_selection.json", reference=Path(base["selection_root"]) / unit)
    if enc == "mlm1":
        full = ds.split("_")[0]

        def feat(part):
            name = f"{full}_{part}_s{seed}"
            return mlm / "feats" / name / (name + ".npz")

        ref = mlm / "eval" / ds / unit
        result.update(dev=feat("dev"), train_ir=mlm / f"train_ir/{full}_s{seed}/train_ir.npz",
                      test=feat("test"), reference=ref, selection=ref / f"r12_r19_{unit}_selection.json")
        if ds.endswith("_subset"):
            result["test"] = mlm / f"subset/s{seed}/rgbnt_testnov_s{seed}.npz"
    elif enc == "s1":
        parent = root / "p4_r23_out/enc2"
        run = parent / f"t1/s{seed}"
        result.update(dev=run / f"dev/feats/dcalign_dev_s{seed}.npz",
                      test=run / f"test/feats/dcalign_test_s{seed}.npz", train_ir=run / "train_ir/train_ir.npz",
                      checkpoint=run / "train/run/last.pth", reference=parent / "t2/rgbt" / unit)
    elif enc in ("dcalignf", "vitl"):
        label = f"{enc}_{key}"
        exports = root / "p4_r29_out/exports" / label
        name = "test_" + label
        result.update(dev=exports / ("dev.npz" if enc == "dcalignf" else "feats/dev.npz"),
                      train_ir=exports / "train_ir.npz", seal=root / f"p4_r29_out/sealed/{label}.json",
                      test=root / f"p4_r30_out/sealed_test/{name}/{name}.npz", reference=None)
    elif enc != "mlm2":
        raise ValueError(enc)
    return {k: str(v) if isinstance(v, Path) else v for k, v in result.items()}


def command(c, seed, fit, dest, methods, script="r19_variants", fixed=True, mixes=None,
            assigns=old.ASSIGN_SEEDS, cams=None, lam=False, extra=(), regression=None):
    args, _ = old.evaluation_commands(SimpleNamespace(code=CODE), c, seed, fit, dest, methods,
                                      mixes or old.MIXES, assigns, fixed=fixed, lam_curve=lam, cams=cams)
    path = TRANSFER / (script + ".py")
    args[args.index(str(TRANSFER / "r19_variants.py"))] = str(path)
    if c["guarded"]:
        args[args.index("--expect_sha") + 1] = old.sha256(path)
    if script == "r22_donor":
        args[args.index("--tag") + 1] = f"r22_s{seed}_f{fit}"
    if regression:
        args.extend(("--regress_against", regression))
    return list(map(str, [*args, *extra]))


def job(stage, ds, seed, fit, path, argv, **kw):
    return dict(stage=stage, ds=ds, seed=seed, fit=fit, path=str(path), argv=list(map(str, argv)), **kw)


def generalization(root, out):
    plan = []
    for ds in DATA:
        cameras = ds == "rgbnt"
        mixes = old.MIXES + (["Mcam1", "Mcam2"] if cameras else [])
        methods = list(dict.fromkeys(old.METHODS4 + old.METHODS1 + (old.METHODS2 if cameras else [])))
        for enc in ENCODERS[ds]:
            for seed in old.SEEDS:
                for fit in old.FITS:
                    c = cfg(root, enc, ds, seed, fit)
                    name = f"s{seed}_f{fit}"
                    dest = out / "T1" / enc / ds / name
                    extra = ["--nogate_rmax"]
                    if enc == "dcalignf":
                        extra.append("--fused_complete")
                    args = command(c, seed, fit, dest, methods, "r31_eval", enc == "mlm2",
                                   mixes, cams=c["cams"], extra=extra)
                    plan.append(job("T1", ds, seed, fit, dest, args, encoder=enc, reference=c["reference"]))
                    if enc != "mlm1":
                        continue
                    for variant in ("L1", "L2", "curve"):
                        dest = out / "T1b" / variant / ds / name
                        curve = variant == "curve"
                        opts = ["--const_curve", "--em_curve"] if curve else ["--link_space", variant]
                        args = command(c, seed, fit, dest, LINK + (["QE+EM"] if curve else []),
                                       "r31_eval", False, mixes, cams=c["cams"], lam=curve, extra=opts)
                        plan.append(job("T1b", ds, seed, fit, dest, args, encoder=variant))
    return plan


def early(c, seed, fit, path, kind):
    rule = "dmap" if kind == "dmap" else "constrained"
    unit = f"s{seed}_f{fit}"
    methods, prefix, script, extra = MAIN, "t_" + rule, "r15_test", []
    if kind == "const":
        methods, prefix, script = CONST, "c", "r17_const"
        extra = ["--fixed_selection", c["selection"], "--const_grid", *"0 0.05 0.1 0.2 0.25 0.5 0.75 1".split(),
                 "--const_curve", "--perq_ext", "--timing"]
    elif kind == "xcam":
        methods, prefix, script = ["B*", "QE-DBA", "QE+M", "QE+M-xcam"], "x", "r18_xcam"
        extra = ["--fixed_selection", c["selection"], "--item_cams", c["cams"], "--perq_ext"]
    elif not c["guarded"] and rule == "constrained":
        extra = ["--test_parts", 3, 6]
    entry = TRANSFER / (script + ".py")
    wrapper = [P4 / "r18/run_frozen.py", "--expect_sha", old.sha256(entry),
               "--log", path / "degenerate_fits.json", "--"] if c["guarded"] else []
    dev = Path(c["dev"])
    return [*PY, *wrapper, entry, "--b12", ".", "--feats", dev.parent, "--assign", "none", "--out", path,
            "--base", dev.stem, "--adapter", dev.stem, "--tag", f"{prefix}_{unit}",
            "--assign_seeds", *old.ASSIGN_SEEDS, "--mixes", *old.MIXES, "--skip_joint", "--methods", *methods,
            "--grid_preset", "v3", "--select_rule", rule, "--r_max", "0.999999", "--tie_break", "bstar",
            "--test_npz", c["test"], "--link_map", "train_lda", "--train_ir_npz", c["train_ir"],
            "--test_seed", fit, *extra]


def historic(root, target, rerun):
    """Keep the original set of methods per call. Only replace inputs and output roots."""
    rows = []
    for stage in DEPS:
        if stage in ("R17X", "X1"):
            continue
        small = stage.endswith("S0")
        scopes = (("rgbt",) if stage in ("R15", "R17", "R23T2") else
                  SCOPES[1:] if stage == "R18" else
                  ("rgbnt", "rgbnt_subset", "rgbnt_nested", "rgbnt_sparse") if stage == "R19S2" else
                  DATA if small or stage in ("R25", "R26") else SCOPES)
        for scope in scopes:
            ds = {"rgbnt_nested": "rgbnt_subset", "rgbnt_sparse": "rgbnt"}.get(scope, scope)
            for seed in old.SEEDS[:1] if small else old.SEEDS:
                for fit in old.FITS[:1] if small else old.FITS:
                    enc = "mlm1" if rerun or stage == "R19S4" else "s1" if stage == "R23T2" else "mlm2"
                    c = cfg(root, enc, ds, seed, fit)
                    if rerun and ds == "rgbnt_subset":
                        c["test"] = str(target / f"subset/s{seed}/rgbnt_testnov_s{seed}.npz")
                    unit = f"s{seed}_f{fit}"
                    parent = target / f"p4_r{stage[1:3]}_out"
                    if stage in ("R15", "R17", "R18"):
                        if ds == "rgbnt_subset":
                            parent /= "subset"
                        kinds = (["constrained"] + (["dmap"] if fit == 7001 else []) if stage == "R15"
                                 else ["const"] if stage == "R17" else ["constrained", "const"] +
                                 (["xcam"] if ds == "rgbnt" else []))
                        for kind in kinds:
                            d = parent / (kind if kind in ("const", "xcam") else "test/" + kind) / unit
                            rows.append(job(stage, scope, seed, fit, d, early(c, seed, fit, d, kind), encoder=enc))
                        continue
                    sub = {"R19S4": "mlm1/eval", "R23T2": "enc2/t2", "R25": "e", "R26": "e"}.get(
                        stage, stage[3:].lower())
                    d = parent / sub / scope / unit
                    options = {}
                    methods = old.METHODS1
                    if small:
                        if stage == "R19S0":
                            ref = target / ("p4_r17_out/const" if ds == "rgbt" else "p4_r18_out/const")
                            methods = ["B*", "QE-DBA", "QE+M"]
                        else:
                            ref = target / "p4_r19_out/s1" / ds
                            methods = donor.S0_METHODS
                            options.update(script="r22_donor")
                        options.update(mixes=["M0", "M4"], assigns=[7031], regression=ref / unit)
                    elif stage == "R19S1":
                        options.update(lam=True)
                    elif stage == "R19S2":
                        if scope in ("rgbnt", "rgbnt_subset"):
                            methods = old.METHODS2
                            cams = c["cams"] if scope == "rgbnt" else parent / f"s2/cameras/s{seed}/subset.npz"
                            options.update(mixes=old.MIXES + ["Mcam1", "Mcam2"], cams=cams)
                        else:
                            methods = old.METHODS_NESTED
                            options.update(extra=["--assign_nested_from", cfg(root, enc, "rgbnt", seed, fit)["test"]]
                                           if scope == "rgbnt_nested" else ["--max_per_id", 3, "--max_per_id_seed", 9101])
                    elif stage in ("R19S4", "R23T2"):
                        methods = old.METHODS4
                        options.update(fixed=False, extra=["--nogate_rmax"])
                    elif stage == "R22S1":
                        methods = donor.S1_METHODS
                        options.update(script="r22_donor")
                    elif stage in ("R25", "R26"):
                        methods = strata.METHODS if stage == "R25" else alloc.METHODS
                        extra = ["--r25_out", d / "records"]
                        if stage == "R26":
                            extra += ["--r25_methods", *methods, "--r25_fix", "--r26_alloc", "gmean", "perm",
                                      "--r26_permutations", 5, "--r26_seed_tag", f"r26-{scope}-s{seed}"]
                        options.update(script="r25_strata" if stage == "R25" else "r26_alloc",
                                       mixes=strata.MIXES, lam=True, extra=extra)
                    rows.append(job(stage, scope, seed, fit, d, command(c, seed, fit, d, methods, **options),
                                    encoder=enc))
    return rows


def redirect(row, path):
    before = row["path"]
    return dict(row, path=str(path), argv=[arg.replace(before, str(path)) for arg in row["argv"]])


def plans(root, out):
    history = historic(root, root, False)
    replay = historic(root, out / "T2", True)
    checks = []
    for stage in DEPS:
        group = [r for r in history if r["stage"] == stage]
        if not group:
            continue
        # The native S4 and T2 controls have no historical MLM2 counterpart.
        def cost(r):
            args = r["argv"]
            method_count = args.index("--grid_preset") - args.index("--methods") - 1
            return (r["ds"] != "rgbnt_subset", r["ds"] == "rgbt", "--test_parts" in args,
                    method_count, r["seed"], r["fit"])
        first = min(group, key=cost)
        check = redirect(first, out / "rebuild" / stage)
        checks.append(dict(check, reference=first["path"]))
    return dict(main=generalization(root, out), history=history, replay=replay, checks=checks)


def preparations(root, target):
    rows = []
    for seed in old.SEEDS:
        c = cfg(root, "mlm1", "rgbnt", seed, 7001)
        sub = target / f"subset/s{seed}"
        path = sub / f"rgbnt_testnov_s{seed}.npz"
        rows.append(job("R18", "rgbnt", seed, None, sub,
                        [*PY, P4 / "r18/r18_subset.py", "--input", c["test"], "--overlap",
                         CODE / "splits/rgbnt201_overlap.json", "--output", path]))
        cams = target / f"p4_r19_out/s2/cameras/s{seed}"
        rows.append(job("R19S2", "rgbnt", seed, None, cams,
                        [*PY, P4 / "r19/driver.py", "subset-cams", "--full", c["test"], "--subset",
                         path, "--cams", c["cams"], "--output", cams / "subset.npz"]))
    return rows


def statistics(root, target, replay=True):
    """Run original readers against an isolated mirror of the historical layout."""
    commands = {stage: [] for stage in DEPS}

    def add(stage, entry, *args):
        commands[stage].append(list(map(str, [*PY, P4 / entry, *args])))

    def folder(n):
        return target / f"p4_r{n}_out"

    def archives(ds, seeds):
        result = []
        for s in seeds:
            c = cfg(root, "mlm1" if replay else "mlm2", ds, s, 7001)
            test = c["test"]
            if ds == "rgbnt_subset" and replay:
                test = target / f"subset/s{s}/rgbnt_testnov_s{s}.npz"
            result.append(f"s{s}={c['dev']},{test}")
        return result

    def verdict(stage, ds, parent, output, es="test", seeds=old.SEEDS, fits=old.FITS):
        runs = [f"s{s}=" + ",".join(str(parent / f"s{s}_f{f}") for f in fits) for s in seeds]
        add(stage, "transfer/judge_test.py", "--runs", *runs, "--qraw", *archives(ds, seeds),
            "--evalset", es, "--out", output, *([] if es == "test" else ["--no_claims"]))

    def constant(stage, directory, baseline, output):
        add(stage, "transfer/r17_judge.py", "--r17_root", directory, "--r15_root", baseline,
            "--seeds", *old.SEEDS, "--fits", *old.FITS, "--expect_script_sha",
            old.sha256(TRANSFER / "r17_const.py"), "--out", output)

    base = folder(15) / "test/constrained"
    for seeds, suffix in ((old.SEEDS[:2], ""), (old.SEEDS, "3")):
        for rule, es in (("constrained", "test"), ("dmap", "test"), ("constrained", "p3"), ("constrained", "p6")):
            name = rule if es == "test" else es
            verdict("R15", "rgbt", folder(15) / "test" / rule, folder(15) / f"verdict{suffix}_{name}.json",
                    es, seeds, old.FITS[:1] if rule == "dmap" else old.FITS)
    add("R17", "transfer/r17_check_archives.py", "--pairs", *archives("rgbt", old.SEEDS),
        "--assign_seeds", *old.ASSIGN_SEEDS, "--json", folder(17) / "archives.json")
    add("R17", "transfer/r17_reagg_r15.py", "--r15_root", base, "--qraw", *archives("rgbt", old.SEEDS),
        "--fits", *old.FITS, "--json", folder(17) / "reagg_r15.json")
    constant("R17", folder(17) / "const", base, folder(17) / "report_const.json")
    add("R17X", "r31/replay/r17x_readout.py", "--r17_root", folder(17) / "const",
        "--out", target / "p4_r17x/r17x_report.json")
    r = folder(18)
    judges, constants, cells, runners = [], [], [], []
    for label, ds, parent in (("full", "rgbnt", r), ("subset", "rgbnt_subset", r / "subset")):
        baseline = parent / "test/constrained"
        dest, con = r / f"verdict_{label}.json", r / f"report_const_{label}.json"
        add("R18", "transfer/r17_check_archives.py", "--pairs", *archives(ds, old.SEEDS),
            "--assign_seeds", *old.ASSIGN_SEEDS, "--json", r / f"archives_{label}.json")
        verdict("R18", ds, baseline, dest)
        constant("R18", parent / "const", baseline, con)
        add("R18", "r18/driver_support.py", "reports", dest, con)
        judges.append(f"{label}={dest}")
        constants.append(f"{label}={con}")
        cells.append(f"{label}={baseline}")
        runners.extend([cells[-1], f"{label}={parent / 'const'}"])
    xcam = r / "report_xcam.json"
    add("R18", "transfer/r18_xcam_judge.py", "--xcam_root", r / "xcam", "--r15_root", r / "test/constrained",
        "--seeds", *old.SEEDS, "--fits", *old.FITS, "--expect_script_sha", old.sha256(TRANSFER / "r18_xcam.py"),
        "--out", xcam)
    add("R18", "r18/driver_support.py", "reports", xcam)
    add("R18", "r18/workflow.py", "selection", "--full", r / "test/constrained", "--subset",
        r / "subset/test/constrained", "--out", r / "selection_equal.json")
    add("R18", "r18/r18_exact.py", "--judge", *judges, "--r17", *constants, "--xcam", xcam, "--cells", *cells,
        "--runner_roots", *runners, f"full={r / 'xcam'}", "--seeds", *old.SEEDS, "--out", r / "R18J.txt",
        "--core_out", r / "R18J_core.txt", "--selection_equal", f"subset={r / 'selection_equal.json'}",
        "--judge_exit_status", "full=0", "subset=0")
    for phase in ("S1", "S2", "S4"):
        add("R19" + phase, "r19/r19_judge.py", "--stage", phase, "--root", folder(19),
            "--out_dir", folder(19) / "reports" / phase)
    add("R22S1", "r22/r22_judge.py", "--stage", "S1", "--root", folder(22), "--out_dir", folder(22) / "reports/S1")
    units = folder(19) / "mlm1/eval/rgbt" if replay else folder(23) / "enc2/t2/rgbt"
    add("R23T2", "r23/r23_judge.py", "--root", target, "--units", units, "--original", folder(22) / "s1/rgbt",
        "--out", folder(23) / "reports/T2")
    commands["X1"] = [[*PY, "-m", "tools.p4.r31.replay", str(target)]]
    for n, name in ((25, "strata_agg"), (26, "alloc_agg")):
        add(f"R{n}", f"r{n}/{name}.py", "--plan", folder(n) / "plan.json", "--out", folder(n) / "reports",
            *(["--quiet"] if n == 26 else []))
    return commands


def analysis_plan(stage, rows, target):
    from tools.p4.r23.r10_exchange import SCOPES as sources
    units = []
    for row in rows:
        ds, s, f = row["ds"], row["seed"], row["fit"]
        name = f"s{s}_f{f}"
        item = dict(scope=ds, seed=s, fit=f, directory=row["path"], commands=[row["argv"]])
        if stage == "R25":
            item.update(legacy=str(target / sources[ds][1] / name / f"r17_c_{name}_perq_ext.pkl"),
                        ctx=str(target / "p4_r19_out/s1" / ds / name / f"r17_r19_{name}_perq_ext.pkl"))
        else:
            item.update(archive=str(target / "p4_r25_out/e" / ds / name / "records"), label=f"r26-{ds}-s{s}")
        units.append(item)
    return dict(units=units, issues=[])


def array_compat():
    # NumPy 1.26 may expose a partial _core namespace after another pickle load.
    import importlib
    import numpy as np
    if np.__version__.startswith("1."):
        for name in ("numeric", "multiarray"):
            sys.modules.setdefault("numpy._core." + name, importlib.import_module("numpy.core." + name))


if __name__ == "__main__":
    array_compat()
    from tools.p4.r23 import r10_exchange
    base = Path(sys.argv[1])
    directory = base / "p4_r23_out/r10x"
    directory.mkdir(parents=True, exist_ok=True)
    r10_exchange.write(directory, r10_exchange.evaluate(base))
