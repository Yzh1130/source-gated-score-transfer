"""Byte-level inventory and immutable protocol. No array deserialization here."""
import datetime
import hashlib
import json
import os
from pathlib import Path

from tools.p4.r19 import driver as old
from tools.p4.r31 import replay as spec


def allowed(path):
    path = Path(path)
    for p in (path, path.resolve()):
        if any(part.lower().startswith("test_b1_") for part in p.parts):
            raise ValueError("B1 is outside this protocol")
    if path.is_symlink() or Path(os.path.abspath(path)) != path.resolve():
        raise ValueError(f"Redirected input {path}")
    return path


def read(path):
    return json.loads(allowed(path).read_text(encoding="utf-8"))


def sha(path):
    return old.sha256(allowed(path))


def digest(obj):
    return hashlib.sha256(old.canonical(obj)).hexdigest()


def fact(path):
    path = allowed(path)
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(path)
    return dict(bytes=path.stat().st_size, sha256=sha(path))


def methods():
    files = [spec.TRANSFER / (s + ".py") for s in spec.SCRIPTS]
    files += [spec.P4 / name for name in (
        "r18/run_frozen.py", "r18/xcam_core.py", "r19/core.py", "r22/core.py",
        "r25/common.py", "r25/record.py", "r26/record.py")]
    return {str(p): sha(p) for p in files}


def perimeter():
    files = set(spec.HERE.rglob("*.py")) | set(spec.HERE.rglob("*.sh"))
    for name in ("r18", "r19", "r22", "r23", "r25", "r26"):
        files.update((spec.P4 / name).glob("*.py"))
    files.update((spec.P4 / "r20/calib.py", spec.P4 / "r30/driver.py"))
    for name in ("judge_test", "r17_check_archives", "r17_reagg_r15", "r17_judge", "r18_xcam_judge"):
        files.add(spec.TRANSFER / (name + ".py"))
    fixed = methods()
    return {str(p): sha(p) for p in sorted(files) if str(p) not in fixed}


def option(argv, key):
    return argv[argv.index(key) + 1]


def sources(argv):
    paths = []
    if "--feats" in argv:
        paths.append(Path(option(argv, "--feats")) / (option(argv, "--base") + ".npz"))
    for flag in ("--test_npz", "--train_ir_npz", "--fixed_selection", "--item_cams", "--assign_nested_from",
                 "--overlap", "--input", "--full", "--subset", "--cams"):
        if flag in argv:
            paths.append(allowed(option(argv, flag)))
    return paths


def check_seal(row, path, inputs, checkpoint, config):
    if (row["exit_code"] != 0 or row["path"] != str(path) or
            row["checkpoint_sha256"] != inputs[str(checkpoint)]["sha256"] or
            row["config_sha256"] != inputs[str(config)]["sha256"] or
            any(row[k] != inputs[str(path)][k] for k in ("bytes", "sha256"))):
        raise ValueError(f"R30 seal mismatch: {path}")


def inventory(root, plan):
    out = root / "p4_r31_out"
    manifest = root / "p4_r30_out/sealed_test/manifest.json"
    files = {manifest, spec.CODE / "splits/rgbnt201_overlap.json"}
    checks, optional = [], {}
    for row in plan["main"] + plan["replay"] + plan["checks"] + plan["prepare"]:
        for p in sources(row["argv"]):
            if not p.is_relative_to(out):
                files.add(p)
        if "--regress_against" in row["argv"]:
            parent = Path(option(row["argv"], "--regress_against"))
            if not parent.is_relative_to(out):
                optional[str(parent)] = row["stage"]
        if row.get("reference"):
            optional[row["reference"]] = row["stage"]
    # Archive references with no known location are isolated to the affected reconstruction.
    unavailable = {}
    for parent, stage in optional.items():
        try:
            files.add(old.unique(allowed(parent), "*_cells.csv"))
        except ValueError:
            if stage == "T1":
                raise
            unavailable.setdefault(stage, []).append(parent)
    for s in old.SEEDS:
        files.add(Path(spec.cfg(root, "s1", "rgbt", s, 7001)["checkpoint"]))
        files.add(root / f"p4_r18_out/exports/r201_test_s{s}/item_meta.json")
        for ds in spec.DATA:
            for enc in set(spec.ENCODERS[ds]) & {"dcalignf", "vitl"}:
                c = spec.cfg(root, enc, ds, s, 7001)
                seal = Path(c["seal"])
                identity = read(seal)
                by_name = {Path(p).name: allowed(p) for p in identity}
                run = root / f"p4_r29_out/train/{enc}_{ds}_s{s}"
                ck, config = by_name["last.pth"], by_name["configs.yaml"]
                if len(identity) != 2 or ck.parent != config.parent or not ck.is_relative_to(run):
                    raise ValueError(f"Unexpected seal {seal}")
                files.update([seal, ck, config])
                checks.append((identity, Path(c["test"]), ck, config))
    missing = [str(p) for p in sorted(files) if not allowed(p).is_file()]
    if missing:
        raise FileNotFoundError(missing)
    facts = {str(p): fact(p) for p in sorted(files)}
    sealed = read(manifest)["units"]
    for identity, path, ck, config in checks:
        if any(facts[p] != value for p, value in identity.items()):
            raise ValueError(f"R29 seal mismatch: {ck}")
        check_seal(sealed[path.stem], path, facts, ck, config)
    return facts, unavailable


def proposal(root, head):
    out = root / "p4_r31_out"
    plan = spec.plans(root, out)
    plan.update(prepare=spec.preparations(root, out / "T2"),
                reports=spec.statistics(root, out / "T2"))
    inputs, missing = inventory(root, plan)
    return dict(route="fallback_A", method_changed=False, git_head=head, methods=methods(),
                protocol=dict(frontend="QE-DBA", gate="src2N", link_map="train_lda", grid_preset="v3",
                              select_rule="constrained", tie_break="bstar", r_max="0.999999",
                              fit_seeds=old.FITS, assign_seeds=old.ASSIGN_SEEDS, mixes=old.MIXES,
                              camera_mixes=["Mcam1", "Mcam2"], method_lists=[old.METHODS1, old.METHODS2, old.METHODS4],
                              qe_kd=[1, 2, 3, 5, 8], qe_kq=[0, 2, 3, 5, 10, 20],
                              qe_beta=[.1, .2, .3, .6, 1, 1.5, 2.5], qe_kq_zero_beta=0, qe_alpha=3,
                              wccn_shrink=.5, evaluation_fold=0, min_fit_delta_r1=-.5,
                              lam_grid=[i / 10 for i in range(11)], const_grid=[0, .05, .1, .2, .25, .5, .75, 1]),
                plan=plan, inputs=inputs, unavailable=missing)


def publish(out, data):
    path = out / "freeze.json"
    if path.exists() or (out / ".sealed_opened").exists():
        locked(out)
        if sha(path) != digest(data):
            raise ValueError("Cannot replace an existing protocol")
    else:
        old.save(path, data)
        old.save(out / "freeze.lock.json", dict(sha256=sha(path)))
    return sha(path)


def locked(out, verify_inputs=False):
    path = out / "freeze.json"
    stamp = sha(path)
    if read(out / "freeze.lock.json")["sha256"] != stamp:
        raise ValueError("Freeze digest changed")
    data = read(path)
    marker = out / ".sealed_opened"
    if marker.exists() and read(marker)["sha256"] != stamp:
        raise ValueError("Opening record differs")
    if methods() != data["methods"]:
        raise ValueError("Frozen method changed")
    for path, expected in data["inputs"].items():
        if verify_inputs and fact(path) != expected:
            raise ValueError(f"Input changed: {path}")
        allowed(path)
    return data


def mark_open(out):
    locked(out)
    marker = out / ".sealed_opened"
    if not marker.exists():
        with marker.open("xb") as f:
            f.write(old.canonical(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                       sha256=sha(out / "freeze.json"))))


def check_cli(args):
    paths = [args.test_npz, args.train_ir_npz, args.fixed_selection, args.item_cams, args.assign_nested_from,
             args.assign, args.regress_against,
             Path(args.feats) / (args.base + ".npz"), Path(args.feats) / (args.adapter + ".npz")]
    for item in filter(None, paths):
        path = allowed(Path(item).absolute())
        # Direct evaluation of real archives must match a command frozen by FZ.
        official = next((p for p in path.parents if p.name in {
            "p4_r15_out", "p4_r18_out", "p4_r19_out", "p4_r23_out", "p4_r30_out"}), None)
        if official and item == args.test_npz:
            import sys
            out = official.parent / "p4_r31_out"
            data = locked(out)
            if os.environ.get("STAGE") not in ("T1", "T1b"):
                raise ValueError("Invalid evaluation stage")
            if not any(row["stage"] == os.environ["STAGE"] and
                       row["argv"][row["argv"].index("--b12"):] == sys.argv[1:]
                       for row in data["plan"]["main"]):
                raise ValueError("Command not in freeze")
        if "sealed_test" in path.parts:
            out = path.parents[3] / "p4_r31_out"
            data = locked(out)
            if (not (out / ".sealed_opened").is_file() or str(path) not in data["inputs"]
                    or data["inputs"][str(path)] != fact(path) or os.environ.get("STAGE") != "T1"):
                raise ValueError("Sealed archive unavailable")
