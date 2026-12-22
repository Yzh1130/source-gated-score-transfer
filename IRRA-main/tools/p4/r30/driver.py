"""Serial Stage 3 preparation. Only XT workers open feature arrays."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid

CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE))
from tools.p4.r19 import driver as shared
from tools.p4.r22.driver import exclusive
from tools.p4.r23 import stage_process as process
from tools.p4.r28 import driver as b1
from tools.p4.r29 import driver as stage1
from utils.config import load_config_mapping

PROTECTED = stage1.PROTECTED
DATASETS = {"rgbt": "RGBT-PEDES", "rgbnt": "RGBNT201-PEDES"}
STAGES = ("PRE", "XT")


def read(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def digest(data):
    return hashlib.sha256(shared.canonical(data)).hexdigest()


def safe(path):
    if path.resolve() != path or path.is_symlink():
        raise ValueError("Redirected path")
    return path


def sealed(root):
    parent = safe(root / "p4_r30_out")
    for folder in ("checks", "logs"):
        safe(parent / folder)
    return safe(parent / "sealed_test")


def check_target(out, target):
    if (safe(out).name != "sealed_test" or out.parent.name != "p4_r30_out" or
            not safe(target).is_relative_to(out) or
            not re.fullmatch(r"test_[a-zA-Z0-9_]+\.npz", target.name)):
        raise ValueError("Invalid sealed destination")
    return target


def target_for(out, name):
    if not re.fullmatch(r"test_[a-zA-Z0-9_]+", name):
        raise ValueError("Invalid unit")
    return check_target(out, out / name / (name + ".npz"))


def fingerprint(path):
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(path)
    return dict(bytes=path.stat().st_size, sha256=shared.sha256(path))


def verify_seal(seal, checkpoint, config):
    actual = {str(p): fingerprint(p) for p in (checkpoint, config)}
    if read(seal) != actual:
        raise ValueError("Stage 1a seal mismatch")
    return actual


def recorded(path, parent):
    row = read(parent / "driver_run_record.json")
    if row["status"] != "complete":
        raise ValueError("Incomplete producer")
    expected = row["outputs"][str(path.relative_to(parent))]
    if (path.is_symlink() or not path.is_file() or path.stat().st_size != expected["bytes"]
            or not re.fullmatch("[0-9a-f]{64}", expected["sha256"])):
        raise ValueError("Producer output mismatch")
    return expected


def archive_path(root, ds, seed):
    label = f"{ds}_test_s{seed}"
    return root / "p4_r19_out/mlm1/feats" / label / (label + ".npz")


def archive_record(root, ds, seed):
    # Do not open the archive during PRE. Cross-check the producer's digest
    # with existing consumer manifests. XT verifies the actual bytes.
    path = archive_path(root, ds, seed)
    row = recorded(path, path.parent)
    if path.stat().st_mtime_ns > (path.parent / "driver_run_record.json").stat().st_mtime_ns:
        raise ValueError("Archive changed after packing")
    for fit in shared.FITS:
        manifest = root / f"p4_r19_out/mlm1/eval/{ds}/s{seed}_f{fit}/manifest.json"
        if manifest.exists() and read(manifest)["inputs"][str(path)] != row:
            raise ValueError("Inconsistent historical archive fingerprints")
    return row


def training_status(folder, ds, recipe, seed):
    row = read(folder / "run_record.json")
    if (row["dataset"], row["recipe"], row["seed"], row["epochs"]) != (ds, recipe, seed, 60):
        raise ValueError("Wrong training cell")
    if row["status"] == "collapsed":
        return False
    if row["status"] != "complete" or not (folder / "last.pth").is_file():
        raise ValueError("Incomplete training")
    return True


def jobs():
    for ds in DATASETS:
        yield "xt0", ds, 101, None
    for kind in ("dcalignf", "vitl"):
        for ds, seed in stage1.jobs(kind):
            yield kind, ds, seed, None
    for ds, recipe, seed in b1.combinations(False):
        yield "b1", ds, seed, recipe


def inventory(root):
    from model.clip_model import _MODELS
    inputs, units = {}, []
    mlm = {ds: b1.reference(root, ds) for ds in DATASETS}
    for kind, ds, seed, recipe in jobs():
        suffix = ds + (f"_{recipe}" if recipe else "") + f"_s{seed}"
        name = f"test_{kind}_{suffix}"
        files, expected = {}, {}
        if kind == "b1":
            run = root / "p4_r28_out/t" / b1.label(ds, recipe, seed)
            files["record"] = run / "run_record.json"
            files["producer"] = run / "driver_run_record.json"
            expected["record"] = recorded(files["record"], run)
            if not training_status(run, ds, recipe, seed):
                for path in files.values():
                    inputs[str(path)] = fingerprint(path)
                if inputs[str(files["record"])] != expected["record"]:
                    raise ValueError("Changed training status")
                units.append(dict(unit=name, kind="collapsed",
                                  files={k: str(p) for k, p in files.items()},
                                  hashes={k: inputs[str(p)]["sha256"] for k, p in files.items()}))
                continue
            expected["checkpoint"] = recorded(run / "last.pth", run)
        elif kind == "xt0":
            run = mlm[ds]
            expected["checkpoint"] = recorded(run / "last.pth", run.parents[1])
        else:
            label = f"{kind}_{suffix}"
            parent = root / "p4_r29_out/train" / label
            if kind == "vitl":
                files["training"] = parent / "training.json"
                info = read(files["training"])
                run = Path(info["run"])
                if (info["seed"], info["epochs"]) != (seed, 60) or not safe(run).is_relative_to(parent):
                    raise ValueError("Unexpected training directory")
            else:
                run = parent / "run"
            files["seal"] = root / "p4_r29_out/sealed" / (label + ".json")
            seal = verify_seal(files["seal"], run / "last.pth", run / "configs.yaml")
            inputs.update(seal)
        files["checkpoint"] = run / "last.pth"
        files["config"] = (mlm[ds] if kind == "b1" else run) / "configs.yaml"
        if kind in ("xt0", "b1"):
            files["archive"] = archive_path(root, ds, seed)
            files["archive_record"] = files["archive"].parent / "driver_run_record.json"
            files["mlm_record"] = mlm[ds].parents[1] / "driver_run_record.json"
            expected["archive"] = archive_record(root, ds, seed)
            expected["config"] = recorded(files["config"], mlm[ds].parents[1])
        cfg = load_config_mapping(files["config"])
        choice = "ViT-L/14" if kind == "vitl" else "ViT-B/16"
        if (cfg["dataset_name"] != DATASETS[ds] or cfg["pretrain_choice"] != choice
                or cfg["train_seed"] != (101 if kind == "b1" else seed)
                or (kind == "dcalignf") != ("stage_two" in cfg)):
            raise ValueError("Configuration does not match export")
        data = Path(os.environ.get("RGBT_ROOT_DIR") or cfg["root_dir"]) if ds == "rgbt" else Path(cfg["root_dir"])
        files["annotation"], thermal = b1.data_files(data, ds)
        if not thermal.is_dir() or not (thermal.parent / "RGB").is_dir():
            raise FileNotFoundError("Gallery directories")
        partition = Path(cfg["dev_split_file"])
        local = b1.split_file(CODE, ds)
        if partition.is_file() and shared.sha256(partition) != shared.sha256(local):
            raise ValueError("Different split")
        files["partition"] = local
        files["clip"] = stage1.weights(kind)
        for role, path in files.items():
            if str(path) not in inputs:
                inputs[str(path)] = expected[role] if role == "archive" else fingerprint(path)
            if role in expected and inputs[str(path)] != expected[role]:
                raise ValueError("Source hash mismatch")
        hashes = {k: inputs[str(p)]["sha256"] for k, p in files.items()}
        if hashes["clip"] != _MODELS[choice].split("/")[-2]:
            raise ValueError("Wrong local CLIP weights")
        units.append(dict(unit=name, dataset=ds, seed=seed, kind=kind, recipe=recipe,
                          files={k: str(v) for k, v in files.items()}, hashes=hashes, data_root=str(data)))
    return dict(inputs=inputs, units=units)


def verify_inputs(job):
    for key, path in job["files"].items():
        if fingerprint(Path(path))["sha256"] != job["hashes"][key]:
            raise ValueError("Input changed since PRE")


def gallery_digest(job):
    # XT only. Pin the actual test pairs at the first check for each dataset,
    # and repeat in annotation order before every unit, including cache hits.
    annotation = Path(job["files"]["annotation"])
    pairs = []
    for row in read(annotation):
        if row.get("split") != "test":
            continue
        name = Path(row["file_path"]).name
        pairs.append((name, *(fingerprint(annotation.parent / folder / name)["sha256"]
                              for folder in ("RGB", "T"))))
    if not pairs:
        raise ValueError("Empty gallery")
    return digest(pairs)


def guard(root, checks):
    # Historical trees can contain unnamed held-out data. Compare metadata
    # without opening files. Each actual input has a separate digest check.
    snapshot = {}
    for name in PROTECTED:
        base = safe(root / name)
        if not base.is_dir():
            raise FileNotFoundError(base)
        for path in base.rglob("*"):
            if path.is_symlink():
                raise ValueError("Redirected protected path")
            if path.is_file():
                snapshot[str(path.relative_to(root))] = identity(path)
    shared.protected_baseline(checks / "protected.json", snapshot)


def pre(root, parent, commit):
    info = inventory(root)
    info.update(git_commit=commit, python=sys.version, disk_free=shutil.disk_usage(root).free,
                versions={p: importlib.metadata.version(p) for p in ("numpy", "torch", "torchvision")},
                gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                             "--format=csv,noheader"], text=True).strip())
    if not info["gpu"]:
        raise RuntimeError("Missing GPU")
    shared.save(parent / "checks/pre.json", info)
    return digest(info)


def command(root, name):
    return [sys.executable, "-B", "-m", "tools.p4.r30.test_export", "--root", str(root), "--unit", name]


def emit(unit, code, count=0, sha=""):
    print(json.dumps(dict(unit=unit, exit_code=code, count=count, sha256=sha)), flush=True)


def launch(job, cmd):
    env = dict(os.environ, STAGE="XT", R30_OWNER=str(os.getpid()), R30_JOB=digest(job),
               PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    child = subprocess.run(cmd, cwd=CODE, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    # Never forward worker streams. Accept only the final typed receipt.
    lines = child.stdout.splitlines()
    data = json.loads(lines[-1]) if lines else {}
    if child.returncode == 2 and job["kind"] == "xt0" and "worst" in data:
        rows = data["worst"]
        if len(rows) == 5 and all(type(i) is int and i >= 0 and math.isfinite(c) for i, c in rows):
            print(json.dumps({"unit": job["unit"], "worst": rows}), flush=True)
    count = data.get("count")
    if child.returncode or type(count) is not int or count <= 0:
        raise RuntimeError("Export failed")
    return count


def identity(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino]


def reusable(row, signature, path, verification):
    if not row or row.get("signature") != signature or row.get("exit_code") != 0:
        return False
    if row.get("receipt") != digest({k: v for k, v in row.items() if k != "receipt"}):
        return False
    if verification:
        return row.get("count", 0) > 0
    # Never re-open sealed arrays. Changed file identity invalidates reuse.
    return path.is_file() and not path.is_symlink() and row.get("identity") == identity(path)


def retire(out, folder):
    if folder.exists():
        stale = safe(out / "_stale")
        stale.mkdir(exist_ok=True)
        safe(folder).rename(stale / (folder.name + "_" + uuid.uuid4().hex))


def unit(root, job, rows, commit, execute=launch, galleries=None):
    out = sealed(root)
    name = job["unit"]
    path = target_for(out, name)
    folder = path.parent
    verify_inputs(job)
    cmd = command(root, name)
    gallery = None
    if galleries is not None and job["kind"] != "collapsed":
        gallery = gallery_digest(job)
        if galleries.setdefault(job["dataset"], gallery) != gallery:
            raise ValueError("Gallery changed within XT")
    signature = digest([commit, job, cmd, gallery])
    old = rows.get(name)
    verification = job["kind"] == "xt0"
    if job["kind"] != "collapsed" and reusable(old, signature, path, verification):
        return old
    retire(out, folder)
    if job["kind"] == "collapsed":
        return dict(unit=name, status="collapsed", signature=signature, count=0, exit_code=0,
                    record_sha256=job["hashes"]["record"])
    folder.mkdir()
    count = execute(job, cmd)
    row = dict(unit=name, signature=signature, command=cmd, exit_code=0, count=count,
               checkpoint_sha256=job["hashes"]["checkpoint"], config_sha256=job["hashes"]["config"],
               inputs=job["hashes"], gallery_sha256=gallery)
    if not verification:
        check_target(out, path)
        row.update(path=str(path), identity=identity(path), **fingerprint(path))
    if job["kind"] == "b1":
        record = read(Path(job["files"]["record"]))
        row["b1_config_sha256"] = digest({key: record[key] for key in (
            "dataset", "recipe", "seed", "epochs", "classes", "train_sha256", "weight_sha256")})
    row["receipt"] = digest(row)
    return row


def space(root, minimum):
    if shutil.disk_usage(root).free < minimum * 2**30:
        raise RuntimeError("Low disk space")


def xt(root, parent, commit, minimum):
    plan = read(parent / "checks/pre.json")
    if (read(parent / "STATUS_PRE") != dict(exit_code=0, sha256=digest(plan))
            or plan["git_commit"] != commit):
        raise ValueError("Repeat PRE")
    out = sealed(root)
    out.mkdir(exist_ok=True)
    manifest = safe(out / "manifest.json")
    previous = read(manifest)["units"] if manifest.exists() else {}
    rows = {job["unit"]: previous[job["unit"]] for job in plan["units"] if job["unit"] in previous}
    galleries = {}
    for job in plan["units"]:
        name = job["unit"]
        try:
            space(root, minimum)
            guard(root, parent / "checks")
            row = unit(root, job, rows, commit, galleries=galleries)
            rows[name] = row
            shared.save(manifest, dict(git_commit=commit, units=rows))
            shared.save(parent / "checks/progress.json", dict(unit=name, exit_code=0, count=row["count"],
                        sha256=row.get("sha256", row["signature"])))
            emit(name, 0, row["count"], row.get("sha256", row["signature"]))
        except Exception:
            shared.save(parent / "checks/progress.json", dict(unit=name, exit_code=1, count=0, sha256=""))
            emit(name, 1)
            raise
    return shared.sha256(manifest)


def status(out):
    for stage in STAGES:
        path = safe(out / ("STATUS_" + stage))
        live = process.is_live(process.read_pid(out / "logs" / (stage + ".pid")))
        data = read(path) if path.exists() else {}
        emit(stage, None if live else data.get("exit_code", -1), sha=data.get("sha256", ""))
        progress = safe(out / "checks/progress.json")
        if stage == "XT" and progress.is_file():
            row = read(progress)
            emit(row["unit"], row["exit_code"], row["count"], row["sha256"])


def dispatch(out, label, task):
    detach = os.environ.get("R30_DETACH", "0")
    if os.name == "nt":
        os.environ["R27_DETACH"] = detach
        return stage1.old.dispatch(out, label, task)
    os.environ["R23_DETACH"] = detach if process.GATE not in os.environ else "0"
    return process.dispatch(out, label, task, exclusive, Path(__file__).with_name("p4_r30.sh"))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--stage", required=True, choices=(*STAGES, "STATUS"))
    parser.add_argument("--root", type=Path, default="/root/autodl-tmp")
    parser.add_argument("--min_free_gb", type=shared.minimum_free, default=10.)
    args = parser.parse_args()
    root, stage = args.root.resolve(), args.stage
    parent = sealed(root).parent
    if stage == "STATUS":
        return status(parent)
    parent.mkdir(exist_ok=True)

    def task():
        commit = stage1.old.head(CODE)
        with exclusive(parent / ".stage.lock"), shared.stage_lock(parent, stage, commit):
            flag = safe(parent / ("STATUS_" + stage))
            shared.save(flag, dict(exit_code=None))
            if stage == "PRE":
                shared.save(safe(parent / "STATUS_XT"), dict(exit_code=-1))
            safe(parent / "checks/progress.json").unlink(missing_ok=True)
            try:
                space(root, args.min_free_gb)
                guard(root, parent / "checks")
                result = pre(root, parent, commit) if stage == "PRE" else xt(root, parent, commit, args.min_free_gb)
                guard(root, parent / "checks")
            except Exception:
                shared.save(flag, dict(exit_code=1))
                emit(stage, 1)
                return 1
            shared.save(flag, dict(exit_code=0, sha256=result))
            emit(stage, 0, sha=result)
            return 0

    return dispatch(parent, stage, task)


if __name__ == "__main__":
    raise SystemExit(main())
