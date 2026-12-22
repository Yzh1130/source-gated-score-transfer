"""Development stages with independent smoke runs and a shared GPU lock."""
import argparse
from contextlib import nullcontext
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

CODE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CODE))
from tools.p4.r19 import driver as shared
from tools.p4.r20 import driver as base
from tools.p4.r22.driver import exclusive
from tools.p4.r23 import stage_process as process, training
from tools.p4.r23.encoder_stages import export_commands
from tools.p4.r27 import driver as old
from utils.config import load_config_mapping

GPU = ("TL", "TD", "XL", "XD")
STAGES = ("PRE", "H", "S0", *GPU, "G", "E", "J")
DEPS = dict(TL=["PRE"], TD=["PRE"], XL=["TL"], XD=["TD"], G=["XL", "XD"],
            E=["S0", "XL", "XD"], J=["G", "E"])
PROTECTED = (*old.PROTECTED, "p4_r27_out")
FORBIDDEN_FLAGS, FORBIDDEN_INPUTS = old.FORBIDDEN_FLAGS, old.FORBIDDEN_INPUTS
validate_command = old.validate_command
PY = [sys.executable, "-B"]
TRANSFER = CODE / "tools/p4/transfer/r29_s1a.py"
OFFICIAL = "1ca105f668fb71352d888a6c1f37e0b382461d0d"


def module(name):
    return [*PY, "-m", "tools.p4.r29." + name]


def require(out, stage, smoke=False, encoder="all"):
    if smoke and stage not in (*GPU, "E", "S0"):
        raise ValueError("No smoke variant for " + stage)
    for dep in DEPS.get(stage, []):
        if stage == "E" and (dep, encoder) in (("XL", "dcalignf"), ("XD", "vitl")):
            continue
        parent = out.parent if smoke and dep == "PRE" else out
        status = parent / ("STATUS_" + dep)
        if (not status.is_file() or status.read_text().strip() != "COMPLETE"
                or (parent / f".driver_{dep}.lock").exists()):
            raise ValueError(f"{stage} requires {dep} COMPLETE")


def protected_snapshot(root):
    result = {}
    for name in PROTECTED:
        folder = root / name
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError("Invalid protected directory " + str(folder))
        for path in sorted(folder.rglob("*")):
            if path.is_symlink():
                raise ValueError("Redirected protected path " + str(path))
            if not path.is_file():
                continue
            stat = path.stat()
            # Never open held-out files, including generically named files below a split directory.
            held = re.search(r"(^|[/_.-])test(nov)?([/_.-]|$)", path.relative_to(root).as_posix(), re.I)
            if held or path.name in FORBIDDEN_INPUTS or path.suffix.lower() in (
                    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp") or stat.st_size > base.LARGE_LIMIT:
                result[str(path)] = dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns)
            else:
                result[str(path)] = dict(bytes=stat.st_size, sha256=shared.sha256(path))
    return result


class Runner(old.Runner):
    def __init__(self, root, stage, par, min_free_gb, smoke=False):
        self.root, self.code = root, CODE
        self.stage, self.smoke = stage, smoke
        self.out = root / "p4_r29_out" / ("smoke" if smoke else "")
        self.checks = self.out / "checks"
        self.par = par if stage == "E" and not smoke else 1
        self.min_free_gb = min_free_gb
        self.started_at, self.started_clock = shared.now_iso(), time.perf_counter()
        self.disk_start_gb = self.check_disk()
        self.guard_lock, self.dispatch_lock, self.event_lock = (threading.RLock() for _ in range(3))
        self.stop_event, self.first_error = threading.Event(), None
        self.events, self.records = [], {}
        self.commit = old.head(CODE)
        self.env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
                        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                        PYTHONPATH=os.pathsep.join([str(CODE), os.environ.get("PYTHONPATH", "")]))
        if stage not in GPU:
            self.env["CUDA_VISIBLE_DEVICES"] = "-1"
        sources = [CODE.parent / p for p in base.source_paths(CODE)]
        sources += [TRANSFER, TRANSFER.with_name("r27_s0.py"), Path(old.__file__), Path(process.__file__),
                    *Path(__file__).parent.glob("*.py"), Path(__file__).with_name("p4_r29.sh")]
        self.code_hashes = shared.files_of(sources)
        for key, digest in shared.FROZEN.items():
            if shared.sha256(CODE / key) != digest:
                raise ValueError("Frozen source changed " + key)
        self.before = protected_snapshot(root)
        shared.protected_baseline(self.checks / "protected.json", self.before)

    def guard(self):
        with self.guard_lock:
            if protected_snapshot(self.root) != self.before:
                error = ValueError("Protected output changed")
                self.fail(error)
                raise error


def jobs(encoder, smoke=False):
    datasets = ("rgbt",) if smoke or encoder == "dcalignf" else old.DATASETS
    return [(ds, s) for ds in datasets for s in (base.SEEDS[:1] if smoke else base.SEEDS)]


def s1(root, seed):
    return root / f"p4_r23_out/enc2/t1/s{seed}"


def mlm(root, ds, seed):
    directory = root / "p4_r19_out/mlm1"
    label = f"{ds}_s{seed}"
    configs = list((directory / "runs" / label).glob("*/*/configs.yaml"))
    if len(configs) != 1:
        raise ValueError("Expected one saved MLM1 config for " + label)
    return (directory / "configs" / label / "config.yaml", configs[0],
            directory / f"exports/{ds}_dev_s{seed}/export/metrics.tsv")


def reference(root):
    return root / "third_party/RGBT-PEDE"


def weights(encoder):
    return Path.home() / ".cache/clip" / ("ViT-L-14.pt" if encoder == "vitl" else "ViT-B-16.pt")


def data_files(path):
    from tools.p4.export_dev_records import _resolve_annotation
    cfg = load_config_mapping(path)
    root = training.dataset_root(cfg)["effective"] if cfg["dataset_name"] == "RGBT-PEDES" else cfg["root_dir"]
    return [_resolve_annotation(root, cfg["dataset_name"]), Path(cfg["dev_split_file"])]


def official_files(root):
    return [reference(root) / name for name in ("model/build.py", "model/feature_fusion.py",
            "utils/metrics.py", "utils/options.py", "train.py", "solver/build.py", "processor/processor.py")]


def images(recipe):
    from argparse import Namespace
    from tools.p4.export_train_ir_feats import prepare_metadata
    cfg = Namespace(**load_config_mapping(recipe))
    root = training.dataset_root(vars(cfg))["effective"] if cfg.dataset_name == "RGBT-PEDES" else cfg.root_dir
    cli = Namespace(config_file=recipe, dev_split_file=cfg.dev_split_file, root_dir=root, limit=None)
    meta = prepare_metadata(cli, cfg)
    for gallery in (meta["train_gallery"], meta["dataset"].val):
        for key in ("img_paths", "img_paths_t"):
            yield from map(Path, gallery[key])


def pre(r):
    from tools.p4.r23.encoder_cli import clean_metrics
    root = r.root
    files = {weights("vitl"), weights("dcalignf"), *training.stage_paths(root), *official_files(root)}
    for ds, seed in jobs("vitl"):
        recipe, saved, metric = mlm(root, ds, seed)
        files.update([recipe, saved, metric, *data_files(recipe), old.mlm1(root, ds, seed)["dev"]])
        if ds == "rgbnt":
            files.add(old.mlm1(root, ds, seed)["cams"])
        if seed == 101:
            files.update(images(recipe))
            files.update(map(Path, base.default_spec(root)["datasets"][ds]["101"].values()))
        clean_metrics(metric)
    for seed in base.SEEDS:
        directory = s1(root, seed)
        cfg = directory / "train/run/configs.yaml"
        files.update([cfg, directory / "train/run/last.pth", directory / "dev/export/metrics.tsv", *data_files(cfg)])
        clean_metrics(directory / "dev/export/metrics.tsv")
    config = load_config_mapping(cfg)
    training.records(training.dataset_root(config)["effective"], config["dev_split_file"], *training.stage_paths(root))
    validate_command([], files)
    rev = old.head(reference(root))
    record = dict(commit=r.commit, reference=str(reference(root)), reference_commit=rev,
                  gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.free,driver_version",
                                               "--format=csv"], text=True), python=sys.version,
                  versions={p: importlib.metadata.version(p) for p in ("torch", "torchvision", "numpy", "scipy")},
                  free_gb=r.check_disk(), inputs=shared.files_of(files), cpu_count=os.cpu_count())
    shared.save(r.checks / "pre.json", record)
    print(json.dumps(record, indent=2))
    if rev != OFFICIAL or shared.sha256(training.stage_paths(root)[0]) != training.NOCOLOR_SHA256:
        raise ValueError("Wrong reference or captions")
    from model.clip_model import _MODELS
    for key, choice in (("vitl", "ViT-L/14"), ("dcalignf", "ViT-B/16")):
        path = weights(key)
        if record["inputs"][str(path)]["sha256"] != _MODELS[choice].split("/")[-2]:
            raise ValueError("Invalid CLIP cache " + str(path))


def replace_script(cmd):
    cmd[cmd.index(TRANSFER.with_name("r27_s0.py"))] = TRANSFER
    if "--expect_sha" in cmd:
        cmd[cmd.index("--expect_sha") + 1] = shared.sha256(TRANSFER)


def regression(r):
    for ds in old.DATASETS:
        cfg = base.default_spec(r.root)["datasets"][ds]["101"]
        cams = None
        if ds == "rgbnt":
            u, cams = base.camera_unit(r, cfg, 101, "s0")
            shared.run_units(r, [u])
        dirs = []
        for variant in ("original", "plain"):
            name = f"s0/{ds}/{variant}"
            out = r.out / name
            cmd, paths = old.command_for(r, cfg, ds, 101, 2026, out,
                ["M4", "M4id"] + (["Mcam1"] if cams else []), [2026], cams, p0=True)
            if variant == "plain":
                replace_script(cmd)
            r.unit(name, out, paths, [cmd])
            dirs.append(out)
        old.compare(*dirs, ds + "_s101_split2026", "exact")
        for seed in base.SEEDS:
            recipe, saved, _ = mlm(r.root, ds, seed)
            name = f"s0/{ds}/config_s{seed}"
            out = r.out / name
            r.unit(name, out, [recipe, saved], [[*module("train_vitl"), "--recipe", recipe, "--seed", seed,
                                                 "--compare", saved, "--out", out]])


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def train(r, enc):
    for ds, seed in jobs(enc, r.smoke):
        name = f"train/{enc}_{ds}_s{seed}"
        out = r.out / name
        if enc == "vitl":
            recipe, _, _ = mlm(r.root, ds, seed)
            inputs = [recipe, weights(enc), *data_files(recipe)]
            cmd = [*module("train_vitl"), "--recipe", recipe, "--seed", seed, "--out", out]
            smoke = r.out / "smoke/train/vitl_rgbt_s101/training.json"
            if not r.smoke and smoke.is_file() and read(smoke)["checkpoint"]:
                cmd.append("--checkpoint")
        else:
            source = s1(r.root, seed) / "train/run"
            cfg = source / "configs.yaml"
            inputs = [cfg, source / "last.pth", weights(enc), *training.stage_paths(r.root), *data_files(cfg)]
            cmd = [*module("dcalign_f"), "--source", source, "--seed", seed, "--root", r.root, "--run", out / "run"]
        r.unit(name, out, inputs, [cmd + (["--smoke"] if r.smoke else [])])
        if r.smoke:
            record = out / ("training.json" if enc == "vitl" else "run/train_record.json")
            print(read(record) if record.exists() else "DCAlign-F 不进主表")


def export(r, enc):
    for ds, seed in jobs(enc, r.smoke):
        label = f"{enc}_{ds}_s{seed}"
        parent = r.out / "train" / label
        run = Path(read(parent / "training.json")["run"]) if enc == "vitl" else parent / "run"
        if (run / "nonfinite.json").exists():
            print(label, "DCAlign-F 不进主表")
            continue
        weight, cfg = run / "last.pth", run / "configs.yaml"
        name = "exports/" + label
        out = r.out / name
        if enc == "vitl":
            config = load_config_mapping(cfg)
            commands, dev = export_commands(run, config, "dev", out, "dev")
            commands.append([*PY, CODE / "tools/p4/export_train_ir_feats.py", "--checkpoint", weight,
                             "--config_file", cfg, "--root_dir", config["root_dir"], "--dev_split_file",
                             config["dev_split_file"], "--verify_dev_npz", dev, "--output", out / "train_ir.npz",
                             "--device", "cuda"])
        else:
            commands = [[*module("export_fused"), "--split", "dev", "--run", run, "--out", out]]
        r.unit(name, out, [weight, cfg, weights(enc), *data_files(cfg)], commands)
        shared.save(r.out / "sealed" / (label + ".json"), shared.files_of([weight, cfg]))


def plan(r, enc):
    units = []
    prefix = "e/" + enc
    for ds, seed in jobs(enc, r.smoke):
        label = f"{enc}_{ds}_s{seed}"
        if (r.out / "train" / label / "run/nonfinite.json").exists():
            continue
        directory = r.out / "exports" / label
        cfg = dict(dev=directory / ("dev.npz" if enc == "dcalignf" else "feats/dev.npz"),
                   train_ir=directory / "train_ir.npz", selections=[])
        cams, dep = None, ()
        if ds == "rgbnt":
            cfg["cams"] = old.mlm1(r.root, ds, seed)["cams"]
            camera, cams = base.camera_unit(r, cfg, seed, prefix)
            units.append(camera)
            dep = (camera.name,)
        for split in (base.SPLITS[:1] if r.smoke else base.SPLITS):
            mixes = ["M4", "M4id"] if r.smoke else old.MIXES.copy()
            if cams:
                mixes += ["Mcam1"] if r.smoke else ["Mcam1", "Mcam2"]
            name = f"{prefix}/{ds}/s{seed}_split{split}"
            folder = r.out / name
            cmd, inputs = old.command_for(r, cfg, ds, seed, split, folder / "main/eval", mixes,
                                          base.ASSIGNS[:1] if r.smoke else base.ASSIGNS, cams)
            replace_script(cmd)
            cmd.remove("--b2a")
            cmd.remove("--frontend_grid_s0")
            if enc == "dcalignf":
                cmd.append("--fused_complete")
            units.append(shared.Unit(name, folder, inputs, [cmd], dict(mixes=mixes), dep))
    return units


def execute(r, encoder):
    if r.stage == "PRE":
        pre(r)
    elif r.stage == "H":
        out = r.out / "hook"
        r.unit("hook", out, official_files(r.root), [[*module("hookcheck"), "--reference", reference(r.root),
                                                    "--output", out / "result.json"]])
        print(read(out / "result.json"))
    elif r.stage == "S0":
        regression(r)
    elif r.stage in GPU:
        (train if r.stage.startswith("T") else export)(r, "vitl" if r.stage.endswith("L") else "dcalignf")
    elif r.stage == "E":
        names = ("vitl", "dcalignf") if encoder == "all" else (encoder,)
        shared.run_units(r, [unit for enc in names for unit in plan(r, enc)])
    else:
        from tools.p4.r29 import s1a_judge as report
        if r.stage == "G":
            report.gates(r.root, r.out)
        else:
            report.summary(r.out)


def dispatch(out, label, task):
    if os.name == "nt":
        os.environ["R27_DETACH"] = os.environ.get("R29_DETACH", "0")
        return old.dispatch(out, label, task)
    if os.environ.get("R29_DETACH") == "1" and process.GATE not in os.environ:
        os.environ["R23_DETACH"] = "1"
    else:
        os.environ.pop("R23_DETACH", None)
    return process.dispatch(out, label, task, exclusive, Path(__file__).with_name("p4_r29.sh"))


def status(out):
    print("free_bytes", shutil.disk_usage(out.parent).free)
    for stage in STAGES:
        for smoke in (False, True):
            folder = out / ("smoke" if smoke else "")
            path = folder / ("STATUS_" + stage)
            label = stage + ("_smoke" if smoke else "")
            pid = process.read_pid(out / "logs" / (label + ".pid"))
            if not smoke or pid or path.exists():
                print(label, path.read_text().strip() if path.exists() else "idle", pid, process.is_live(pid))
    return 0


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--root", type=Path, default="/root/autodl-tmp")
    parser.add_argument("--stage", required=True, choices=(*STAGES, "STATUS"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--par", type=shared.positive_integer, default=1)
    parser.add_argument("--min_free_gb", type=shared.minimum_free, default=10.)
    parser.add_argument("--encoder", choices=("all", "vitl", "dcalignf"), default="all")
    args = parser.parse_args()
    root, stage = args.root.resolve(), args.stage
    base_out = root / "p4_r29_out"
    out = base_out / ("smoke" if args.smoke else "")
    if any(p.resolve() != p for p in [base_out, base_out / "logs", out]):
        raise ValueError("Output path redirected")
    if stage == "STATUS":
        return status(base_out)
    out.mkdir(parents=True, exist_ok=True)
    label = stage + ("_smoke" if args.smoke else "")

    def task():
        with shared.stage_lock(out, stage, old.head(CODE)), (
                exclusive(base_out / ".gpu.lock") if stage in GPU else nullcontext()):
            flag = out / ("STATUS_" + stage)
            flag.write_text("RUNNING\n")
            try:
                require(out, stage, args.smoke, args.encoder)
                runner = Runner(root, stage, args.par, args.min_free_gb, args.smoke)
                if stage in GPU:
                    info = read(base_out / "checks/pre.json")
                    cache = weights("vitl" if stage.endswith("L") else "dcalignf")
                    if runner.commit != info["commit"] or shared.sha256(cache) != info["inputs"][str(cache)]["sha256"]:
                        raise ValueError("Code or CLIP cache changed since PRE")
                try:
                    execute(runner, args.encoder)
                finally:
                    runner.guard()
                shared.save(runner.checks / (stage + ".json"), dict(commit=runner.commit,
                            seconds=time.perf_counter()-runner.started_clock, units=runner.records))
                if stage == "E" and args.encoder != "all":
                    flag.write_text("PARTIAL\n")
                else:
                    flag.write_text("COMPLETE\n")
                return 0
            except BaseException:
                flag.write_text("STOPPED\n")
                raise
    return dispatch(base_out, label, task)


if __name__ == "__main__":
    raise SystemExit(main())
