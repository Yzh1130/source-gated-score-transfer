"""P0, T0, T1 and T2 orchestration under the R23 output root."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import uuid

from tools.p4.r19 import driver as r19
from tools.p4.r19 import r19_judge
from tools.p4.r23 import encoder_cli, resume, training


CODE = Path(__file__).resolve().parents[3]
P4 = CODE / "tools/p4"
STAGES = ("P0", "T0", "T1", "T2")
CPU = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
PY = (sys.executable, "-B")


def options(stage, env=os.environ):
    minimum = float(env.get("R23_MIN_FREE_GB", "12"))
    if not math.isfinite(minimum) or minimum < 0:
        raise ValueError("R23_MIN_FREE_GB must be finite and nonnegative")
    parallel = int(env.get("R23_PAR", "1")) if stage == "T2" else 1
    if parallel < 1:
        raise ValueError("R23_PAR must be a positive integer")
    return minimum, parallel


class Units(r19.Runner):
    """Reuse the frozen runner's unit contracts with R23 guarding and paths."""

    def __init__(self, outer, stage, minimum, parallel):
        self.root, self.out, self.code = outer.root, outer.out, CODE
        self.stage, self.par, self.min_free_gb = stage, parallel, minimum
        self.guard_lock, self.event_lock, self.dispatch_lock = (threading.RLock() for _ in range(3))
        self.stop_event = threading.Event()
        self.first_error, self.records, self.events = None, {}, []
        self.outer = outer
        self.commit = encoder_cli.git("rev-parse", "HEAD")
        self.handoff = None
        self.env = dict(os.environ, P4_ROOT=str(self.root), PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
                        PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(CODE), **{name: "1" for name in CPU})
        if stage in {"P0", "T2"}:
            self.env["CUDA_VISIBLE_DEVICES"] = "-1"
        self.code_hashes = r19.source_signature(CODE)
        files = sorted((P4 / "r23").glob("*.py")) + [
            CODE / rel for rel in ("train.py", "model/build.py", "model/dcalign_s1.py",
                                   "datasets/dcalign_text.py", "utils/options.py")]
        self.code_hashes.update({p.relative_to(CODE).as_posix(): r19.sha256(p) for p in files})

    def guard(self):
        with self.guard_lock:
            self.outer.guard()

    def inside(self, path):
        return training.inside(self.root, path)

    def _unit(self, name, directory, inputs, commands, parameters):
        if self.handoff is not None:
            return resume.completed(self, name, self.inside(directory), inputs, commands, parameters, self.handoff)
        return super()._unit(name, directory, inputs, commands, parameters)


def put_artifact(out, target, payload):
    if target.exists():
        if target.read_bytes() == payload:
            return
        old = out / "_stale" / ("artifact-" + uuid.uuid4().hex) / target.relative_to(out)
        old.parent.mkdir(parents=True)
        target.rename(old)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        stream.write(payload)


def json_artifact(out, target, payload):
    put_artifact(out, target, r19.canonical(payload))


def status_path(out, stage):
    return (out / "p0" if stage == "P0" else out) / f"STATUS_{stage}"


def finish(out, stage, error=None):
    content = "COMPLETE\n" if error is None else f"STOPPED\n{error}\n"
    if stage != "P0" and error is None:
        files = {}
        directories = [out / "enc2" / stage.lower(), out / "reports" / stage]
        if stage in {"T0", "T1"}:
            names = ("s101_smoke",) if stage == "T0" else tuple(f"s{seed}" for seed in r19.SEEDS)
            directories.extend(out / "enc2/configs" / name for name in names)
        for directory in directories:
            for path in sorted(directory.rglob("*")):
                if path.is_file() and (path.suffix in {".txt", ".csv", ".json", ".md", ".yaml", ".tsv", ".log"}
                                       or path.name == ".done"):
                    files[path.relative_to(out).as_posix()] = r19.sha256(path)
        value = "".join(f"{digest}  {path}\n" for path, digest in sorted(files.items()))
        put_artifact(out, out / f"DIGEST23_{stage}.txt", value.encode("utf-8"))
    put_artifact(out, status_path(out, stage), content.encode("utf-8"))


def p0(root, out, make_runner):
    minimum, _ = options("P0")
    checks = encoder_cli.Checks()
    outer = checks.probe("protected_baseline", "protected artifacts match the recorded baseline", make_runner,
                         summary=lambda _: "unchanged")
    report = encoder_cli.preflight(root, minimum)
    checks.probe("protected_final", "protected artifacts remain unchanged during P0", lambda: outer.guard(),
                 needs=("protected_baseline",), summary=lambda _: "unchanged")
    report["checks"] = [checks.rows["protected_baseline"], *report["checks"], checks.rows["protected_final"]]
    encoder_cli.summarize_preflight(report)
    json_artifact(out, out / "p0/report.json", report)
    put_artifact(out, status_path(out, "P0"), (report["status"] + "\n").encode("utf-8"))
    return encoder_cli.print_preflight(report)


def require_p0_status(out):
    status = status_path(out, "P0").read_text(encoding="utf-8").strip()
    if status == "PARTIAL_NO_GPU":
        raise ValueError("P0 is PARTIAL_NO_GPU. Start with a GPU and rerun P0 before T0 or T1.")
    if status != "COMPLETE":
        raise ValueError("P0 must pass before training")


def require_p0(runner, *, reuse=False):
    require_p0_status(runner.out)
    report = json.loads((runner.out / "p0/report.json").read_text(encoding="utf-8"))
    if (report["status"] != "COMPLETE" or not report["alignment"]["passed"]
            or (not reuse and report["commit"] != runner.commit)):
        raise ValueError("P0 is stale for this Git commit")
    if encoder_cli.git("status", "--porcelain=v1"):
        raise ValueError("DCAlign requires a clean working tree")
    if training.stage_paths(runner.root) != tuple(Path(report[key]) for key in ("no_color", "nouns")):
        raise ValueError("P0 no-color or noun-cache paths differ")
    if encoder_cli.input_facts(report["inputs"]) != report["inputs"]:
        raise ValueError("P0 inputs changed")
    return report


def train_command(runner, config, seed, smoke=False):
    # Preserve the base config's 60 epochs. Only the smoke invocation overrides the runtime epoch count.
    bootstrap = (
        "import os,runpy,sys;os.environ['TRAIN_SEED']=sys.argv.pop(1);"
        "os.environ['R23_TRAIN_SMOKE']=sys.argv.pop(1);"
        "script=sys.argv.pop(1);sys.argv[0]=script;runpy.run_path(script,run_name='__main__')"
    )
    command = [*PY, "-c", bootstrap, str(seed), "1" if smoke else "0", CODE / "train.py",
               "--config_file", config]
    if smoke:
        command += ["--num_epoch", "2"]
    return command


def derive_command(runner, base, config, run, seed, smoke=False):
    command = [*PY, P4 / "r23/training.py", "--root", runner.root, "--base", base, "--output", config,
               "--run", run, "--seed", str(seed), "--preflight", runner.out / "p0/report.json"]
    return command + (["--smoke"] if smoke else [])


def export_commands(run, base, split_name, output, name):
    export, packed, feats = (output / name for name in ("export", "packed", "feats"))
    archive = feats / (name + ".npz")
    commands = [
        [*PY, P4 / "export_eval_split.py", "--split", split_name, "--checkpoint", run / "last.pth",
         "--config_file", run / "configs.yaml", "--root_dir", base["root_dir"], "--dev_split_file",
         base["dev_split_file"], "--eval_degrade_seed", "2026", "--device", "cuda",
         "--save_modality_features", "--save_item_meta", "--output_dir", export],
        [*PY, P4 / "pack_feats.py", "--export_dirs", export, "--names", name, "--out_dir", packed],
        [*PY, P4 / "r18/workflow.py", "pack12", "--input", packed / (name + ".npz"), "--output", archive],
    ]
    return commands, archive


def evaluate_smoke(directory, archive):
    script = P4 / "transfer/r19_variants.py"
    # No official-test file or training-IR archive is available to this smoke command.
    return [*PY, script, "--b12", ".", "--feats", archive.parent, "--base", archive.stem,
            "--adapter", archive.stem, "--assign", "none", "--out", directory, "--tag", "r23_t0",
            "--split_seeds", "7001", "--assign_seeds", "7031", "--mixes", "M0", "M4", "--skip_joint",
            "--methods", "B*", "QE-DBA", "QE+M", "--grid_preset", "v3", "--select_rule", "constrained",
            "--eval_gallery", "full", "--r_max", "0.999999", "--tie_break", "bstar"]


def t0(runner):
    unit = runner.out / "enc2/t0/s101"
    legacy = (unit / "manifest.json").exists() or (unit / "run").exists()
    preparation = unit if legacy else unit / "preparation"
    prepared = not legacy and (preparation / ".done").is_file()
    p0_record = require_p0(runner, reuse=legacy or prepared)
    base_path = Path(p0_record["base"])
    base = training.stage_base(p0_record)
    p0_path = runner.out / "p0/report.json"
    run = preparation / "run"
    config_dir = runner.out / "enc2/configs/s101_smoke"
    config = config_dir / "config.yaml"
    derive = [derive_command(runner, base_path, config, run, 101, smoke=True)]
    commands, archive = export_commands(run, base, "dev", preparation, "dcalign_dev_s101_smoke")
    prepare = [train_command(runner, config, 101, smoke=True), *commands]
    inputs = [config, *p0_record["inputs"]]
    parameters = {"seed": 101, "epochs": 2, "dev_only": True}
    evaluation = unit / "evaluation"
    if legacy or prepared:
        proof = resume.compatible(p0_record["commit"], runner.commit)
        resume.completed(runner, "T0_config", config_dir, [base_path, p0_path], derive, None, proof)
    else:
        runner.unit("T0_config", config_dir, [base_path, p0_path], derive)
    if legacy:
        mkdir = [*PY, "-c", "from pathlib import Path;import sys;Path(sys.argv[1]).mkdir()", evaluation]
        summary = [*PY, P4 / "r23/encoder_cli.py", "--root", runner.root, "smoke-summary", "--unit", unit,
                   "--preflight", p0_path]
        legacy_command = evaluate_smoke(evaluation, archive) + ["--perq_ext"]
        evidence = resume.legacy_smoke(runner, unit, archive, inputs, [*prepare, mkdir, legacy_command, summary], proof)
    elif prepared:
        resume.completed(runner, "T0_prepare", preparation, inputs, prepare, parameters, proof)
        evidence = {"compatibility": proof, "files": r19.files_of([archive])}
    else:
        runner.unit("T0_prepare", preparation, inputs, prepare, parameters)
        evidence = {"files": r19.files_of([archive])}
    runner.env["CUDA_VISIBLE_DEVICES"] = "-1"
    runner.unit("T0_evaluation", evaluation, [archive],
                [evaluate_smoke(evaluation, archive)], {"engineering_smoke": True})
    report = resume.smoke_summary(preparation, p0_record["counts"])
    report["preparation_verification"] = evidence
    json_artifact(runner.out, unit / "smoke_summary.json", report)
    json_artifact(runner.out, runner.out / "reports/T0/smoke_summary.json", report)


def t1(runner):
    source = runner.out / "reports/T1/evaluation_inputs.json"
    previous = resume.read(source) if source.is_file() else None
    if previous and previous["commit"] != runner.commit:
        if status_path(runner.out, "T1").read_text(encoding="utf-8").strip() != "COMPLETE":
            raise ValueError("Cross-commit T1 reuse requires an existing COMPLETE run")
        runner.handoff = resume.compatible(previous["commit"], runner.commit)
    else:
        runner.handoff = None
    p0_record = require_p0(runner, reuse=runner.handoff is not None)
    references = {seed: encoder_cli.reference_metrics(runner.root, seed, encoder_cli.reference_metrics_location())
                  for seed in r19.SEEDS}
    base_path = Path(p0_record["base"])
    base = training.stage_base(p0_record)
    p0_path = runner.out / "p0/report.json"
    approved = {}
    for seed in r19.SEEDS:
        formal = runner.out / "enc2/t1" / f"s{seed}"
        reference, _ = references[seed]
        config_dir = runner.out / "enc2/configs" / f"s{seed}"
        config = config_dir / "config.yaml"
        train_unit = formal / "train"
        run = train_unit / "run"
        runner.unit(f"T1_config_{seed}", config_dir, [base_path, p0_path],
                    [derive_command(runner, base_path, config, run, seed)])
        runner.unit(f"T1_train_{seed}", train_unit, [config, *p0_record["inputs"]],
                    [train_command(runner, config, seed)], {"seed": seed, "epochs": 60})
        weight, runtime, train_record = (run / name for name in ("last.pth", "configs.yaml", "train_record.json"))
        check = formal / "health"
        runner.unit(f"T1_health_{seed}", check,
                    [weight, runtime, train_record, reference, p0_record["annotation"], p0_record["split"]],
                    [[*PY, P4 / "r23/encoder_cli.py", "--root", runner.root, "health",
                      "--checkpoint", weight, "--config", runtime, "--train-record", train_record,
                      "--expected", reference, "--output", check / "health.json"]])
        health = json.loads((check / "health.json").read_text(encoding="utf-8"))
        if not health["passed"]:
            raise ValueError(f"Seed {seed} failed the development R1 gate")
        approved[seed] = (formal, weight, runtime, check, health)
    # Keep official test exports behind all three clean-development health gates.
    evaluation_inputs = {}
    for seed, (formal, weight, runtime, check, health) in approved.items():
        files = {}
        for split_name in ("dev", "test"):
            output = formal / split_name
            commands, archive = export_commands(weight.parent, base, split_name, output, f"dcalign_{split_name}_s{seed}")
            runner.unit(f"T1_{split_name}_{seed}", output, [weight, runtime, check / "health.json",
                        p0_record["annotation"], p0_record["split"]], commands)
            files[split_name] = str(archive)
        train_ir_dir = formal / "train_ir"
        train_ir = train_ir_dir / "train_ir.npz"
        runner.unit(f"T1_train_ir_{seed}", train_ir_dir, [weight, runtime, files["dev"], p0_record["annotation"],
                                                         p0_record["split"]],
                    [[*PY, P4 / "export_train_ir_feats.py", "--checkpoint", weight, "--config_file", runtime,
                      "--output", train_ir, "--root_dir", base["root_dir"], "--dev_split_file",
                      base["dev_split_file"], "--verify_dev_npz", files["dev"], "--device", "cuda"]])
        files["train_ir"] = str(train_ir)
        evaluation_inputs[str(seed)] = {**files, "sha256": encoder_cli.input_facts(files.values()),
                                        "health": health}
    verified = {"commit": previous["commit"] if runner.handoff else runner.commit, "seeds": evaluation_inputs,
                "data_root": p0_record["data_root"], "alignment": p0_record["alignment"]}
    if runner.handoff:
        if verified != previous:
            raise ValueError("Reused T1 units do not match the original evaluation input record")
    else:
        json_artifact(runner.out, source, verified)


def plan_t2(runner, inputs):
    units = []
    for seed in r19.SEEDS:
        data = inputs[str(seed)]
        paths = [runner.inside(data[key]) for key in ("dev", "test", "train_ir")]
        if encoder_cli.input_facts(paths) != data["sha256"]:
            raise ValueError(f"Seed {seed} T1 archives changed")
        for fit in r19.FITS:
            directory = runner.out / "enc2/t2/rgbt" / f"s{seed}_f{fit}"
            command, provenance = r19.evaluation_commands(runner, data, seed, fit, directory, r19.METHODS4,
                                                          r19.MIXES, r19.ASSIGN_SEEDS, grid="v3", fixed=False,
                                                          extra=("--nogate_rmax",))
            units.append(r19.Unit(f"T2_s{seed}_f{fit}", directory, provenance, [command],
                                  {"seed": seed, "fit": fit, "fixed_selection": False}))
    return units


def t2(runner):
    if status_path(runner.out, "T1").read_text(encoding="utf-8").strip() != "COMPLETE":
        raise ValueError("T1 must finish before T2")
    source = runner.out / "reports/T1/evaluation_inputs.json"
    inputs = json.loads(source.read_text(encoding="utf-8"))
    if encoder_cli.git("status", "--porcelain=v1"):
        raise ValueError("T2 requires a clean working tree")
    proof = resume.compatible(inputs["commit"], runner.commit)
    original = runner.root / "p4_r22_out/s1/rgbt"
    from tools.p4.r23.r23_judge import reference_m0

    for seed in r19.SEEDS:
        reference_m0(original, seed)
    units = plan_t2(runner, inputs["seeds"])
    checked = runner.out / "enc2/t2/evaluation_inputs.json"
    json_artifact(runner.out, checked, {"source": str(source), "source_sha256": r19.sha256(source),
                                       "compatibility": proof, "seeds": inputs["seeds"]})
    r19.run_units(runner, units)
    directory = runner.out / "reports/T2"
    cells = runner.out / "enc2/t2/rgbt"
    runner.unit("T2_judge", directory, [source, checked, original, cells],
                [[*PY, P4 / "r23/r23_judge.py", "--root", runner.root, "--units", cells,
                  "--original", original, "--out", directory]])


def run(outer, stage):
    if stage in {"T0", "T1"}:
        require_p0_status(outer.out)
    minimum, parallel = options(stage)
    runner = Units(outer, stage, minimum, parallel)
    runner.check_disk()
    {"T0": t0, "T1": t1, "T2": t2}[stage](runner)
    runner.guard()
    finish(outer.out, stage)
