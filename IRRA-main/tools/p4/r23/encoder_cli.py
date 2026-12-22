"""Read-only DCAlign preflight and clean-gallery health/measurement commands."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

CODE = Path(__file__).resolve().parents[3]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from tools.p4.r19 import driver as r19
from tools.p4.r23 import training
from utils.config import load_config_mapping


def git(*args):
    return subprocess.check_output(["git", "-c", "core.quotepath=false", *args], cwd=CODE,
                                   text=True, encoding="utf-8").strip()


class Checks:
    def __init__(self):
        self.rows = {}

    def add(self, name, expected, actual, conclusion="passed"):
        self.rows[name] = dict(name=name, expected=expected, actual=actual, conclusion=conclusion)

    def probe(self, name, expected, operation, *, needs=(), summary=lambda value: value, accept=None):
        blocked = [dep for dep in needs if self.rows[dep]["conclusion"] != "passed"]
        if blocked:
            self.add(name, expected, {"blocked_by": blocked}, "blocked")
            return None
        try:
            value = operation()
            actual = summary(value)
            conclusion = "failed" if accept and not accept(value) else "passed"
            self.add(name, expected, actual, conclusion)
            return value
        except Exception as error:
            self.add(name, expected, error_info(error), "failed")
            return None


def error_info(error):
    return dict(type=type(error).__name__, error=str(error),
                **({"errno": error.errno} if isinstance(error, OSError) else {}))


def gpu_report():
    command = ["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,memory.free",
               "--format=csv,noheader,nounits"]
    try:
        result = subprocess.run(command, text=True, encoding="utf-8", errors="replace",
                                capture_output=True, timeout=10, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        def as_text(value):
            return value.decode("utf-8", "replace") if isinstance(value, bytes) else value

        return dict(available=False, devices=[], raw_error=error_info(error),
                    stdout=as_text(getattr(error, "stdout", None)),
                    stderr=as_text(getattr(error, "stderr", None)))
    rows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    error = (None if result.returncode == 0 and rows else
             {"error": "nvidia-smi returned no devices" if result.returncode == 0 else
                       f"nvidia-smi exited with code {result.returncode}"})
    return dict(available=error is None, devices=rows if error is None else [], returncode=result.returncode,
                stdout=result.stdout, stderr=result.stderr, raw_error=error)


def input_facts(paths):
    return {str(Path(path)): r19.sha256(path) for path in paths}


def summarize_preflight(report):
    report["failures"] = [row for row in report["checks"]
                          if row["name"] != "gpu" and row["conclusion"] != "passed"]
    report["status"] = ("STOPPED" if report["failures"] else
                        "COMPLETE" if report["gpu"]["available"] else "PARTIAL_NO_GPU")
    return report


P0_NO_GPU_EXIT = 3


def print_preflight(report):
    status = report["status"]
    if status == "COMPLETE":
        print("COMPLETE P0: all checks passed", flush=True)
        return 0
    if status == "PARTIAL_NO_GPU":
        print(f"PARTIAL_NO_GPU P0: GPU unavailable ({report['gpu']['raw_error']}); "
              "all other checks passed. Start with a GPU and rerun P0 before T0 or T1.", flush=True)
        return P0_NO_GPU_EXIT
    print("STOPPED P0: non-GPU checks did not pass:", file=sys.stderr, flush=True)
    for row in report["failures"]:
        print(f"  {row['name']} [{row['conclusion']}] actual={row['actual']} expected={row['expected']}",
              file=sys.stderr, flush=True)
    if not report["gpu"]["available"]:
        print(f"  gpu [unavailable] {report['gpu']['raw_error']}", file=sys.stderr, flush=True)
    return 1


def preflight(root, minimum, *, expected_sha=training.NOCOLOR_SHA256):
    from tools.p4.export_dev_records import _resolve_annotation, validate_dev_split
    from tools.p4.r23 import captions

    checks = Checks()
    checks.probe("worktree", "empty porcelain status", lambda: git("status", "--porcelain=v1"),
                 accept=lambda result: not result)
    branch = checks.probe("branch", "p4/r23-enc2", lambda: git("branch", "--show-current"),
                          accept=lambda name: name == "p4/r23-enc2")
    commit = checks.probe("head", "readable Git HEAD", lambda: git("rev-parse", "HEAD"))
    base_path = root / "p4_preexp/configs/p4/base_clean.yaml"
    base = checks.probe("base_yaml", "readable YAML mapping", lambda: load_config_mapping(base_path),
                        summary=lambda value: str(base_path))
    checks.probe("base_recipe", "reduced RGBT-PEDES CLIP ViT-B/16, recognized sampler, 60 epochs",
                 lambda: recipe_state(base), needs=("base_yaml",),
                 accept=lambda state: state["error"] is None)
    root_info = checks.probe("data_root", "existing RGBT dataset parent from RGBT_ROOT_DIR or recipe",
                             lambda: training.dataset_root(base), needs=("base_yaml",))
    available = checks.probe("disk", {"minimum_gib": minimum}, lambda: shutil.disk_usage(root).free,
                             accept=lambda size: size >= minimum * 1024**3)
    pretrained = checks.probe("clip", "existing CLIP pretrained checkpoint and matching SHA-256",
                               lambda: r19.pretrained_input(base_path, CODE), needs=("base_yaml",))
    no_color, nouns = training.stage_paths(root)
    reference = checks.probe("no_color", {"sha256": expected_sha},
                             lambda: captions.read_pinned(no_color, expected_sha),
                             summary=lambda value: dict(value[1], path=str(no_color), captions=len(value[0])))
    cache = checks.probe("noun_cache_file", "readable v2 cache with version metadata",
                         lambda: captions.load_noun_cache(nouns),
                         summary=lambda value: {key: value[key] for key in
                                                ("format", "annotation", "split", "spacy_version",
                                                 "model", "model_version")})
    mode = checks.probe("alignment_mode", "text or strict", training.caption_mode)
    annotation = checks.probe("annotation", "registered RGB/T directories and caption annotation",
                              lambda: _resolve_annotation(root_info["effective"]), needs=("data_root",),
                              summary=str)
    split = checks.probe("split_file", "readable frozen split file",
                         lambda: readable_split(base["dev_split_file"]), needs=("base_yaml",), summary=str)
    development = checks.probe("fixed_split", "annotation MD5, identity partition and recorded counts match",
                               lambda: validate_dev_split(annotation, split), needs=("annotation", "split_file"),
                               summary=lambda value: {key: value[key] for key in
                                                      ("n_train", "n_dev", "dev_records", "dev_captions",
                                                       "train_reduced_captions", "annotation", "split")})
    bound = checks.probe("reduced_captions", "complete reduced training identity and caption set",
                         lambda: captions.read_bound_captions(annotation, split), needs=("fixed_split",),
                         summary=lambda value: {"captions": len(value.reduced), "identities": len(value.train_ids)})
    alignment = checks.probe("caption_alignment", "category 4 at most 10%",
                             lambda: captions.align_reduced(bound, *reference, mode=mode)[1],
                             needs=("reduced_captions", "no_color", "alignment_mode"),
                             accept=lambda value: value["passed"])
    words = checks.probe("noun_cache_binding", "exact bound annotation/split digests and N0 keys",
                         lambda: captions.verify_nouns(cache, bound), needs=("noun_cache_file", "reduced_captions"),
                         summary=lambda value: {"unique_n0": len(value)})
    rows = checks.probe("reduced_training_rows", "nonblank sample for every reduced identity",
                        lambda: training.reduced_image_rows(annotation, bound, development),
                        needs=("reduced_captions",),
                        summary=lambda value: value[1])
    checks.probe("image_pairs", "all RGB/T files for reduced training samples present",
                 lambda: missing_images(rows[0]), needs=("reduced_training_rows",),
                 accept=lambda result: result["missing_count"] == 0)
    facts = checks.probe("input_fingerprints", "SHA-256 for all required inputs",
                         lambda: input_facts((base_path, annotation, split, no_color, nouns, pretrained["path"])),
                         needs=("base_yaml", "annotation", "split_file", "no_color", "noun_cache_file", "clip"))
    gpu = gpu_report()
    checks.add("gpu", "nvidia-smi returns at least one GPU", gpu, "passed" if gpu["available"] else "unavailable")
    counts = {}
    if rows is not None:
        counts.update(rows[1])
    if alignment is not None:
        counts.update(alignment=alignment, aligned=alignment["total"], mismatches=0)
    if reference is not None:
        counts["no_color"] = len(reference[0])
    if words is not None:
        counts["nouns"] = len(words)
    if development is not None:
        counts.update(dev_images=development["dev_records"], dev_captions=development["dev_captions"])
    return summarize_preflight(dict(commit=commit, branch=branch, gpu=gpu, free_bytes=available,
                                    minimum_gib=minimum, pretrained=pretrained, inputs=facts, counts=counts,
                                    base=str(base_path), annotation=str(annotation) if annotation else None,
                                    split=str(split) if split else None, no_color=str(no_color), nouns=str(nouns),
                                    data_root=root_info, alignment=alignment, checks=list(checks.rows.values())))


def recipe_state(base):
    actual = {key: base.get(key) for key in ("dataset_name", "num_epoch", "pretrain_choice",
                                             "sampler", "root_dir", "dev_split_file")}
    try:
        training.verify_base(base)
    except ValueError as error:
        actual["error"] = str(error)
    else:
        actual["error"] = None
    return actual


def readable_split(path):
    path = Path(path)
    json.loads(path.read_bytes())
    return path


def missing_images(rows):
    files = {filename for sample in rows for filename in sample[3:5]}
    missing = [name for name in sorted(files) if not Path(name).is_file()]
    return {"files_checked": len(files), "missing_count": len(missing), "first_missing": missing[:5]}


def clean_metrics(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        selected = [row for row in csv.DictReader(stream, delimiter="\t") if row.get("scenario") == "clean"]
    if len(selected) != 1:
        raise ValueError(f"Expected exactly one clean development row in {path}")
    values = {key: float(selected[0][key]) for key in ("R1", "mAP")}
    if not all(math.isfinite(x) and 0 <= x <= 100 for x in values.values()) or values["R1"] <= 0:
        raise ValueError(f"Invalid clean development baseline in {path}")
    return values


def reference_metrics(root, seed, location=None):
    if location is not None:
        path = location / f"s{seed}" / "metrics.tsv"
    else:
        aliases = (f"base_ref_s{seed}", f"dev_base_s{seed}", f"base_dev_s{seed}", f"base_clean_s{seed}")
        candidates = []
        for parent in (root / "p4_r15_out", root / "p4_r13_out", root / "r13_inputs"):
            for file in parent.rglob("metrics.tsv"):
                tag = file.parent.name.lower()
                if tag in aliases or (tag.endswith(f"_s{seed}") and "base" in tag and "dev" in tag):
                    if "test" not in file.relative_to(parent).as_posix().lower():
                        candidates.append(file)
        if len(candidates) != 1:
            raise FileNotFoundError(f"Expected one original full-gallery development metrics.tsv for seed {seed}, got {len(candidates)}. Set R23_REFERENCE_METRICS to the directory of existing s101/s102/s103 records.")
        path = candidates[0]
    return path.resolve(), clean_metrics(path)


def reference_metrics_location():
    value = os.environ.get("R23_REFERENCE_METRICS")
    return Path(value).expanduser() if value else None


def print_reference_metrics(root):
    missing = []
    for seed in r19.SEEDS:
        try:
            path, values = reference_metrics(root, seed, reference_metrics_location())
        except (FileNotFoundError, ValueError, KeyError) as error:
            missing.append(str(error))
            print(f"s{seed}: {error}", file=sys.stderr)
        else:
            print(f"s{seed}: {path} R1={values['R1']} mAP={values['mAP']}")
    if missing:
        return 1
    return 0


def health(checkpoint, config_path, train_record, expected, output):
    import torch

    from datasets import build_dataloader
    from model import build_model
    from tools.p4.export_dev_records import load_strict_checkpoint
    from utils.iotools import load_train_configs
    from utils.metrics import Evaluator

    run = json.loads(Path(train_record).read_text(encoding="utf-8"))
    epochs = run["epochs"]
    if len(epochs) != 60 or [e["epoch"] for e in epochs] != list(range(1, 61)) or not all(
            math.isfinite(float(e["mean_loss"])) and int(e["examples"]) > 0 for e in epochs):
        raise ValueError("Incomplete or nonfinite DCAlign training history")
    args = load_train_configs(config_path)
    args.training = False
    args.distributed = False
    args.eval_dataset = "val"
    args.output_dir = str(output.parent)
    args.save_eval_scores = False
    args.eval_degrade_mode = "none"
    model = build_model(args, num_classes=run["alignment"]["train_identities"])
    loaded = load_strict_checkpoint(model, checkpoint)
    if loaded["epoch"] != 60 or set(loaded) != {"model", "epoch"}:
        raise ValueError("Expected strict model-only epoch-60 checkpoint")
    model.requires_grad_(False)
    model.cuda().eval()
    images, texts, classes = build_dataloader(args)
    if classes != run["alignment"]["train_identities"]:
        raise ValueError("Health loader has a different reduced identity split")
    evaluator = Evaluator(images, texts, source="r23_clean_dev")
    with torch.inference_mode():
        evaluator.eval(model)
    values = {key: float(evaluator.last_eval_result[key]) for key in ("R1", "mAP")}
    if not all(math.isfinite(score) and 0 <= score <= 100 for score in values.values()):
        raise ValueError("Nonfinite or out-of-range full development metrics")
    baseline = clean_metrics(expected)
    passed = values["R1"] >= .7 * baseline["R1"]
    training.write_json(output, {"current": values, "baseline": baseline, "baseline_path": str(expected),
                                 "baseline_sha256": r19.sha256(expected), "min_r1": .7 * baseline["R1"],
                                 "strict_load": True, "passed": passed})
    if not passed:
        raise ValueError(f"DCAlign-S1 development R1 {values['R1']} below 0.7 of original {baseline['R1']}")


def smoke_summary(root, unit, counts):
    unit = training.inside(root, unit)
    weight = unit / "run/last.pth"
    log = json.loads((unit / "run/train_record.json").read_text(encoding="utf-8"))
    if [epoch["epoch"] for epoch in log["epochs"]] != [1, 2]:
        raise ValueError("Smoke record does not have exactly two epochs")
    checkpoint_bytes = weight.stat().st_size
    dev_bytes = sum(item.stat().st_size for directory in ("export", "packed", "feats")
                    for item in (unit / directory).rglob("*") if item.is_file())
    epochs = log["epochs"]
    approximate_ratio = counts["no_color"] / max(1, counts["dev_captions"])
    training.write_json(unit / "smoke_summary.json", {
        "epochs": epochs, "estimated_60_epoch_seconds": 60 * sum(e["seconds"] for e in epochs) / 2,
        "peak_gpu_bytes": max(e["peak_gpu_bytes"] for e in epochs), "checkpoint_bytes": checkpoint_bytes,
        "dev_export_pack_bytes": dev_bytes,
        "estimated_formal_three_seed_bytes": int(3 * (checkpoint_bytes + (1 + approximate_ratio) * dev_bytes)),
        "estimate_basis": "Measured checkpoint and development payload, scaled by caption counts. Evaluation archives and logs add overhead.",
    })
    weight.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("reference-metrics", help="List and verify original development metric files without writing")
    p = actions.add_parser("preflight")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--min-gib", type=float, required=True)
    h = actions.add_parser("health")
    for field in ("checkpoint", "config", "train-record", "expected", "output"):
        h.add_argument("--" + field, type=Path, required=True)
    s = actions.add_parser("smoke-summary")
    s.add_argument("--unit", type=Path, required=True)
    s.add_argument("--preflight", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "preflight":
        output = training.inside(args.root, args.output)
        if output.exists():
            raise FileExistsError(output)
        record = preflight(args.root, args.min_gib)
        training.write_json(output, record)
        return print_preflight(record)
    elif args.action == "health":
        output = training.inside(args.root, args.output)
        if output.exists():
            raise FileExistsError(output)
        health(args.checkpoint, args.config, args.train_record, args.expected, output)
    elif args.action == "smoke-summary":
        counts = json.loads(args.preflight.read_text(encoding="utf-8"))["counts"]
        smoke_summary(args.root, args.unit, counts)
    else:
        return print_reference_metrics(args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
