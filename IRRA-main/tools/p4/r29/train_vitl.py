"""Apply a fixed large-backbone policy inside an isolated IRRA train.py process."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import time
from unittest.mock import patch

from tools.p4.r19.training import CODE, config_differences, runtime_health_base
from tools.p4.r23.training import dataset_root, write_json
from solver.build import _legacy_parameter_options as legacy
from tools.p4.r27.driver import validate_command
from utils.config import load_config_mapping


def derive(recipe, seed, large=True):
    if (recipe["train_seed"] != seed or recipe["num_epoch"] != 60 or
            recipe["pretrain_choice"] != "ViT-B/16" or not recipe["mlm_single_count"] or
            recipe["val_dataset"] != "val" or recipe["save_metric_best_ckpt"] or
            not recipe["save_last_checkpoint"] or not recipe["training"]):
        raise ValueError("Expected a development-only MLM1 recipe")
    cfg = dict(recipe)
    if large:
        cfg.update(pretrain_choice="ViT-L/14", img_size=[378, 126], stride_size=14)
        if cfg["dataset_name"] == "RGBT-PEDES":
            cfg["root_dir"] = dataset_root(cfg)["effective"]
    return cfg


def regression(recipe, saved, seed, out):
    # Recreate the parser defaults and train.py run-directory expansion.
    runtime = out / "parsed.yaml"
    runtime_health_base(recipe, runtime)
    actual = derive(load_config_mapping(runtime), seed, large=False)
    actual["output_dir"] = str(saved.parent)
    diff = config_differences(load_config_mapping(saved), actual)
    write_json(out / "diff.json", diff)
    if diff:
        raise ValueError("MLM1 runtime differences: " + str(sorted(diff)))


def freeze(model, checkpoint=False):
    from torch.utils.checkpoint import checkpoint as recompute
    clip = model.base_model
    vision = clip.visual
    for layer in (vision.conv1, vision.class_embedding, vision.positional_embedding,
                  vision.ln_pre, clip.token_embedding, clip.positional_embedding):
        layer.requires_grad_(False)
    for tower, count in ((vision, 12), (clip, 6)):
        for i, block in enumerate(tower.transformer.resblocks):
            if i < count:
                block.requires_grad_(False)
            elif checkpoint:
                forward = block.forward

                def wrapped(x, fn=forward):
                    import torch
                    return recompute(fn, x, use_reentrant=False) if torch.is_grad_enabled() else fn(x)

                block.forward = wrapped


def parameter_options(args, key):
    if key.startswith("base_model."):
        return float(args.lr) / 2, float(args.weight_decay_bias if "bias" in key else args.weight_decay)
    return legacy(args, key)


def train(recipe, seed, out, smoke, checkpoint):
    import torch
    import solver
    from tools.p4.r18.workflow import find_run

    cfg = derive(load_config_mapping(recipe), seed)
    parent = out / ("recomputed" if checkpoint else "direct")
    parent.mkdir()
    cfg.update(name=f"vitl_s{seed}", output_dir=str(parent), num_epoch=1 if smoke else 60)
    config = parent / "recipe.yaml"
    import yaml
    # Preserve historical tuple-valued options through the same loader as train.py.
    with config.open("x", encoding="utf-8") as stream:
        yaml.dump(cfg, stream, allow_unicode=True)
    if config_differences(cfg, load_config_mapping(config)):
        raise ValueError("MLM1 serialization changed recipe fields")
    build = solver.build_optimizer

    def optimizer(args, model):
        freeze(model, checkpoint)
        with patch("solver.build._legacy_parameter_options", parameter_options):
            return build(args, model)

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with patch.object(solver, "build_optimizer", optimizer), patch.dict(os.environ, TRAIN_SEED=str(seed)), \
            patch.object(sys, "argv", ["train.py", "--config_file", str(config)]):
        runpy.run_path(str(CODE / "train.py"), run_name="__main__")
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    run = find_run(parent / cfg["dataset_name"], cfg["name"])
    record = dict(run=str(run), seed=seed, epochs=cfg["num_epoch"], checkpoint=checkpoint,
                  seconds_per_epoch=seconds/cfg["num_epoch"], projected_seconds=60*seconds/cfg["num_epoch"],
                  peak_gpu_bytes=torch.cuda.max_memory_allocated())
    write_json(out / "training.json", record)
    print(json.dumps(record), flush=True)


def main():
    import torch
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=[101, 102, 103])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--checkpoint", action="store_true")
    cli = parser.parse_args()
    validate_command([], [cli.recipe] + ([cli.compare] if cli.compare else []))
    if cli.compare:
        return regression(cli.recipe, cli.compare, cli.seed, cli.out)
    try:
        train(cli.recipe, cli.seed, cli.out, cli.smoke, cli.checkpoint)
    except torch.cuda.OutOfMemoryError:
        if not cli.smoke or cli.checkpoint:
            raise
        print("CUDA OOM. Retrying once with activation checkpointing.", flush=True)
        os.execv(sys.executable, [sys.executable, "-B", "-m", "tools.p4.r29.train_vitl",
                                  *sys.argv[1:], "--checkpoint"])


if __name__ == "__main__":
    main()
