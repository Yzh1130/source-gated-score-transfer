from unittest.mock import patch

import torch
from torch import nn
from model.clip_model import CLIP, resize_pos_embed
from solver import build_optimizer
from tools.p4.r29 import train_vitl as vit
from utils.options import get_args


def test_policy():
    with patch("sys.argv", ["train.py"]):
        args = get_args()
    args.output_dir = ""
    model = nn.Module()
    clip = model.base_model = CLIP(64, (8, 8), 13, 64, 4, 4, 6, 64, 64, 1, 7, args=args)
    model.cross_attn = nn.Linear(64, 64)
    model.mlm_head = nn.Linear(64, 64)
    model.ln_post = nn.LayerNorm(64)
    vit.freeze(model, checkpoint=True)
    for name, p in clip.named_parameters():
        if ".resblocks." in name:
            train = int(name.split(".resblocks.")[1].split(".")[0]) >= (12 if name.startswith("visual") else 6)
        else:
            train = name.startswith(("visual.proj", "visual.ln_post", "ln_final", "text_projection"))
        assert p.requires_grad == train, name
    with patch("solver.build._legacy_parameter_options", vit.parameter_options):
        optimizer = build_optimizer(args, model)
    rates = {id(p): group["lr"] for group in optimizer.param_groups for p in group["params"]}
    for name, p in model.named_parameters():
        if p.requires_grad:
            expected = args.lr / 2 if name.startswith("base_model.") else vit.legacy(args, name)[0]
            assert rates[id(p)] == expected
        else:
            assert id(p) not in rates
    clip.encode_image(torch.randn(2, 3, 8, 8)).sum().backward()
    assert clip.visual.transformer.resblocks[12].attn.in_proj_weight.grad is not None


def test_grid():
    x = torch.randn(257, 1024)
    out = resize_pos_embed(x, torch.empty(244, 1024), 27, 9)
    assert out.shape == (244, 1024) and torch.equal(out[0], x[0])


def test_recipe():
    cfg = dict(train_seed=101, num_epoch=60, pretrain_choice="ViT-B/16", mlm_single_count=True,
               val_dataset="val", save_metric_best_ckpt=False, save_last_checkpoint=True, training=True,
               dataset_name="RGBNT201-PEDES", batch_size=64, img_size=[384, 128], stride_size=16)
    assert vit.derive(cfg, 101, False) == cfg
    assert vit.derive(cfg, 101) == dict(cfg, pretrain_choice="ViT-L/14", img_size=[378, 126], stride_size=14)
