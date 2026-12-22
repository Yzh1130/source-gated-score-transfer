"""Infrared retrieval heads for a local ViT-B/16 visual tower."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from tools.p4.r19.driver import sha256

WEIGHT = Path('/root/.cache/clip/ViT-B-16.pt')


class Delta(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.A = nn.Linear(width, 16, bias=False)
        self.B = nn.Linear(16, width, bias=False)
        nn.init.zeros_(self.B.weight)
        self.drop = nn.Dropout(.05)

    def forward(self, x):
        return self.B(self.A(self.drop(x))) * (32 / 16)


class LoRA(nn.Module):
    """Sequence-first CLIP self-attention, retaining its fused base projection."""
    def __init__(self, attn):
        super().__init__()
        self.base = attn.requires_grad_(False)
        self.q, self.k, self.v, self.out = (Delta(attn.embed_dim) for _ in range(4))

    def forward(self, query, key, value, need_weights=False, attn_mask=None):
        if key is not query or value is not query or need_weights or attn_mask is not None:
            raise ValueError('Expected unmasked visual self-attention')
        n, batch, width = query.shape
        heads = self.base.num_heads
        packed = F.linear(query, self.base.in_proj_weight, self.base.in_proj_bias)
        def project(x, delta):
            return (x + delta(query)).contiguous().view(n, batch, heads, -1).permute(1, 2, 0, 3)
        q, k, v = [project(x, d) for x, d in zip(packed.chunk(3, -1), (self.q, self.k, self.v))]
        y = F.scaled_dot_product_attention(q, k, v).permute(2, 0, 1, 3).contiguous().view(n*batch, width)
        return (self.base.out_proj(y) + self.out(y)).view(n, batch, width), None


def stripes(tokens):
    if tokens.shape[1] != 193:
        raise ValueError('Expected CLS and 24 by 8 patches')
    patches = tokens[:, 1:].float().reshape(len(tokens), 4, 6*8, -1)
    return patches.clamp(min=1e-6).pow(3.).mean(2).pow(1./3.)


class B1(nn.Module):
    def __init__(self, visual, recipe, classes):
        super().__init__()
        self.visual = visual.requires_grad_(False)
        self.recipe = recipe
        blocks = visual.transformer.resblocks
        width = visual.output_dim
        if recipe == 'R1':
            for block in blocks:
                block.attn = LoRA(block.attn)
            count = 1
        elif recipe == 'R2':
            blocks[-4:].requires_grad_(True)
            visual.ln_post.requires_grad_(True)
            visual.proj.requires_grad_(True)
            self.reduce = nn.ModuleList(nn.Linear(width, 256, bias=False) for _ in range(4))
            count, width = 4, 256
        else:
            raise ValueError(recipe)
        self.bn = nn.ModuleList(nn.BatchNorm1d(width) for _ in range(count))
        self.classifier = nn.ModuleList(nn.Linear(width, classes, bias=False) for _ in range(count))
        for bn in self.bn:
            bn.bias.requires_grad_(False)

    def forward(self, images):
        tokens = self.visual(images)
        pre = ([tokens[:, 0].float()] if self.recipe == 'R1' else
               [layer(x).float() for layer, x in zip(self.reduce, stripes(tokens).unbind(1))])
        post = [bn(x) for bn, x in zip(self.bn, pre)]
        logits = [layer(x) for layer, x in zip(self.classifier, post)]
        return torch.cat(pre, 1), torch.cat(post, 1), logits

    def state(self):
        # BN running statistics are buffers required for inference.
        return {k: x.detach().cpu() for k, x in self.state_dict(keep_vars=True).items()
                if x.requires_grad or (k.startswith('bn.') and not isinstance(x, nn.Parameter))}


def build(recipe, classes):
    from model.clip_model import build_CLIP_from_openai_pretrained, _MODELS
    if sha256(WEIGHT) != _MODELS['ViT-B/16'].split('/')[-2]:
        raise ValueError('CLIP weight hash mismatch')
    clip, _ = build_CLIP_from_openai_pretrained('ViT-B/16', (384, 128), 16)
    if len(clip.visual.transformer.resblocks) != 12:
        raise ValueError('Unexpected visual depth')
    return B1(clip.visual.float(), recipe, classes)
