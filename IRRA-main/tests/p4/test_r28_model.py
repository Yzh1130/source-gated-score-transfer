from pathlib import Path
import sys

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE), str(Path(__file__).parent)]
import torch
import json
from model.clip_model import VisionTransformer
from tools.p4.r28 import b1_model as m, b1_train as t


@pytest.mark.parametrize('recipe', ['R1', 'R2'])
def test_tower(recipe):
    torch.manual_seed(7)
    tower = VisionTransformer((384, 128), 16, 16, 32, 6, 4, 16)
    images = torch.randn(4, 3, 384, 128)
    original = tower(images).detach()
    model = m.B1(tower, recipe, 2)
    if recipe == 'R1':
        assert torch.equal(original, tower(images))
    for name, p in model.named_parameters():
        expected = name.startswith(('classifier.', 'reduce.')) or (name.startswith('bn.') and name.endswith('weight'))
        if name.startswith('visual.'):
            if recipe == 'R1':
                expected = name.endswith(('.A.weight', '.B.weight'))
            else:
                expected = name.startswith(('visual.ln_post.', 'visual.proj')) or any(
                    name.startswith(f'visual.transformer.resblocks.{i}.') for i in range(2, 6))
        assert expected == p.requires_grad == (name in model.state())
    pre, post, logits = model(images)
    assert post.shape == (4, 16 if recipe == 'R1' else 1024)
    opt = t.optimizer(model)
    t.loss(pre, logits, torch.tensor([0, 0, 1, 1])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    opt.step()
    assert 'bn.0.running_mean' in model.state()


def test_stripes():
    tokens = torch.arange(193).view(1, 193, 1).float()
    output = m.stripes(tokens)
    for i in range(4):
        assert output[0, i, 0].item() == pytest.approx(np.mean(np.arange(48*i+1, 48*i+49)**3)**(1/3))
    assert (m.stripes(-tokens) > 0).all() and torch.isfinite(output).all()


def test_sampling(tmp_path):
    ids = np.repeat(np.arange(40), 3)
    fit, held = t.partition(ids, 101)
    assert len(held) == 12 and not set(ids[fit]) & set(ids[held])
    assert np.array_equal(held, t.partition(ids, 101)[1])
    first = list(t.PK(ids[fit], 101))
    assert first == list(t.PK(ids[fit], 101)) and len(first) == len(fit)//64
    assert np.unique(ids[fit][first[0]], return_counts=True)[1].tolist() == [4]*16
    record = dict(holdout={}, status='running')
    for epoch, value in [(0, .4), (10, .5), (20, .4), (30, .39)]:
        assert t.check(record, epoch, value, tmp_path) == (epoch == 30)
    assert json.loads((tmp_path/'run_record.json').read_text())['status'] == 'collapsed'
    assert not (tmp_path/'last.pth').exists()
