from pathlib import Path
import sys

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(CODE), str(Path(__file__).parent)]
import hashlib
import json
import subprocess
import torch
from PIL import Image
from tools.p4.r28 import b1_export as e


def test_order_and_archive(tmp_path):
    ann = tmp_path/'annotation.json'
    rows = [dict(id=i, file_path=f'R/{i}.png', captions=['image']) for i in range(4)]
    for i in range(4):
        Image.new('RGB', (11, 12), (0, 30*i, 21)).save(tmp_path/f'{i}.png')
    ann.write_text(json.dumps(rows))
    split = tmp_path/'split.json'
    split.write_text(json.dumps(dict(dev_ids=[0, 1], train_reduced_ids=[2, 3],
                                     anno_md5=hashlib.md5(ann.read_bytes()).hexdigest())))
    path = tmp_path/'train.npz'
    def write(names):
        np.savez(path, raw_pids=[2, 3], f_ir=np.ones((2, 5)), file_paths=names)
    write(['R/3.png', 'R/2.png'])
    with pytest.raises(ValueError, match='order'):
        e.image_rows(path, 'train_ir', ann, split, tmp_path)
    write(['R/2.png', 'R/3.png'])
    train = e.image_rows(path, 'train_ir', ann, split, tmp_path)
    dev = (np.arange(2), [tmp_path/'0.png', tmp_path/'1.png'])
    features = {s: np.ones((2, 4)) for s in ('clean', 'ir_noise_010', 'ir_missing', 'ir_blur_k7', 'train')}
    cfg = dict(seed=101, recipe='R2', train_sha256=e.sha256(path))
    target = tmp_path/'b1.npz'
    e.write(target, features, dev, train, cfg, dict(checkpoint_sha256='abc', dev_sha256='def'))
    with np.load(target) as z:
        assert set(z.files) == {s+'/f_ir' for s in features} | {'train/raw_pids', 'dev/raw_pids', 'provenance'}
        assert z['clean/f_ir'].dtype == np.float32
        meta = json.loads(z['provenance'].item())
        assert meta['order_sha256']['dev'] == e.order(dev)
        assert meta['states'] == list(features)[:-1] and meta['train_sha256'] == e.sha256(path)
        assert meta['recipe'] == 'R2' and meta['checkpoint_sha256'] == 'abc'
    with pytest.raises(ValueError):
        e.image_rows(path, 'test', ann, split, tmp_path)
    with pytest.raises(ValueError):
        e.image_rows(tmp_path/'rgbt_test_s101.npz', 'dev', ann, split, tmp_path)
    result = subprocess.run([sys.executable, e.__file__, '--split', 'test'], capture_output=True)
    assert result.returncode != 0


def test_x0(tmp_path):
    x = torch.randn(64, 3, 12, 8, generator=torch.Generator().manual_seed(1))
    loader = e.DataLoader(torch.utils.data.TensorDataset(x, torch.arange(len(x))), batch_size=11)
    def encode(seed):
        return {s: torch.cat(list(e.replay(loader, s, 'cpu', seed))).flatten(1).numpy()
                for s in ('clean', 'ir_noise_010', 'ir_blur_k7')}
    dev = tmp_path/'dev.npz'
    features = encode(2026)
    np.savez(dev, **{s+'/f_ir': a for s, a in features.items()})
    class Reference(torch.nn.Module):
        def _encode_visual_global_gaussian(self, rgb, ir):
            return rgb.flatten(1), None, ir.flatten(1), None

        def encode_rgbt_eval(self, rgb, ir):
            a, _, b, _ = self._encode_visual_global_gaussian(rgb, ir)
            return a+b

    model = Reference().eval()
    replayed = {s: e.encode(model, loader, s, 'cpu', True) for s in features}
    result = e.verify(dev, replayed)
    assert result['min_cosine'] >= .999
    with pytest.raises(ValueError, match='cosine'):
        e.verify(dev, encode(2027))
    features['clean'][0] = features['clean'][1]
    with pytest.raises(ValueError, match='cosine'):
        e.verify(dev, features)
