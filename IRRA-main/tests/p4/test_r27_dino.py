"""Offline random model, non-square inputs and exact archive checks."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.p4.r27 import dino_extract as dino

torch = pytest.importorskip('torch')
transformers = pytest.importorskip('transformers')
from PIL import Image


def test_explicit_parameter_and_kwargs():
    class Stub:
        config = SimpleNamespace(num_register_tokens=2)

        def __call__(self, **kw):
            return self.forward(**kw)

        def forward(self, pixel_values, **kwargs):
            assert not kwargs
            return SimpleNamespace(last_hidden_state=torch.ones(2, 195, 4))

    class Explicit(Stub):
        def forward(self, pixel_values, interpolate_pos_encoding=False):
            assert interpolate_pos_encoding
            return super().forward(pixel_values)

    for model, expected in [(Stub(), False), (Explicit(), True)]:
        feats, actual, tokens = dino.encode(model, torch.ones(2, 3, 336, 112))
        assert actual is expected and tokens == 195
        assert np.all(feats['gem'] == .5)
    with pytest.raises(ValueError, match='token count'):
        dino.encode(Stub(), torch.ones(1, 3, 336, 112))


def test_random_model(tmp_path, monkeypatch):
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    directory = tmp_path/'RGBNT201'
    thermal = directory/'T'
    thermal.mkdir(parents=True)
    records = [dict(id=pid, file_path=f'{pid}.png', captions=['person']) for pid in [8, 7, 12, 13]]
    for i, row in enumerate(records):
        Image.new('RGB', (32, 32), (i*60, 11, 240)).save(thermal/row['file_path'])
    annotation = directory/'captionform0_8B.json'
    annotation.write_text(json.dumps(records))
    split = tmp_path/'split.json'
    split.write_text(json.dumps(dict(dev_ids=[7, 8], train_reduced_ids=[12, 13],
                                     anno_md5=hashlib.md5(annotation.read_bytes()).hexdigest())))
    dev = tmp_path/'dev.npz'
    np.savez(dev, **{'clean/img_pids': [1, 0], 'clean/txt_pids': [1, 0], 'clean/query_raw_pids': [8, 7],
                     'clean/f_ir': np.ones((2, 4))})
    train = tmp_path/'train_ir.npz'
    np.savez(train, f_ir=np.ones((2, 4)), raw_pids=[12, 13], file_paths=['12.png', '13.png'])
    model_dir = tmp_path/'model'
    config = transformers.Dinov2Config(image_size=56, patch_size=14, hidden_size=32, num_hidden_layers=1,
                                       num_attention_heads=4, mlp_ratio=2)
    model = transformers.Dinov2Model(config)
    model.save_pretrained(model_dir)
    for source, part, ids in [(dev, 'dev', [8, 7]), (train, 'train_ir', [12, 13])]:
        target = tmp_path/(part+'_features.npz')
        dino.extract([source], [target], 'rgbnt', part, tmp_path, split, model_dir, 2, 'cpu')
        info = json.loads(target.with_suffix('.json').read_text())
        assert info['tokens'] == 193 and info['weight_sha256'] == dino.sha256(model_dir/'model.safetensors')
        assert info['source_sha256'] == dino.sha256(source)
        assert info['torch'] == torch.__version__ and info['transformers'] == transformers.__version__
        print('forward', info['interpolate_pos_encoding'], info['tokens'], info['torch'], info['transformers'])
        for key in ('cls', 'gem'):
            values = dino.load_features(target, source, ids, key)
            assert values.shape == (2, 32) and np.isfinite(values).all()
            np.testing.assert_allclose(np.linalg.norm(values, axis=1), 1., atol=1e-6)
        with pytest.raises(ValueError):
            dino.load_features(target, source, ids[::-1], 'cls')
    np.savez(train, f_ir=np.ones((2, 4)), raw_pids=[12, 13], file_paths=['13.png', '12.png'])
    for part in ('train_ir', 'test'):
        cmd = [sys.executable, '-B', dino.__file__, '--model_dir', model_dir, '--dataset', 'rgbnt',
               '--split', part, '--root_dir', tmp_path, '--dev_split_file', split, '--train_ir_npz', train,
               '--output', tmp_path/'bad.npz']
        result = subprocess.run(cmd, capture_output=True)
        assert result.returncode and (b'File order mismatch' if part == 'train_ir' else b'invalid choice') in result.stderr
    with pytest.raises(ValueError, match='Forbidden'):
        dino.archive_ids(tmp_path/'rgbt_test_s101.npz', 'dev')
