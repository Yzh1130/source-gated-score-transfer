"""Frozen DINOv2 extraction for aligned development and reduced training images."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys

import numpy as np

CODE = Path(__file__).resolve().parents[3]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from tools.p4.r19.driver import sha256
from tools.p4.r20.driver import dev_arrays
from tools.p4.r27.driver import validate_command

MODEL_DIR = '/root/autodl-tmp/cache/dinov2-base'
PREPROCESS = dict(height=336, width=112, mode='RGB', resize='bicubic', patch_size=14,
                  mean=[.485, .456, .406], std=[.229, .224, .225], p=3., eps=1e-6)


def check_model(directory):
    directory = Path(directory)
    config = json.loads((directory/'config.json').read_text(encoding='utf-8'))
    if (config.get('model_type') != 'dinov2' or config.get('patch_size', 14) != 14
            or config.get('num_register_tokens', 0)):
        raise ValueError('Expected DINOv2 with 14-pixel patches and no registers')
    for name in ('model.safetensors', 'pytorch_model.bin'):
        path = directory/name
        if path.is_file() and path.stat().st_size:
            with path.open('rb') as stream:
                stream.read(1)
            return path
    raise FileNotFoundError(f'No readable DINOv2 weights under {directory}')


def data_files(root, dataset):
    root = Path(root)
    if dataset == 'rgbnt':
        directory = root/'RGBNT201'
        return directory/'captionform0_8B.json', directory/'T'
    for suffix in ('RGBT-PEDES-Final', 'RGBT-PEDES', ''):
        directory = root/'RGBT-PEDES'/suffix
        for name in ('Caption.json', 'caption.json'):
            if (directory/name).is_file() and (directory/'T').is_dir():
                return directory/name, directory/'T'
    raise FileNotFoundError(f'No RGBT-PEDES annotation under {root}')


def archive_ids(path, split):
    validate_command([], [path])
    if split not in ('dev', 'train_ir'):
        raise ValueError('Expected dev or train_ir')
    with np.load(path, allow_pickle=False) as data:
        if split == 'dev':
            ids = dev_arrays(path)[1]
            key = 'clean/f_ir'
        else:
            ids = data['raw_pids']
            key = 'f_ir'
        if ids.ndim != 1 or not ids.size or ids.dtype.kind not in 'iu' or len(data[key]) != len(ids):
            raise ValueError('IR rows and identities differ')
        return ids


def image_rows(path, split, annotation, split_file, thermal):
    ids = archive_ids(path, split)
    partition = json.loads(Path(split_file).read_text(encoding='utf-8'))
    dev = set(map(int, partition['dev_ids']))
    train = set(map(int, partition['train_reduced_ids']))
    expected = dev if split == 'dev' else train
    if dev & train or set(ids.tolist()) != expected:
        raise ValueError('Identity partition mismatch')
    content = Path(annotation).read_bytes()
    if hashlib.md5(content).hexdigest() != partition['anno_md5']:
        raise ValueError('Annotation fingerprint mismatch')
    rows = [a for a in json.loads(content) if a.get('split', 'train') == 'train' and int(a['id']) in expected]
    names = [a['file_path'] for a in rows]
    if [int(a['id']) for a in rows] != ids.tolist():
        raise ValueError('Annotation order mismatch')
    with np.load(path, allow_pickle=False) as data:
        key = 'file_paths' if split == 'train_ir' else 'clean/gallery_file_paths'
        if split == 'train_ir' or key in data:
            if data[key].tolist() != names:
                raise ValueError('File order mismatch')
        if split == 'dev':
            labels = {pid: i for i, pid in enumerate(sorted(dev))}
            if data['clean/img_pids'].tolist() != [labels[int(pid)] for pid in ids]:
                raise ValueError('Gallery labels differ')
            queries = [int(a['id']) for a in rows for c in a['captions'] if c.strip()]
            if data['clean/query_raw_pids'].tolist() != queries:
                raise ValueError('Query order mismatch')
    files = [Path(thermal)/Path(name).name for name in names]
    if len(set(files)) != len(files) or not all(x.is_file() for x in files):
        raise ValueError('Missing or duplicate infrared image')
    return ids, files


def preprocess(path):
    import torch
    from PIL import Image
    with Image.open(path) as image:
        image = image.convert('RGB').resize((112, 336), Image.Resampling.BICUBIC)
        x = torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1).float() / 255.
    return (x - x.new_tensor(PREPROCESS['mean'])[:, None, None]) / x.new_tensor(PREPROCESS['std'])[:, None, None]


def encode(model, pixels):
    import torch
    params = inspect.signature(model.forward).parameters
    param = params.get('interpolate_pos_encoding')
    interpolate = param is not None and param.kind in (param.KEYWORD_ONLY, param.POSITIONAL_OR_KEYWORD)
    options = {'interpolate_pos_encoding': True} if interpolate else {}
    with torch.inference_mode():
        hidden = model(pixel_values=pixels, **options).last_hidden_state.float()
        start = 1 + getattr(model.config, 'num_register_tokens', 0)
        if hidden.ndim != 3 or hidden.shape[:2] != (len(pixels), start + 192):
            raise ValueError(f'Unexpected token count: {tuple(hidden.shape)}')
        patch = hidden[:, start:]
        gem = patch.clamp(min=1e-6).pow(3.0).mean(dim=1).pow(1.0/3.0)
        result = {}
        for key, value in [('cls', hidden[:, 0]), ('gem', gem)]:
            value = torch.nn.functional.normalize(value, dim=1)
            if not torch.isfinite(value).all() or (value.norm(dim=1) == 0).any():
                raise ValueError('Nonfinite or zero features')
            result[key] = value.cpu().numpy()
    return result, interpolate, hidden.shape[1]


def load_features(path, source, ids, feature):
    path = Path(path)
    validate_command([], [path, source])
    record = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    if (record['source_sha256'] != sha256(source) or record['count'] != len(ids)
            or record['preprocess'] != PREPROCESS or record['npz_sha256'] != sha256(path)):
        raise ValueError(f'DINOv2 provenance mismatch: {path}')
    with np.load(path, allow_pickle=False) as z:
        if (not np.array_equal(z['raw_pids'], ids) or not np.array_equal(z['indices'], np.arange(len(ids)))
                or any(z[k].item() != record[k] for k in ('source_sha256', 'weight_file', 'weight_sha256'))
                or json.loads(z['preprocess'].item()) != PREPROCESS):
            raise ValueError('DINOv2 alignment mismatch')
        for name in ('cls', 'gem'):
            data = z[name]
            if (data.ndim != 2 or len(data) != len(ids) or not np.isfinite(data).all()
                    or not np.allclose(np.linalg.norm(data, axis=1), 1., atol=1e-5)):
                raise ValueError('Invalid feature matrix')
        return z[feature].astype(np.float64)


def extract(sources, outputs, dataset, split, root, split_file, model_dir, batch_size, device='cuda'):
    import torch
    import transformers
    from transformers import AutoModel

    if len(sources) != len(outputs) or not sources or batch_size < 1:
        raise ValueError('Expected one output per archive and positive batch size')
    annotation, thermal = data_files(root, dataset)
    groups = {}
    for path, output in zip(sources, outputs):
        ids, files = image_rows(path, split, annotation, split_file, thermal)
        key = tuple(zip(ids.tolist(), map(str, files)))
        groups.setdefault(key, []).append((path, Path(output)))
    weight = check_model(model_dir)
    weight_hash = sha256(weight)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = AutoModel.from_pretrained(model_dir, local_files_only=True,
                                      use_safetensors=weight.suffix == '.safetensors').eval().to(device)
    if device == 'cuda':
        model.half()
    for key, targets in groups.items():
        ids, files = zip(*key)
        batches = []
        for offset in range(0, len(files), batch_size):
            pixels = torch.stack([preprocess(path) for path in files[offset:offset+batch_size]])
            values, interpolation, tokens = encode(model, pixels.to(device=device, dtype=model.dtype))
            batches.append(values)
        features = {k: np.concatenate([batch[k] for batch in batches]) for k in ('cls', 'gem')}
        for path, output in targets:
            meta = dict(source_sha256=sha256(path), weight_file=weight.name, weight_sha256=weight_hash)
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open('xb') as stream:
                np.savez_compressed(stream, **features, indices=np.arange(len(ids)), raw_pids=np.asarray(ids),
                                    **meta, preprocess=json.dumps(PREPROCESS))
            record = dict(**meta, source=str(path), split=split, count=len(ids), preprocess=PREPROCESS,
                          dataset=dataset, torch=torch.__version__, transformers=transformers.__version__,
                          interpolate_pos_encoding=interpolation, tokens=tokens, dtype=str(model.dtype),
                          npz_sha256=sha256(output), order_sha256=hashlib.sha256(json.dumps(key).encode()).hexdigest(),
                          shared_sources=[str(p) for p, _ in targets])
            output.with_suffix('.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
            print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--model_dir', type=Path, default=MODEL_DIR)
    parser.add_argument('--dataset', choices=['rgbt', 'rgbnt'], required=True)
    parser.add_argument('--split', choices=['dev', 'train_ir'], required=True)
    parser.add_argument('--root_dir', type=Path, required=True)
    parser.add_argument('--dev_split_file', type=Path, required=True)
    parser.add_argument('--dev', type=Path, nargs='+')
    parser.add_argument('--train_ir_npz', type=Path, nargs='+')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--output', type=Path, nargs='+', required=True)
    a = parser.parse_args()
    if bool(a.dev) != (a.split == 'dev') or bool(a.train_ir_npz) != (a.split == 'train_ir'):
        parser.error('Archive type must match split')
    extract(a.dev or a.train_ir_npz, a.output, a.dataset, a.split, a.root_dir, a.dev_split_file,
            a.model_dir, a.batch_size)


if __name__ == '__main__':
    main()
