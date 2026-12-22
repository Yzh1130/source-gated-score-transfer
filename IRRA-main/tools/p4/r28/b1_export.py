"""Replay the original development degradation stream before feature extraction."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.p4.export_eval_split import CORE_SCENARIOS, _development
from tools.p4.export_train_ir_feats import build_inference_model
from tools.p4.r27.dino_extract import data_files, image_rows
from tools.p4.r28.b1_train import Images, build, parser, save, seed_all, sha256, validate_command, WEIGHT


def states(dev):
    with np.load(dev, allow_pickle=False) as archive:
        keys = {k[:-5] for k in archive.files if k.endswith('/f_ir')}
        result = [s for s, *_ in CORE_SCENARIOS if s in keys]
        if set(result) != keys or 'clean' not in keys:
            raise ValueError('Unknown or missing infrared scenario')
        return result


def order(rows):
    ids, paths = rows
    key = tuple(zip(ids.tolist(), map(str, paths)))
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


def replay(loader, state, device, seed=2026):
    from utils.metrics import Evaluator
    evaluator = Evaluator(loader, [], source='p4_dev_export')
    mode, strength, kernel = {s: args for s, *args in CORE_SCENARIOS}[state]
    config = SimpleNamespace(eval_degrade_mode=mode, eval_degrade_strength=strength,
                             eval_degrade_blur_kernel=kernel, eval_degrade_seed=seed)
    for batch, _ in loader:
        _, thermal = evaluator._apply_eval_degradation(SimpleNamespace(args=config), None, batch.to(device))
        yield thermal


@torch.no_grad()
def encode(model, loader, state, device, reference=False):
    from utils.metrics import Evaluator
    if reference:
        evaluator = Evaluator(loader, [], source='p4_dev_export')
        with _development.ModalityFeatureRecorder(evaluator, model) as recorder:
            for ir in replay(loader, state, device):
                # The two branches are independent before addition.
                evaluator._encode_gallery_feature(model, torch.zeros_like(ir), ir)
        values = recorder.ir
    else:
        values = [model(chunk)[1].cpu() for ir in replay(loader, state, device) for chunk in ir.split(64)]
    data = torch.cat(values).float().numpy()
    if not np.isfinite(data).all() or len(data) != len(loader.dataset):
        raise ValueError('Invalid export')
    return data


def verify(dev, features):
    rows = []
    with np.load(dev, allow_pickle=False) as archive:
        for state, matrix in features.items():
            reference = archive[state+'/f_ir']
            if matrix.shape != reference.shape:
                raise ValueError('Different gallery shapes')
            sample = np.random.default_rng(7).choice(len(matrix), 64, replace=False)
            a, b = matrix[sample].astype(float), reference[sample].astype(float)
            denom = np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)
            cos = np.divide((a*b).sum(1), denom, where=denom > 0, out=np.full_like(denom, -1.))
            rows.extend((float(c) if np.isfinite(c) else -1., state, int(i)) for c, i in zip(cos, sample))
    rows.sort()
    print('X0 worst five', rows[:5], flush=True)
    if rows[0][0] < .999:
        raise ValueError('X0 cosine below 0.999')
    return dict(min_cosine=rows[0][0], worst=rows[:5],
                minima={s: min(c for c, name, _ in rows if name == s) for s in features})


def write(path, features, dev, train, cfg, sources):
    provenance = dict(**cfg, **sources, states=list(features),
                      order_sha256={'dev': order(dev), 'train_ir': order(train)})
    arrays = {s+'/f_ir': np.asarray(x, np.float32) for s, x in features.items()}
    provenance['states'].remove('train')
    arrays.update({'train/raw_pids': train[0], 'dev/raw_pids': dev[0]})
    for k, x in arrays.items():
        if len(x) != len(train[0] if k.startswith('train/') else dev[0]) or not np.isfinite(x).all():
            raise ValueError(k)
    np.savez(path, **arrays, provenance=json.dumps(provenance, sort_keys=True))


def export(a):
    from utils.iotools import load_train_configs
    validate_command(sys.argv[1:], [a.dev, a.train_ir_npz, a.dev_split_file, a.checkpoint, a.config_file])
    annotation, thermal = data_files(a.root_dir, a.dataset)
    dev = image_rows(a.dev, 'dev', annotation, a.dev_split_file, thermal)
    train = image_rows(a.train_ir_npz, 'train_ir', annotation, a.dev_split_file, thermal)
    args = load_train_configs(str(a.config_file))
    if args.dataset_name != ('RGBT-PEDES' if a.dataset == 'rgbt' else 'RGBNT201-PEDES'):
        raise ValueError('Wrong MLM1 configuration')
    if tuple(args.img_size) != (384, 128):
        raise ValueError('Unexpected MLM1 input size')
    args.dev_split_file = str(a.dev_split_file)
    args.training = args.distributed = False
    args.eval_dataset = 'val'
    seed_all(101)
    loader = DataLoader(Images(dev[1], dev[0]), batch_size=args.test_batch_size, shuffle=False)
    sources = dict(dev_sha256=sha256(a.dev), checkpoint_sha256=sha256(a.checkpoint),
                   config_sha256=sha256(a.config_file), batch_size=args.test_batch_size, eval_degrade_seed=2026)
    a.output_dir.mkdir(exist_ok=True, parents=True)
    if a.x0:
        if a.seed != 101 or a.recipe:
            raise ValueError('X0 requires the original s101 encoder')
        model = build_inference_model(args, a.checkpoint, 'cuda')
        result = verify(a.dev, {s: encode(model, loader, s, 'cuda', True) for s in states(a.dev)})
        save(a.output_dir/'x0.json', dict(**result, **sources, order_sha256=order(dev)))
        return
    checkpoint = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    cfg = checkpoint['config']
    if (cfg['train_sha256'] != sha256(a.train_ir_npz) or cfg['weight_sha256'] != sha256(WEIGHT)
            or cfg['dataset'] != a.dataset or cfg['seed'] != a.seed or cfg['recipe'] != a.recipe):
        raise ValueError('Checkpoint source mismatch')
    model = build(cfg['recipe'], cfg['classes'])
    if checkpoint['state'].keys() != model.state().keys():
        raise ValueError('Incomplete trained state')
    model.load_state_dict(checkpoint['state'], strict=False)
    model.cuda().eval()
    features = {s: encode(model, loader, s, 'cuda') for s in states(a.dev)}
    features['train'] = encode(model, DataLoader(Images(train[1], train[0]), batch_size=64), 'clean', 'cuda')
    write(a.output_dir/'b1.npz', features, dev, train, cfg, sources)


if __name__ == '__main__':
    p = parser()
    for name in ('dev', 'checkpoint', 'config_file'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--x0', action='store_true')
    p.add_argument('--seed', type=int, choices=[101, 102, 103], required=True)
    p.add_argument('--recipe', choices=['R1', 'R2'])
    export(p.parse_args())
