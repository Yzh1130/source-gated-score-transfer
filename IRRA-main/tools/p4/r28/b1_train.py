"""Fixed-duration training on reduced infrared identities only."""
import argparse
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.p4.r19.driver import save, sha256
from tools.p4.r27.dino_extract import image_rows, data_files
from tools.p4.r27.driver import validate_command
from tools.p4.r28.b1_model import build, WEIGHT


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def partition(ids, seed):
    unique = np.unique(ids)
    held = np.random.default_rng(seed).permutation(unique)[:round(len(unique)*.1)]
    mask = np.isin(ids, held)
    return np.flatnonzero(~mask), np.flatnonzero(mask)


class PK:
    def __init__(self, ids, seed):
        self.rng = np.random.default_rng(seed)
        self.groups = [np.flatnonzero(ids == i) for i in np.unique(ids)]
        self.steps = len(ids)//64
        if len(self.groups) < 16 or not self.steps:
            raise ValueError('Insufficient data for 16 by 4 sampling')

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            groups = self.rng.choice(len(self.groups), 16, replace=False)
            yield [j for i in groups for j in self.rng.choice(self.groups[i], 4, replace=len(self.groups[i]) < 4)]


class Images:
    def __init__(self, files, labels, train=False):
        from datasets.build import build_transforms
        from torchvision import transforms as T
        self.files, self.labels = files, labels
        self.transform = build_transforms((384, 128), aug=train, is_train=train)
        if train:
            self.transform.transforms[0] = T.Resize((384, 128), interpolation=T.InterpolationMode.BICUBIC)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        with Image.open(self.files[i]) as image:
            return self.transform(image.convert('RGB')), int(self.labels[i])


def loss(pre, logits, labels):
    ce = torch.stack([F.cross_entropy(x.float(), labels, label_smoothing=.1) for x in logits]).mean()
    x = F.normalize(pre.float())
    distance = torch.cdist(x, x)
    same = labels[:, None] == labels
    negative = distance.masked_fill(same, torch.inf).amin(1)
    positive = distance.masked_fill(~same, 0).amax(1)
    return ce + (positive - negative + .3).relu().mean()


def optimizer(model):
    groups = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            rate = 1e-5 if model.recipe == 'R2' and name.startswith('visual.') else 3e-4
            decay = 0. if name.startswith('bn.') or name.endswith('bias') else 1e-4
            groups.setdefault((rate, decay), []).append(p)
    return torch.optim.AdamW([dict(params=params, lr=lr, initial_lr=lr, weight_decay=wd)
                              for (lr, wd), params in groups.items()])


@torch.no_grad()
def holdout(model, loader, device):
    model.eval()
    vectors, ids = [], []
    for images, labels in loader:
        vectors.append(model(images.to(device))[1].float().cpu())
        ids.extend(labels.tolist())
    x = F.normalize(torch.cat(vectors))
    scores = x @ x.T
    if not torch.isfinite(scores).all():
        raise ValueError('Invalid holdout features')
    ids = np.array(ids)
    values = []
    for i, row in enumerate(scores.numpy()):
        order = np.argsort(-row, kind='stable')
        hits = np.flatnonzero(ids[order[order != i]] == ids[i]) + 1
        if len(hits):
            values.append(np.mean(np.arange(1, len(hits)+1)/hits))
    if not values:
        raise ValueError('No evaluable held-out query')
    return float(np.mean(values))


def check(record, epoch, score, folder):
    record['holdout'][str(epoch)] = score
    if score < record['holdout']['0']:
        record['status'] = 'collapsed'
    save(folder/'run_record.json', record)
    return record['status'] == 'collapsed'


def train(a):
    start = time.monotonic()
    seed_all(a.seed)
    torch.cuda.reset_peak_memory_stats()
    anno, thermal = data_files(a.root_dir, a.dataset)
    ids, files = image_rows(a.train_ir_npz, 'train_ir', anno, a.dev_split_file, thermal)
    fit, held = partition(ids, a.seed)
    unique, labels = np.unique(ids[fit], return_inverse=True)
    labels = labels.astype(np.int64)
    loader = DataLoader(Images([files[i] for i in fit], labels, True), batch_sampler=PK(labels, a.seed),
                        num_workers=2, persistent_workers=True, pin_memory=True)
    valid = DataLoader(Images([files[i] for i in held], ids[held]), batch_size=64)
    epochs = 1 if a.smoke else 60
    cfg = dict(recipe=a.recipe, dataset=a.dataset, seed=a.seed, classes=len(unique), epochs=epochs,
               weight_sha256=sha256(WEIGHT), train_sha256=sha256(a.train_ir_npz))
    model = build(a.recipe, len(unique)).cuda()
    opt = optimizer(model)
    folder = a.output_dir
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'last.pth').exists():
        raise FileExistsError(folder/'last.pth')
    record = dict(**cfg, status='running', holdout={}, loss=[], steps=len(loader), held_ids=np.unique(ids[held]).tolist())
    for epoch in range(epochs+1):
        if epoch:
            model.train()
            factor = epoch/5 if epoch <= 5 else .01 + .495*(1+math.cos(math.pi*(epoch-5)/55))
            for group in opt.param_groups:
                group['lr'] = group['initial_lr']*factor
            total = 0.
            for images, labels in loader:
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    pre, _, logits = model(images.cuda())
                value = loss(pre, logits, labels.cuda())
                if not torch.isfinite(value):
                    raise FloatingPointError('Nonfinite loss')
                value.backward()
                opt.step()
                total += value.item()
            record['loss'].append(total/len(loader))
            print(epoch, record['loss'][-1], flush=True)
        if epoch % 10 == 0 or epoch == epochs:
            score = holdout(model, valid, 'cuda')
            record.update(wall_seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated())
            if check(record, epoch, score, folder):
                return
        save(folder/'run_record.json', record)
    torch.save(dict(config=cfg, state=model.state()), folder/'last.pth')
    record.update(status='complete', wall_seconds=time.monotonic()-start)
    save(folder/'run_record.json', record)


def parser():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--dataset', choices=['rgbt', 'rgbnt'], required=True)
    for name in ('root_dir', 'dev_split_file', 'train_ir_npz', 'output_dir'):
        p.add_argument('--'+name, type=Path, required=True)
    return p


if __name__ == '__main__':
    p = parser()
    p.add_argument('--seed', type=int, choices=[101, 102, 103], required=True)
    p.add_argument('--recipe', choices=['R1', 'R2'], required=True)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    validate_command(sys.argv[1:], [args.dev_split_file, args.train_ir_npz])
    train(args)
