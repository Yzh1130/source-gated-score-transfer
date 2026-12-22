# -*- coding: utf-8 -*-
"""论文4 第十八轮补充（只读）：从冻结评估已写出的 diag_cells.csv 汇总实际迁移权重中的正确/错误质量与门控大小。

不读特征档案，不重算链接、权重或排名，只读诊断表。诊断定义见冻结 r15_test.py 文件头与写表处：
  W        实际迁移权重：来源门控 r_j × 关联 a_jk（a 在完整项集合 F 上按行归一，故 F 非空时行和 = r_j）
  frac_src 仅红外项中有同身份完整项（y_src=1）的比例
  coverage 有来源的仅红外项上，落在同身份完整项上的质量均值，即 r_j·m_j 的均值（m_j 为关联分给同身份完整项的质量）
  leak     无来源的仅红外项上的总质量均值，即这些项的门控 r_j 均值（不存在正确来源，全部质量都错）
  wrong_mass 全部仅红外项上落在其他身份完整项上的质量均值
  cover50  有来源项中正确质量 ≥ 0.5 的比例；auc 以总质量区分有无来源的 AUC
派生量（逐单元计算，再按单元平均）：
  r_src     = coverage + (wrong_mass − (1 − frac_src)·leak) / frac_src   有来源项上的门控均值（frac_src = 1 时第二项的 leak 部分为 0）
  wrong_src = r_src − coverage                                          有来源项上落到其他身份完整项的质量均值
QE+NoGate 的 W 就是关联 a 本身（门控恒为 1，上限在打分时才施加），所以它的 coverage 等于 m_j 的均值，
即"关联分给同身份完整项的质量"，与门控无关；QE+Const 的 coverage = γ·m 的均值。
单元里没有仅红外项或 F 为空时，冻结代码不写该行：这类单元按"未定义"处理，只报告单元数，不当作 0。
用法：python r18_diag_read.py [--root /root/autodl-tmp] [--out 目录]
"""
import argparse, glob, os, re, sys
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='/root/autodl-tmp')
ap.add_argument('--out', default=None, help='写出逐种子汇总 CSV 的目录（默认 <root>/p4_r18x）')
a = ap.parse_args()
OUT = a.out or os.path.join(a.root, 'p4_r18x')

# (数据集, 子目录, 只取的方法)
SOURCES = [('RGBNT201 全量', 'p4_r18_out/test/constrained', ('QE+M',)),
           ('RGBNT201 全量', 'p4_r18_out/const', ('QE+NoGate', 'QE+Const')),
           ('RGBNT201 全量', 'p4_r18_out/xcam', ('QE+M-xcam',)),
           ('RGBNT201 子集', 'p4_r18_out/subset/test/constrained', ('QE+M',)),
           ('RGBNT201 子集', 'p4_r18_out/subset/const', ('QE+NoGate', 'QE+Const')),
           ('RGBT-PEDES', 'p4_r17_out/const', ('QE+M', 'QE+NoGate', 'QE+Const'))]
MIX = ['M4', 'M6c', 'M1g', 'M4c60', 'M9', 'M10', 'M4c25', 'M4c50', 'M4c75', 'M5e', 'M5f', 'M4id']
COLS = ['n_ironly', 'frac_src', 'coverage', 'cover50', 'r_src', 'wrong_src', 'leak', 'auc']
NEED = ['evalset', 'mixture', 'aseed', 'method', 'n_ironly', 'frac_src', 'wrong_mass', 'leak', 'coverage', 'cover50', 'auc']


def r_src(row):
    f = row['frac_src']
    if not np.isfinite(f) or f <= 0 or not np.isfinite(row['coverage']): return np.nan
    lk = row['leak'] if (f < 1 and np.isfinite(row['leak'])) else 0.0
    return row['coverage'] + (row['wrong_mass'] - (1.0 - f) * lk) / f


frames = []
print('r18_diag_read：只读汇总已有 diag_cells.csv（不重算权重或排名）')
for label, sub, methods in SOURCES:
    files = sorted(glob.glob(os.path.join(a.root, sub, 's*_f*', 'r12_*_diag_cells.csv')))
    print(f'  {label:12s} {sub:38s} 文件 {len(files)} 个')
    for p in files:
        m = re.search(r's(\d+)_f(\d+)', os.path.basename(os.path.dirname(p)))
        d = pd.read_csv(p)
        miss = [c for c in NEED if c not in d.columns]
        if miss: print(f'    跳过 {p}：缺列 {miss}'); continue
        d = d[(d['evalset'].astype(str) == 'test') & d['method'].isin(methods)].copy()
        d['dataset'], d['source'], d['seed'], d['fit'] = label, sub, int(m.group(1)), int(m.group(2))
        frames.append(d)
if not frames: sys.exit('没有读到任何诊断行')
D = pd.concat(frames, ignore_index=True)
D['r_src'] = D.apply(r_src, axis=1)
D['wrong_src'] = D['r_src'] - D['coverage']
os.makedirs(OUT, exist_ok=True)
D.to_csv(os.path.join(OUT, 'diag_cells_selected.csv'), index=False)
G = D.groupby(['dataset', 'method', 'seed', 'mixture'])
S = G[COLS].mean()
S['n_cells'] = G.size()
S = S.reset_index()
S.to_csv(os.path.join(OUT, 'diag_summary_by_seed.csv'), index=False)


def fmt(v, w=6):
    return f'{v:{w}.3f}' if np.isfinite(v) else f'{"—":>{w}}'


print('\n三种子均值（每个种子先对 3 次拟合 × 5 个分配种子的单元取均值）；— 表示该混合上无定义；n 为每个种子的单元数')
for (ds, me), T in S.groupby(['dataset', 'method'], sort=False):
    mixes = [x for x in MIX if x in set(T['mixture'])]
    print(f'\n== {ds} | {me} | 种子 {sorted(T["seed"].unique())}')
    print('  ' + f'{"":10s}' + ''.join(f'{x:>7s}' for x in mixes))
    for c in COLS + ['n_cells']:
        vals = []
        for x in mixes:
            v = T[T['mixture'] == x][c].astype(float)
            vals.append(np.nanmean(v) if v.notna().any() else np.nan)
        if c == 'n_cells': print('  ' + f'{"n":10s}' + ''.join(f'{int(v):7d}' if np.isfinite(v) else f'{"—":>7s}' for v in vals))
        elif c == 'n_ironly': print('  ' + f'{c:10s}' + ''.join(f'{v:7.1f}' if np.isfinite(v) else f'{"—":>7s}' for v in vals))
        else: print('  ' + f'{c:10s}' + ''.join(' ' + fmt(v) for v in vals))
    lo = []
    for x in mixes:
        v = T[T['mixture'] == x]['coverage'].astype(float)
        lo.append(f'{v.min():.3f}–{v.max():.3f}' if v.notna().any() else '—')
    print('  coverage 逐种子范围：' + '；'.join(f'{x} {r}' for x, r in zip(mixes, lo)))
print(f'\n已写出：{OUT}/diag_cells_selected.csv、{OUT}/diag_summary_by_seed.csv')
print('R18Y DONE')
