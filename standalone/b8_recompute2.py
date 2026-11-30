# 只读取存档的运行参数，重新执行冻结的 r17_const.py（一个单元、缩减评估范围），把拟合得到的参数写到新目录；
# 不改动任何已有文件。CPU 运行，不用 GPU。
import os, sys, json, runpy, contextlib, time
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[k] = '1'
SRC_DIR = sys.argv[1]            # 存档单元目录，例如 /root/autodl-tmp/p4_r17_out/const/s101_f7001
NEW_DIR = sys.argv[2]            # 新输出目录（必须不存在）
MIXES = sys.argv[3].split(',')   # 缩减后的评估混合，例如 M0,M4
ASEEDS = sys.argv[4].split(',')  # 缩减后的分配种子，例如 7031
GUARD = sys.argv[5] if len(sys.argv) > 5 else None   # 可选：第十八轮的 run_frozen.py，对 anyh/srci/gateC 三个辅助头施加与原运行相同的单类保护
import glob
rec = json.load(open(glob.glob(os.path.join(SRC_DIR, 'r12_*_run_record.json'))[0]))
script = rec['script']; A = dict(rec['args'])
if not os.path.isfile(script): raise SystemExit('存档记录的脚本不存在: ' + script)
if os.path.exists(NEW_DIR): raise SystemExit('新目录已存在，拒绝覆盖: ' + NEW_DIR)
os.makedirs(NEW_DIR)
tag_old = A['tag']; A['tag'] = 'b8_' + tag_old; A['out'] = NEW_DIR
A['mixes'] = MIXES; A['assign_seeds'] = [int(x) for x in ASEEDS]
for k in ('const_curve', 'timing', 'perq_ext'): A[k] = False
argv = [script]
for k, v in A.items():
    if v is None or v is False: continue
    if v is True: argv.append('--' + k); continue
    if isinstance(v, (list, tuple)):
        if len(v) == 0: continue
        argv.append('--' + k); argv += [str(x) for x in v]; continue
    argv += ['--' + k, str(v)]
print('[运行目录]', os.getcwd()); print('[脚本]', script, '| sha 记录', str(rec.get('script_sha256'))[:12])
print('[参数]', ' '.join(argv[1:]))
events = []; guard_sha = None
import sklearn.linear_model as _lm, hashlib as _hl
_orig_lr = _lm.LogisticRegression
if GUARD:
    import importlib.util, linecache
    guard_sha = _hl.sha256(open(GUARD, 'rb').read()).hexdigest()
    _spec = importlib.util.spec_from_file_location('run_frozen', GUARD); _rf = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_rf)
    linecache.checkcache(script); _lm.LogisticRegression = _rf.guarded_class(script, events)
    print('[保护]', GUARD, '| sha', guard_sha[:12], '| 受保护的头', list(_rf.GUARDED_HEADS))
sys.argv = argv; t0 = time.time()
log = open(os.path.join(NEW_DIR, 'stdout.log'), 'w')
try:
    with contextlib.redirect_stdout(log): g = runpy.run_path(script, run_name='__main__')
finally:
    _lm.LogisticRegression = _orig_lr; log.close()
print('[耗时/s]', round(time.time() - t0, 1), '| 单类保护触发次数', len(events), [e['head'] for e in events])
import numpy as np
def arr(x): return np.asarray(x).tolist()
out = dict(source_unit=SRC_DIR, script=script, script_sha256_recorded=rec.get('script_sha256'), argv=argv[1:],
           gate_main=dict(name='src2N (QE+M 的门控): 输入 [z(f1F), z(Delta), z(ctx2_1), z(ctx2_2)]', coef=arr(g['src2N'].coef_), intercept=arr(g['src2N'].intercept_), classes=arr(g['src2N'].classes_)),
           gate_src2f=dict(name='src2 (QE+SRC2f / QE+EM 的逐项门控): 输入 [z(f1F), z(Delta)]', coef=arr(g['src2'].coef_), intercept=arr(g['src2'].intercept_)),
           std_items=dict(note='X 的 9 列为 [f1F, f2F, f1F-f2F, f1I, f2I, f1F-f1I, recip, lrank, fracF]；门控用第 0、5 列', mu_x=arr(g['mu_x']), sd_x=arr(g['sd_x'])),
           std_ctx2=dict(mu_c2=arr(g['mu_c2']), sd_c2=arr(g['sd_c2'])),
           em_prior_pi_t=float(g['pi_tr']),
           caet_gp_link=dict(kappa=float(g['kap']), theta=float(g['th'])),
           kappa=dict(ka=float(g['ka']), ka_fitted=float(g['ka_fitted']), kb=float(g['kb']), kc=float(g['kc'])),
           platt=dict(note='按可用性 0/1/2 = clean/rgb_missing/ir_missing；(w0, w1, mu, sd)，logit = w0 + w1 (x - mu)/sd', **{str(k): arr(v) for k, v in g['cal'].items()}),
           chosen={k: str(v) for k, v in g['chosen'].items()},
           guard=dict(run_frozen=GUARD, sha256=guard_sha, events=events))
json.dump(out, open(os.path.join(NEW_DIR, 'b8_params.json'), 'w'), indent=1)
print('[参数已写入]', os.path.join(NEW_DIR, 'b8_params.json'))
for k in ('gate_main', 'gate_src2f', 'std_ctx2', 'em_prior_pi_t', 'caet_gp_link', 'kappa'): print('  ', k, json.dumps(out[k]))
print('   mu_x[0,5]', [out['std_items']['mu_x'][i] for i in (0, 5)], 'sd_x[0,5]', [out['std_items']['sd_x'][i] for i in (0, 5)])
# 与存档结果逐格比对（只比对本次算过的单元）
import pandas as pd
for nm in ('cells', 'diag_cells'):
    old = pd.read_csv(glob.glob(os.path.join(SRC_DIR, f'r12_*_{nm}.csv'))[0]); new = pd.read_csv(os.path.join(NEW_DIR, f'r12_{A["tag"]}_{nm}.csv'))
    keys = [c for c in ('split', 'fold', 'evalset', 'mixture', 'aseed', 'method') if c in old.columns and c in new.columns]
    m = old.merge(new, on=keys, suffixes=('_old', '_new'))
    num = [c for c in old.columns if c not in keys and c + '_new' in m.columns and pd.api.types.is_numeric_dtype(old[c])]
    diff = max(float((m[c + '_old'] - m[c + '_new']).abs().max()) for c in num) if len(m) and num else float('nan')
    print(f'[比对 {nm}] 新算行数 {len(new)}，与存档对上 {len(m)} 行，数值列 {len(num)} 个，最大绝对差 {diff:.3e}')
so, sn = json.load(open(glob.glob(os.path.join(SRC_DIR, 'r12_*_selection.json'))[0])), json.load(open(os.path.join(NEW_DIR, f'r12_{A["tag"]}_selection.json')))
print('[比对 selection.json]', '一致' if so == sn else '不同', '| 条目', len(so), len(sn))
