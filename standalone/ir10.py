import json, os, pickle, sys
import numpy as np
ROOTS = ['/root/autodl-tmp/p4_r17_out/const', '/root/autodl-tmp/p4_r18_out/const',
         '/root/autodl-tmp/p4_r18_out/subset/const']
GROUPS = [('A', ['M4', 'M6c', 'M1g', 'M4c60', 'M9']), ('B', ['M5e', 'M5f', 'M4id'])]
MIX = ['M4', 'M6c', 'M1g', 'M4c60', 'M9', 'M5e', 'M5f', 'M4id']
SEEDS = (101, 102, 103)
FITS = (7001, 7002, 7003)
BOOT = 4000
def stop(m):
  print('STOP: ' + m, flush=True)
  sys.exit(3)
def pick(d, h, t):
  f = sorted(x for x in os.listdir(d) if x.startswith(h) and x.endswith(t))
  if len(f) != 1:
    stop('need one file %s ... %s in %s, found %d' % (h, t, d, len(f)))
  return os.path.join(d, f[0])
def idents(rec):
  a = rec['args']
  zd = np.load(os.path.join(a['feats'], a['base'] + '.npz'))
  zt = np.load(a['test_npz'])
  off = int(max(zd['clean/txt_pids'].max(), zd['clean/img_pids'].max())) + 1
  tp = np.concatenate([zd['clean/txt_pids'], zt['clean/txt_pids'] + off])
  gp = np.concatenate([zd['clean/img_pids'], zt['clean/img_pids'] + off])
  qr = np.concatenate([zd['clean/query_raw_pids'], zt['clean/query_raw_pids']])
  t2r = dict(zip(tp.tolist(), qr.tolist()))
  return np.array([t2r[p] for p in gp.tolist()]), len(zd['clean/img_pids'])
def check(r, ids, nd, w):
  for k in ('q', 'qid', 'top10', 'top10_av', 'top10_pos'):
    if k not in r:
      stop(w + ': no field ' + k)
  t = r['top10']
  if t.min() < nd or t.max() >= len(ids):
    stop(w + ': top-10 item outside the test archive')
  if not np.array_equal(ids[t] == np.asarray(r['qid'])[:, None], r['top10_pos'] == 1):
    stop(w + ': identities disagree with positive flags')
def reveal(kn, it, av, w):
  it = np.asarray(it).ravel().astype(np.int64)
  av = np.asarray(av).ravel().astype(np.int8)
  p = kn[it]
  if np.logical_and(p >= 0, p != av).any():
    stop(w + ': an item is seen with two availability codes')
  kn[it] = av
  if not np.array_equal(kn[it], av):
    stop(w + ': an item is listed twice with different codes')
def ratio(num, den, W):
  if den.sum() == 0:
    return [np.nan, np.nan, np.nan]
  bn, bd = W.dot(num), W.dot(den)
  v = bn[bd > 0] / bd[bd > 0]
  return [num.sum() / den.sum(), np.percentile(v, 2.5), np.percentile(v, 97.5)]
def pc(x, s=False):
  return ('%+.2f' if s else '%.2f') % (x / 0.01)
def trio(v, s=False):
  return '%s [%s, %s]' % (pc(v[0], s), pc(v[1], s), pc(v[2], s))
def load(root):
  ref, known, cells = None, {}, {}
  for s in SEEDS:
    for fit in FITS:
      d = os.path.join(root, 's%d_f%d' % (s, fit))
      ids, nd = idents(json.load(open(pick(d, 'r12', 'run_record.json'))))
      if ref is None:
        ref = (ids, nd)
      elif nd != ref[1] or not np.array_equal(ids, ref[0]):
        stop(d + ': item identities differ between runs')
      R = pickle.load(open(pick(d, 'r17', 'perq_ext.pkl'), 'rb'))['records']
      for key, r in R.items():
        if key[1] == 'test' and key[2] in MIX:
          kv = (key[2], int(key[3]))
          if kv not in known:
            known[kv] = np.full(len(ids), -1, np.int8)
          for a, b in (('top10', 'top10_av'), ('top1', 'top1_av')):
            if a in r and b in r:
              reveal(known[kv], r[a], r[b], str(key))
      for key in [k for k in R if k[1] == 'test' and k[2] in MIX and k[4] == 'QE-DBA']:
        kb = key[:4] + ('QE+M',)
        ra, rb = R[key], R[kb]
        check(ra, ids, nd, str(key))
        check(rb, ids, nd, str(kb))
        if not np.array_equal(ra['q'], rb['q']):
          stop(str(key) + ': query order differs')
        ha = np.logical_and(ra['top10_pos'] == 1, ra['top10_av'] == 1).any(1)
        hb = np.logical_and(rb['top10_pos'] == 1, rb['top10_av'] == 1).any(1)
        cells[(s, key[2], int(key[3]), fit)] = (np.asarray(ra['qid']), ha, hb)
      del R
      print('  read ' + d, flush=True)
  return ref, known, cells
def report(root):
  print('')
  print('==== root ' + root, flush=True)
  if not os.path.isdir(root):
    print('missing root, skipped')
    return
  (ids, nd), known, cells = load(root)
  test = np.arange(nd, len(ids))
  of = {}
  for i in test.tolist():
    of.setdefault(int(ids[i]), []).append(i)
  elig, cov, codes = {}, [], set()
  for kv, kn in known.items():
    kt = kn[test]
    cov.append(float((kt >= 0).mean()))
    codes.update(kt[kt >= 0].tolist())
    elig[kv] = {p: (1 if (kn[v] == 1).any() else (0 if (kn[v] >= 0).all() else -1)) for p, v in of.items()}
  print('test items %d, test identities %d, no item seen with two codes' % (len(test), len(of)))
  print('availability seen for %s%% of test items on average, lowest %s%%; codes %s'
        % (pc(np.mean(cov)), pc(min(cov)), sorted(codes)), flush=True)
  for g, mixes in GROUPS:
    print('  group %s %s' % (g, mixes))
    rows = []
    for s in SEEDS:
      ks = [k for k in cells if k[0] == s and k[1] in mixes]
      qid = np.concatenate([cells[k][0] for k in ks])
      ha = np.concatenate([cells[k][1] for k in ks])
      hb = np.concatenate([cells[k][2] for k in ks])
      e = np.concatenate([np.array([elig[(k[1], k[2])].get(int(p), -2) for p in cells[k][0].tolist()]) for k in ks])
      if (e == -2).any() or np.logical_and(e != 1, np.logical_or(ha, hb)).any():
        stop('eligibility check failed')
      uq, qi = np.unique(qid, return_inverse=True)
      U = len(uq)
      rix = np.random.default_rng(7).integers(0, U, (BOOT, U))
      W = np.stack([np.bincount(x, minlength=U) for x in rix]).astype(float)
      cnt = lambda m: np.bincount(qi, weights=m.astype(float), minlength=U)
      ok = e == 1
      el, un, al = cnt(ok), cnt(e == -1), cnt(e > -9)
      h0, h1 = cnt(np.logical_and(ha, ok)), cnt(np.logical_and(hb, ok))
      up = int(np.logical_and(np.logical_and(np.logical_not(ha), hb), ok).sum())
      dn = int(np.logical_and(np.logical_and(ha, np.logical_not(hb)), ok).sum())
      p0, p1, dd = ratio(h0, el, W), ratio(h1, el, W), ratio(h1 - h0, el, W)
      wd = el.sum() + un.sum()
      print('    s%d: query-cells %d, eligible %d, unknown %d, identities %d' % (s, al.sum(), el.sum(), un.sum(), U))
      print('      QE-DBA %s -> QE+M %s; diff %s pts' % (trio(p0), trio(p1), trio(dd, True)))
      print('      eligible pairs 0->1 %d, 1->0 %d; unknown as eligible %s -> %s; all queries %s -> %s'
            % (up, dn, pc(h0.sum() / wd), pc(h1.sum() / wd), pc(h0.sum() / al.sum()), pc(h1.sum() / al.sum())), flush=True)
      rows.append([p0[0], p1[0], dd[0]])
    m = np.mean(rows, 0)
    print('    mean of seeds: QE-DBA %s -> QE+M %s, diff %s pts' % (pc(m[0]), pc(m[1]), pc(m[2], True)), flush=True)
for root in ROOTS:
  report(root)
print('IR10 DONE')
