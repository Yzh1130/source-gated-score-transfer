"""Availability-only, transactional source interventions for synthetic checks.

This module is independent of evaluation and driver entry points. Its callback
receives a copy of availability and supplies (E, u) for each IR-only item.
"""
from collections.abc import Mapping
import numpy as np

KINDS = ('I-del', 'I-wrong', 'I-rel')


def _scalar(value):
    return value.item() if isinstance(value, np.generic) else value


def _counts(av):
    return {'full': int(np.sum(av == 0)), 'ir': int(np.sum(av == 1)), 'rgb': int(np.sum(av == 2))}


def _camera_counts(av, cams):
    if cams is None:
        return {}
    return {str(_scalar(cam)): _counts(av[cams == cam]) for cam in np.unique(cams)}


def _labels(label_fn, av):
    """Accept index->(E,u), {'indices','E','u'}, or aligned (E,u) arrays.

    Array outputs may span all items or just np.flatnonzero(av == 1). Returned
    dictionaries always use global item indices. No callback can mutate av.
    """
    indices = np.flatnonzero(av == 1)
    result = label_fn(av.copy())
    if isinstance(result, Mapping) and not {'E', 'u'} <= set(result):
        values = {int(key): value for key, value in result.items()}
        if any(int(i) not in values for i in indices):
            raise ValueError('label_fn omitted IR-only items')
        rows = {int(i): values[int(i)] for i in indices}
    else:
        if isinstance(result, Mapping):
            e, u = np.asarray(result['E']), np.asarray(result['u'])
            supplied_indices = result.get('indices')
            if supplied_indices is not None:
                supplied_indices = np.asarray(supplied_indices)
                if supplied_indices.ndim != 1 or len(set(supplied_indices.tolist())) != len(supplied_indices):
                    raise ValueError('label_fn indices must be unique')
                if e.shape != supplied_indices.shape or u.shape != supplied_indices.shape:
                    raise ValueError('label_fn indexed arrays disagree')
                values = {int(i): (a, b) for i, a, b in zip(supplied_indices, e, u)}
                if any(int(i) not in values for i in indices):
                    raise ValueError('label_fn omitted IR-only items')
                rows = {int(i): values[int(i)] for i in indices}
                e = u = None
            else:
                rows = None
        else:
            if isinstance(result, tuple) and len(result) == 2:
                e, u = map(np.asarray, result)
            else:
                matrix = np.asarray(result)
                if matrix.ndim != 2 or matrix.shape[1] != 2:
                    raise ValueError('label_fn must return E/u arrays or item labels')
                e, u = matrix[:, 0], matrix[:, 1]
            rows = None
        if rows is None:
            if e.ndim != 1 or u.shape != e.shape:
                raise ValueError('label_fn E/u arrays must be aligned vectors')
            if len(e) == len(av):
                e, u = e[indices], u[indices]
            elif len(e) != len(indices):
                raise ValueError('label_fn row count does not match IR-only items')
            rows = {int(i): (a, b) for i, a, b in zip(indices, e, u)}
    clean = {}
    for index, value in rows.items():
        if len(value) != 2:
            raise ValueError('label_fn item must contain E and u')
        e, u = float(value[0]), float(value[1])
        if not np.isfinite(e) or e not in (0.0, 1.0) or not np.isfinite(u) or u < -1e-12 or u > 1 + 1e-12 or u > e + 1e-12:
            raise ValueError('label_fn requires binary E and 0 <= u <= E <= 1')
        clean[index] = (int(e), u)
    return clean


def _receiver_labels(labels, receivers):
    return {'E': [labels[int(i)][0] for i in receivers], 'u': [labels[int(i)][1] for i in receivers]}


def _effective(kind, receivers, before, after, j0=None):
    if not len(receivers):
        return False
    if kind == 'I-del':
        return all(after[int(i)][0] == 0 for i in receivers)
    if kind == 'I-wrong':
        drop = np.mean([before[int(i)][1] for i in receivers]) - np.mean([after[int(i)][1] for i in receivers])
        return all(after[int(i)][0] == 1 for i in receivers) and bool(drop >= 0.10)
    return after[int(j0)][0] == 1 and after[int(j0)][1] >= before[int(j0)][1]


def _pair_changes(before, trial, ids, cams, target_ids, target, modified, distractor_id):
    """Match required opposite transitions first, then unused pool items."""
    down = list(np.flatnonzero((before == 0) & (trial == 1)))
    up = list(np.flatnonzero((before == 1) & (trial == 0)))
    pairs, used = [], set()
    def same_cam(a, b):
        return cams is None or cams[a] == cams[b]
    def add(a, b):
        pairs.append((int(a), int(b), None if cams is None else _scalar(cams[a])))
        used.update((int(a), int(b)))
    remaining_down, remaining_up = [], up.copy()
    for a in down:
        b = next((b for b in remaining_up if same_cam(a, b)), None)
        if b is None:
            remaining_down.append(a)
        else:
            remaining_up.remove(b); add(a, b)
    excluded_ids = set(target_ids) | {target}
    if distractor_id is not None:
        excluded_ids.add(distractor_id)
    def pool(state, partner):
        return next((int(i) for i in range(len(before))
                     if before[i] == state and trial[i] == state and int(i) not in modified
                     and int(i) not in used and _scalar(ids[i]) not in excluded_ids
                     and same_cam(i, partner)), None)
    for a in remaining_down:
        b = pool(1, a)
        if b is None:
            return None
        trial[b] = 0; add(a, b)
    for b in remaining_up:
        a = pool(0, b)
        if a is None:
            return None
        trial[a] = 1; add(a, b)
    return pairs


def _valid_changes(before, trial, receivers, pairs, cams):
    if not np.array_equal(before == 2, trial == 2) or np.any(trial[receivers] != 1):
        return False
    actual_down = set(np.flatnonzero((before == 0) & (trial == 1)).tolist())
    actual_up = set(np.flatnonzero((before == 1) & (trial == 0)).tolist())
    if len(pairs) != len(actual_down) or len(pairs) != len(actual_up):
        return False
    if {p[0] for p in pairs} != actual_down or {p[1] for p in pairs} != actual_up:
        return False
    if _counts(before) != _counts(trial) or _camera_counts(before, cams) != _camera_counts(trial, cams):
        return False
    if cams is not None and any(cams[a] != cams[b] or _scalar(cams[a]) != cam for a, b, cam in pairs):
        return False
    return True


def apply_episode(av, ids, C, cams, kind, rng, prob=0.3, label_fn=None):
    """Apply selected targets in PID order, preserving counts via paired swaps.

    Targets are sampled from initial eligibility before any edit; all selected
    identities are excluded from the pairing pool. Equal links use the lowest
    item index. Pairing is deterministic and consumes no extra random draws.
    Each attempted target commits atomically or returns its original state.
    The returned final_check reports conditions after all targets, without
    undoing an earlier successful target whose condition later changes.
    """
    av, ids, C = np.asarray(av), np.asarray(ids), np.asarray(C)
    if av.ndim != 1 or ids.shape != av.shape or C.shape != (len(av), len(av)):
        raise ValueError('av/ids/C shapes disagree')
    if np.any(~np.isin(av, (0, 1, 2))) or not np.isfinite(C).all():
        raise ValueError('invalid availability or link matrix')
    if cams is not None:
        cams = np.asarray(cams)
        if cams.shape != av.shape:
            raise ValueError('camera shape does not match items')
    if kind not in KINDS or not np.isfinite(prob) or not 0 <= prob <= 1:
        raise ValueError('invalid intervention kind or target probability')
    if not isinstance(rng, np.random.Generator) or not callable(label_fn):
        raise TypeError('rng must be a Generator and label_fn callable')
    initial = av.copy()
    current = initial.copy()
    _labels(label_fn, current)
    eligible = []
    for target in np.unique(ids):
        items = np.flatnonzero(ids == target)
        has_ir = np.any(initial[items] == 1)
        if has_ir and (len(items) >= 2 if kind == 'I-rel' else np.any(initial[items] == 0)):
            eligible.append(_scalar(target))
    target_ids = [target for target in eligible if rng.random() < prob]
    modified, all_pairs, logs = set(), [], []
    for target in target_ids:
        before = current.copy(); trial = before.copy()
        labels_before = _labels(label_fn, before)
        own = np.flatnonzero(ids == target)
        receivers = np.flatnonzero((ids == target) & (before == 1))
        full = np.flatnonzero((ids == target) & (before == 0))
        status, pairs, j0, selected, distractor_id = 'applied', [], None, {}, None
        if kind == 'I-del':
            trial[full] = 1
        elif kind == 'I-wrong':
            if not len(receivers) or not len(full):
                status = 'constraint_violation'
            else:
                links = C[np.ix_(receivers, full)].max(axis=0)
                keep = int(full[int(np.argmin(links))]); selected['k_keep'] = keep
                pool = np.asarray([i for i in range(len(before)) if before[i] == 1 and i not in modified
                                   and _scalar(ids[i]) not in set(target_ids)], dtype=int)
                strength = C[np.ix_(receivers, pool)].max(axis=0) if len(pool) else np.empty(0)
                candidates = np.flatnonzero(strength > float(C[receivers, keep].max()))
                if not len(candidates):
                    status = 'no_stronger_distractor'
                else:
                    pos = int(candidates[int(np.argmax(strength[candidates]))])
                    distractor = int(pool[pos]); selected['distractor'] = distractor
                    distractor_id = _scalar(ids[distractor])
                    trial[full[full != keep]] = 1; trial[distractor] = 0
        else:
            if not len(receivers):
                status = 'constraint_violation'
            else:
                j0 = int(receivers[int(rng.integers(len(receivers)))])
                candidates = own[own != j0]
                if not len(candidates):
                    status = 'constraint_violation'
                else:
                    best = int(candidates[int(np.argmax(C[j0, candidates]))])
                    selected.update(j0=j0, k_best=best)
                    if before[best] == 0:
                        status = 'already_reliable'
                    elif before[best] == 2:
                        status = 'constraint_violation'
                    else:
                        trial[best] = 0
                        receivers = receivers[receivers != best]
        if status == 'applied':
            pairs = _pair_changes(before, trial, ids, cams, target_ids, target, modified, distractor_id)
            if pairs is None:
                status, pairs = 'no_partner', []
            elif not _valid_changes(before, trial, receivers, pairs, cams):
                status = 'constraint_violation'
            else:
                try:
                    labels_trial = _labels(label_fn, trial)
                except (ValueError, TypeError, IndexError, KeyError):
                    status = 'constraint_violation'
                else:
                    if not _effective(kind, receivers, labels_before, labels_trial, j0):
                        status = 'ineffective'
        if status == 'applied':
            current = trial
            modified.update(np.flatnonzero(current != before).tolist())
            all_pairs.extend(pairs)
        else:
            pairs = []
        labels_after = _labels(label_fn, current)
        before_values = _receiver_labels(labels_before, receivers)
        after_values = _receiver_labels(labels_after, receivers)
        logs.append({'kind': kind, 'target_id': target, 'status': status, 'pairs': pairs,
                     'R_X': receivers.tolist(), **selected,
                     'E_before': before_values['E'], 'u_before': before_values['u'],
                     'E_after': after_values['E'], 'u_after': after_values['u'],
                     'counts_before': _counts(before), 'counts_after': _counts(current),
                     'camera_counts_before': _camera_counts(before, cams),
                     'camera_counts_after': _camera_counts(current, cams)})
    final_labels = _labels(label_fn, current)
    final_check = []
    for log in logs:
        receivers = np.asarray(log['R_X'], dtype=int)
        before_labels = {int(i): (e, u) for i, e, u in zip(receivers, log['E_before'], log['u_before'])}
        values = _receiver_labels(final_labels, receivers)
        log.update(E_final=values['E'], u_final=values['u'], counts_final=_counts(current),
                   camera_counts_final=_camera_counts(current, cams))
        final_check.append({'kind': kind, 'target_id': log['target_id'], 'status': log['status'],
                            'condition_met': bool(_effective(kind, receivers, before_labels, final_labels, log.get('j0'))),
                            'E_final': values['E'], 'u_final': values['u']})
    assert _counts(current) == _counts(initial)
    assert _camera_counts(current, cams) == _camera_counts(initial, cams)
    assert np.array_equal(current == 2, initial == 2)
    return current, all_pairs, logs, final_check
