"""Pure probability maps, operating-point selection and cost/gain envelopes."""
from collections.abc import Mapping
import numpy as np

ETA_GRID = (0.5, 0.75, 1.0, 1.5, 2.0)
LAMBDA_GRID = tuple(i / 10 for i in range(1, 11))
TIE_TOLERANCE = 1e-12


def map_signal(signal, lam, eta):
    """Apply lambda * s**eta without changing the supplied probabilities."""
    signal = np.asarray(signal)
    if not np.isfinite(lam) or lam < 0 or not np.isfinite(eta) or eta <= 0:
        raise ValueError('lambda must be nonnegative and eta positive, both finite')
    if not np.isfinite(signal).all() or np.any((signal < 0) | (signal > 1)):
        raise ValueError('signal must contain finite probabilities in [0, 1]')
    return float(lam) * signal ** float(eta)


def _point_row(row, r10_limit):
    lam, eta = float(row['lambda']), float(row.get('eta', 1.0))
    if not np.isfinite(lam) or lam <= 0 or not np.isfinite(eta) or eta <= 0:
        raise ValueError('selection lambda and eta must be finite and positive')
    arrays = {key: np.asarray(row[key], dtype=float) for key in ('dmAP', 'dR1', 'dR10')}
    sizes = {a.size for a in arrays.values()}
    if len(sizes) != 1 or not next(iter(sizes)) or any(a.ndim != 1 or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError('selection metrics must be finite, nonempty aligned vectors')
    result = {'lambda': lam, 'eta': eta, **{key: a.tolist() for key, a in arrays.items()}}
    result.update(mean_dmAP=float(np.mean(arrays['dmAP'])),
                  worst_dR1=float(np.min(arrays['dR1'])), worst_dR10=float(np.min(arrays['dR10'])))
    result['feasible'] = result['worst_dR1'] >= -0.5 and result['worst_dR10'] >= r10_limit
    return result


def select_2d(table, rule='R1', r10_limit=None):
    """Choose a development operating point using per-type constraints.

    Input rows have lambda/eta and aligned dmAP/dR1/dR10 vectors. Feasible
    points maximize mean dmAP; if none are feasible, maximize worst dR10.
    Values less than 1e-12 apart tie, then smaller lambda, abs(log eta), eta.
    The returned table contains every point and its unrounded statistics.
    """
    if rule in (1, 'R1'):
        limit = -1.0
    elif rule in (2, 'R2'):
        limit = -2.0
    else:
        raise ValueError('rule must be R1 or R2')
    if r10_limit is not None:
        if float(r10_limit) not in (-1.0, -2.0):
            raise ValueError('r10_limit must be -1 or -2')
        limit = float(r10_limit)
    rows = [_point_row(row, limit) for row in table]
    if not rows:
        raise ValueError('Empty two-dimensional grid')
    if len({(row['lambda'], row['eta']) for row in rows}) != len(rows):
        raise ValueError('Duplicate lambda/eta grid point')
    tie_key = lambda row: (row['lambda'], abs(float(np.log(row['eta']))), row['eta'])
    rows.sort(key=tie_key)
    feasible = [row for row in rows if row['feasible']]
    pool = feasible or rows
    key = 'mean_dmAP' if feasible else 'worst_dR10'
    maximum = max(row[key] for row in pool)
    tied = [row for row in pool if maximum - row[key] < TIE_TOLERANCE]
    chosen = min(tied, key=tie_key)
    return {**chosen, 'feasible': bool(feasible), 'rule': 'R1' if limit == -1 else 'R2',
            'r10_limit': limit, 'table': rows, 'tie_triggered': len(tied) > 1,
            'tie_objective': key, 'tie_candidates': tied if len(tied) > 1 else []}


def _points(points, include_origin=True):
    values = []
    for row in points:
        if isinstance(row, Mapping):
            loss = row.get('L', max(0.0, -float(row['C'])) if 'C' in row else None)
            gain = row['G']
        else:
            loss, gain = row
        values.append((float(loss), float(gain)))
    if include_origin:
        values.append((0.0, 0.0))
    array = np.asarray(values, dtype=float).reshape(-1, 2)
    if not len(array) or not np.isfinite(array).all() or np.any(array[:, 0] < 0):
        raise ValueError('envelope requires finite nonnegative costs and finite gains')
    return array


def frontier(points, include_origin=True):
    """Return nondominated (cost, gain) points in ascending cost order."""
    points = _points(points, include_origin)
    by_cost = {}
    for loss, gain in points:
        by_cost[float(loss)] = max(float(gain), by_cost.get(float(loss), -np.inf))
    result, maximum = [], -np.inf
    for loss, gain in sorted(by_cost.items()):
        if gain > maximum:
            result.append((loss, gain))
            maximum = gain
    return np.asarray(result, dtype=float)


def envelope(points, grid=None, include_origin=True):
    """Build a monotone frontier with constant endpoint extension.

    Lmax records the largest available grid cost, including dominated points;
    frontier_Lmax records the final nondominated cost. Only the frontier is
    interpolated, with constant values outside its observed cost interval.
    """
    points = _points(points, include_origin)
    edge = frontier(points, include_origin=False)
    result = {'frontier': edge.tolist(), 'Lmax': float(np.max(points[:, 0])),
              'frontier_Lmax': float(edge[-1, 0])}
    if grid is not None:
        grid = np.asarray(grid, dtype=float)
        if not np.isfinite(grid).all():
            raise ValueError('envelope grid must be finite')
        result.update(grid=grid.tolist(), values=np.interp(grid, edge[:, 0], edge[:, 1]).tolist())
    return result


def s2_statistic(points_M, points_DQ, lmax_source="raw"):
    """Compare two envelopes on 21 common costs or the small-cost fallback."""
    m, dq = _points(points_M), _points(points_DQ)
    if lmax_source not in ('raw', 'frontier'):
        raise ValueError('lmax_source must be raw or frontier')
    raw_m, raw_dq = float(m[:, 0].max()), float(dq[:, 0].max())
    maximum_m = raw_m if lmax_source == 'raw' else float(frontier(m, False)[-1, 0])
    maximum_dq = raw_dq if lmax_source == 'raw' else float(frontier(dq, False)[-1, 0])
    common = min(maximum_m, maximum_dq)
    if common < 0.05:
        m_value = float(m[m[:, 0] <= 0.05, 1].max())
        dq_value = float(dq[dq[:, 0] <= 0.05, 1].max())
        grid = np.array([0.05]);mv = np.array([m_value]);dv = np.array([dq_value])
    else:
        grid = np.linspace(0.0, common, 21)
        mv = np.asarray(envelope(m, grid, include_origin=False)['values'])
        dv = np.asarray(envelope(dq, grid, include_origin=False)['values'])
    difference = dv - mv
    return {'S2': float(np.mean(difference)), 'grid': grid.tolist(), 'M': mv.tolist(),
            'DQ': dv.tolist(), 'difference': difference.tolist(),
            'Lmax_M': maximum_m, 'Lmax_DQ': maximum_dq, 'small_cost': bool(common < 0.05),
            'lmax_source': lmax_source, 'raw_Lmax_M': raw_m, 'raw_Lmax_DQ': raw_dq,
            'M_frontier': frontier(m, False).tolist(), 'DQ_frontier': frontier(dq, False).tolist()}


def envelope_s2(points_M, points_DQ, lmax_source="raw"):
    return s2_statistic(points_M, points_DQ, lmax_source)['S2']
