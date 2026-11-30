"""Donor-set association, development selection, and offline diagnostics."""
import numpy as np

DONOR_METHODS = ('QE+M-dH', 'QE+M-dH-k')
QUERY_METHODS = ('QE-DBA', 'QE+M', *DONOR_METHODS)
KAPPAS = (5, 10, 20, 30, 45, 60, 80, 120)


def fit_donor_kappa(episodes):
    """Take the mean log same-identity mass over eligible development rows."""
    totals = np.zeros(len(KAPPAS))
    count = 0
    for *_, g, _ in episodes:
        rows = g['tm'] & g['y_any']
        if not rows.any():
            continue
        j, f, i = g['J'][rows], g['Fi'], g['Ii']
        n = len(j)
        complete = g['CF'][rows] if len(f) else np.empty((n, 0))
        same_complete = g['SF'][rows] if len(f) else np.empty((n, 0), dtype=bool)
        other_ir = j[:, None] != i[None, :]
        links = np.concatenate((complete, np.where(other_ir, g['CI'][rows], -np.inf)), axis=1)
        links -= links.max(axis=1, keepdims=True)
        same = np.concatenate((same_complete, g['SI'][rows] & other_ir), axis=1)
        for idx, kappa in enumerate(KAPPAS):
            logits = kappa * links
            log_total = np.logaddexp.reduce(logits, axis=1)
            log_same = np.logaddexp.reduce(np.where(same, logits, -np.inf), axis=1)
            totals[idx] += (log_same - log_total).sum()
        count += n
    # The first grid value wins a tie, including an empty eligible set.
    table = (totals / count).tolist() if count else [None] * len(KAPPAS)
    return KAPPAS[int(np.argmax(totals))], count, dict(zip(KAPPAS, table))


def donor_update(front, cosine, availability, j, f, main_weights, kappa, r_max, softmax):
    """Return updated scores and the applied donor weights, without using identities."""
    h = np.flatnonzero(availability != 2)
    if not len(j) or not len(f):
        return front, h, np.zeros((len(j), len(h)))
    # Match the legacy post_update reduction and clipping order exactly.
    mass = main_weights.sum(axis=1)
    if r_max < 1:
        scale = np.minimum(1.0, r_max / np.maximum(mass, 1e-300))
        mass = (main_weights * scale[:, None]).sum(axis=1)
    mask = j[:, None] != h[None, :]
    association = softmax(kappa * cosine[np.ix_(j, h)], mask)
    weights = mass[:, None] * association
    scores = front.copy()
    scores[:, j] = (1 - mass)[None, :] * front[:, j] + front[:, h] @ weights.T
    return scores, h, weights


def donor_mass(weights, j, h, availability, identities):
    """Average the four applied mass components over all IR-only recipients."""
    same = identities[j, None] == identities[h][None, :]
    full = availability[h][None, :] == 0
    masks = (same & full, same & ~full, ~same & full, ~same & ~full)
    names = ('same_full', 'same_ir_only', 'other_full', 'other_ir_only')
    return {key: float((weights * mask).sum(axis=1).mean()) if len(j) else None
            for key, mask in zip(names, masks)}
