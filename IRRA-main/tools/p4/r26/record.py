"""Append allocation controls to a held-out R25 record."""
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from tools.p4.r25.common import METRICS, cell_name


def allocation_coefficients(mass, key, variants, repetitions, seed_tag):
    """Use the actual capped masses in the gallery order of its IR-only items."""
    if not np.isfinite(mass).all():
        raise ValueError(f"{key}: non-finite QE+M mass")
    versions = {}
    if "gmean" in variants:
        total = math.fsum(mass)
        mean = mass.copy()
        if mass.size and not np.all(mass == mass[0]):
            mean.fill(total / mass.size)
        if abs(math.fsum(mean) - total) > 1e-12:
            raise ValueError(f"{key}: gmean does not preserve total mass")
        versions["QE+M-gmean"] = mean

    permutations, seeds = [], []
    if "perm" in variants:
        ordered = np.sort(mass)
        for number in range(1, repetitions + 1):
            label = json.dumps([seed_tag, *key, number], separators=(",", ":"), ensure_ascii=False)
            seed = int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:8], "big")
            permutation = np.random.default_rng(seed).permutation(len(mass))
            replacement = mass[permutation]
            if not np.array_equal(np.sort(replacement), ordered):
                raise ValueError(f"{key}: permutation {number} does not preserve the coefficient multiset")
            permutations.append(permutation)
            seeds.append(seed)
            versions[f"QE+M-perm-{number}"] = replacement
    return versions, np.asarray(permutations, dtype=np.int32).reshape(len(seeds), len(mass)), seeds


def append_allocation(directory, key, variants, repetitions, seed_tag, scores, gallery, positives,
                      cap_transfer, post_update, ap_r1, ext_metrics):
    j, complete = gallery["J"], gallery["Fi"]
    main_scores, main_weights = scores["QE+M"]
    mass = cap_transfer(main_weights)[1]
    ctx = cap_transfer(scores["QE+CtxOnly"][1])[1]
    versions, permutations, seeds = allocation_coefficients(mass, key, variants, repetitions, seed_tag)
    payload = dict(r26_methods=list(versions), r26_J=np.asarray(j, dtype=np.int32), r26_r=mass, r26_ctx=ctx,
                   r26_pi=permutations, r26_seeds=np.asarray(seeds, dtype=np.uint64))
    baseline = scores["B*"][0]
    values = {field: [] for field in METRICS}
    for replacement in versions.values():
        score = main_scores
        if len(j) > 1 and complete.size and not np.array_equal(replacement, mass):
            score = post_update(scores["QE-DBA"][0], j, complete, replacement[:, None] * gallery["r26_association"],
                                mass=replacement)
        ap, r1 = ap_r1(score, positives, baseline)
        r5, r10, inp = ext_metrics(score, positives, baseline)
        record = (ap.astype(np.float64), (r1 > 0).astype(np.uint8), (r5 > 0).astype(np.uint8),
                  (r10 > 0).astype(np.uint8), inp.astype(np.float64))
        for field, array in zip(METRICS, record):
            values[field].append(array)
        del score
    payload.update({f"r26_{field}": np.stack(arrays) for field, arrays in values.items()})

    # NPZ is a ZIP of NPY members. Append only new members, preserving R25 entries.
    with ZipFile(Path(directory) / cell_name(*key), "a", compression=ZIP_DEFLATED) as cell:
        for field, array in payload.items():
            with cell.open(f"{field}.npy", "w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asarray(array), allow_pickle=False)
