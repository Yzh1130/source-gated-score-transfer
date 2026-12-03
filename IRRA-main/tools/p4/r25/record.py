"""Write one held-out cell without retaining rankings across cells."""
from pathlib import Path

import numpy as np

from tools.p4.r25.common import METRICS, TOP, cell_name


def splice_scores(head_order, tail_order):
    queries, gallery = tail_order.shape
    depth = min(10, gallery)
    head = head_order[:, :depth]
    included = np.zeros((queries, gallery), dtype=bool)
    np.put_along_axis(included, head, True, axis=1)
    rest = tail_order[~np.take_along_axis(included, tail_order, axis=1)].reshape(queries, gallery - depth)
    order = np.concatenate((head, rest), axis=1)
    scores = np.empty_like(order)
    np.put_along_axis(scores, order, np.arange(gallery, 0, -1), axis=1)
    return scores


def write_cell(directory, key, scores, methods, fixes, qe, qid, ge, gallery_id, av, positives, order_rows,
               ap_r1, ext_metrics):
    baseline = scores["B*"][0]
    payload = dict(schema=np.int64(1), fit=np.int64(key[0]), mixture=key[1], assignment=np.int64(key[2]),
                   methods=(*methods, *fixes), q=np.asarray(qe, dtype=np.int32), qid=qid,
                   gallery=np.asarray(ge, dtype=np.int32), gallery_id=gallery_id, availability=av.astype(np.int8))
    values = {field: [] for field in (*METRICS, *TOP)}
    for name in (*methods, *fixes):
        if name in fixes:
            head, tail = name.split(">")
            score = splice_scores(order_rows(scores[head][0], baseline), order_rows(scores[tail][0], baseline))
        else:
            score = scores[name][0]
        ap, r1 = ap_r1(score, positives, baseline)
        r5, r10, inp = ext_metrics(score, positives, baseline)
        top = order_rows(score, baseline)[:, :10]
        record = (ap.astype(np.float64), (r1 > 0).astype(np.uint8), (r5 > 0).astype(np.uint8),
                  (r10 > 0).astype(np.uint8), inp.astype(np.float64), ge[top].astype(np.int32), av[top].astype(np.int8),
                  np.take_along_axis(positives, top, axis=1).astype(np.uint8))
        for field, array in zip(values, record):
            values[field].append(array)
    with (Path(directory) / cell_name(*key)).open("xb") as stream:
        np.savez_compressed(stream, **payload, **{field: np.stack(arrays) for field, arrays in values.items()})
