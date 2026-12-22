import numpy as np
from tools.p4.r32 import timing32 as t


def test_blocked():
    rng = np.random.default_rng(7)
    u = t.norm(rng.normal(size=(20, 8)))
    p = rng.random((4, 20))
    full = t.transfer(p, *t.association(u, 0, 5), 5)
    cut = t.transfer(p, *t.association(u, 10, 3), 3)
    np.testing.assert_allclose(cut, full)
    np.testing.assert_array_equal(cut[:, 10:], p[:, 10:])
    np.testing.assert_allclose(t.features(u, 3), t.features(u, 20))


def test_timings():
    stats = t.measure(32, 16, 5, 4)
    assert len(stats) == 9
    for row in stats.values():
        assert row["repeats"] == 5 and row["median_ms"] > 0 and row["peak_alloc_bytes"] > 0
