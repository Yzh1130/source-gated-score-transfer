import csv
import pickle
import numpy as np
from test_r31_eval import evaluate, SCRIPT, TRANSFER
from tools.p4.r19.r19_judge import extract_function
from tools.p4.r32 import baselines as b

NEW = TRANSFER / "r32_eval.py"


def test_defaults(tmp_path):
    tmp_path = tmp_path/"p4_r32_out"
    tmp_path.mkdir()
    assert evaluate(tmp_path, SCRIPT) == evaluate(tmp_path, NEW)


def test_walk():
    p = np.array([[1., .5, 0., -.1, -.2]])
    rank = np.arange(5)[None, :]
    sim = np.eye(5)
    # Uniform two-neighbour walk preserves the mean and scales deviations by 2/5.
    np.testing.assert_allclose(b.solve_walk(p[0, :3], sim[:3, :3], .5, .1), [.7, .5, .3])
    zero = b.walk(p, sim, (3, 0, .1), rank)
    assert np.array_equal(np.argsort(-zero), rank)
    assert np.all(zero[:, :3] >= 2)
    assert np.all(b.walk(np.ones_like(p), sim, (3,.5,.1), rank)[0,:3] == 2)
    order = np.argsort(-b.walk(p, sim, (3, .7, .1), rank))
    np.testing.assert_array_equal(order[:, 3:], rank[:, 3:])


def test_bridge():
    q = np.array([[1., .5, -1.], [0, 1., .5]])
    g = np.array([[1., .5, 0.], [.5, 1., .5], [0., .5, 1.]])
    av = np.array([0, 0, 1])
    a = b.bridge(q, g, av, .5, block=1)
    np.testing.assert_allclose(a[0], [0, -.5, -np.sqrt(2)])
    assert a.dtype == np.float32
    np.testing.assert_array_equal(a, b.bridge(q, g, av, .5, block=3))
    np.testing.assert_array_equal(b.bridge(q, np.eye(3)*2-1, av, 1.), -b.distance(q))
    np.testing.assert_array_equal(a, b.bridge(q, g, av, .5, limit=200))


def test_mix():
    for name, (_, p, q) in b.MIX.items():
        a = b.mixture(name, 200000, 7031)
        assert np.array_equal(a, b.mixture(name, len(a), 7031))
        assert abs((a == "rgb_missing").mean() - p) < .005
        assert abs((a == "ir_missing").mean() - q) < .005


def test_gp_and_cut():
    p = np.random.default_rng(4).random((3, 6))
    w = np.eye(6)[::-1] * .6
    gp, qe = [extract_function(path, "gp_update", {"np": np}) for path in (SCRIPT, NEW)]
    assert np.array_equal(gp(p, w, .75), qe(p, w, .75))
    sm = extract_function(SCRIPT, "softmax_rows", {"np": np})
    gate = p[:, :1]
    a = gate*sm(10*p, np.ones_like(p, bool))
    assert np.array_equal(a, b.truncate(p, gate, 10, 6, sm))
    t = b.truncate(p, gate, 10, 2, sm)
    np.testing.assert_allclose(t.sum(1), gate[:, 0])
    assert np.all((t > 0).sum(1) == 2)


def test_enabled(tmp_path):
    from tools.p4.r32.driver import METHODS
    tmp_path = tmp_path/"p4_r32_out"
    tmp_path.mkdir()
    evaluate(tmp_path, NEW, ["--methods", *METHODS, "--mixes", "M4", *b.MIX])
    from tools.p4.r19.r19_judge import one
    with one(tmp_path/"out", "r12_*_cells.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    # The shared R31 fixture also requests the lambda and constant curves.
    assert sum(row["method"] in METHODS for row in rows) == len(METHODS)*6
    with next((tmp_path/"out").glob("*_perq_ext.pkl")).open("rb") as fp:
        data = pickle.load(fp)
        rec = data["records"]
    for mix in b.MIX:
        def get(m):
            return rec[7001, "test", mix, 7031, m]
        assert get("QE+M-k10")
        for key in ("AP", "R1", "R5", "R10", "mINP"):
            np.testing.assert_array_equal(get("QE+M")[key], get("QE+M-k50")[key])
        if mix.startswith("BD"):
            meta = data["meta"]["bd"][7001,"test",mix,7031]
            assert meta["unchanged"] and "positive_rgb_only" in meta

def test_calibration():
    q, g, pos = np.arange(3), np.arange(5), np.eye(3,5)
    def build(x, y, state):
        assert x is q and y is g
        return state[0]
    def fit(x,y):
        assert np.array_equal(y,pos.ravel())
        return x[0]
    states = ["clean","rgb_missing","ir_missing"]
    assert b.calibrate(build,q,g,pos,lambda s:np.full(pos.shape, states.index(s)),fit) == {i:i for i in range(3)}


def test_standalone(tmp_path):
    path = tmp_path/"p4_r32_out"
    path.mkdir()
    for method in ("QE+GP-same","QE+GSRW","QE+M-k10"):
        evaluate(path, NEW, ["--methods",method])
        with next((path/"out").glob("*_perq_ext.pkl")).open("rb") as fp:
            result = pickle.load(fp)
        assert "bd" not in result["meta"]
        assert any(k[-1]==method for k in result["records"])
