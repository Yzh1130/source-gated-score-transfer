import unittest

from tools.p4.r19 import r19_judge as r19
from tools.p4.r23 import r23_judge


def points(value, lo=None, hi=None, rank=0.):
    return {"metrics": {"AP": {"mean": value, "lo": value - .1 if lo is None else lo,
                              "hi": value + .1 if hi is None else hi}, "R1": {"mean": rank}}}


class RulesTests(unittest.TestCase):
    def label(self, a, b, ca=None, cb=None):
        row = {"QE+M - QE-DBA": {"A": a, "B": b},
               "QE+M - QE+Const": {"A": ca or points(.5), "B": cb or points(-.1, rank=-.3)}}
        return r23_judge.classify({str(seed): row for seed in r19.SEEDS})

    def test_four_labels_and_gate_forms(self):
        self.assertEqual(self.label(points(1.), points(-.3, rank=-.3))["label"], "重现")
        self.assertEqual(self.label(points(.99), points(0))["label"], "未观察到增益")
        self.assertEqual(self.label(points(-.31), points(0))["label"], "有损失")
        self.assertEqual(self.label(points(.05), points(-.300001))["label"], "有损失")
        self.assertEqual(self.label(points(1.2, 0., 1.4), points(0))["label"], "未观察到增益")
        mixed = {str(seed): {"QE+M - QE-DBA": {"A": points(1.2 if seed == 101 else .8), "B": points(0)},
                             "QE+M - QE+Const": {"A": points(.5), "B": points(0)}} for seed in r19.SEEDS}
        self.assertEqual(r23_judge.classify(mixed)["label"], "不一致")
        self.assertTrue(self.label(points(1.), points(0))["V9-3"])
        self.assertTrue(self.label(points(1.), points(0), points(-.3, rank=-.3), points(.3))["V9-3"])
        self.assertFalse(self.label(points(1.), points(0), points(.5), points(0., rank=-.300001))["V9-3"])
