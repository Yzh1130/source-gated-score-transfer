"""Shared R25 archive schema and fixed analysis scopes."""
from tools.p4.r19 import r19_judge

METHODS = ("B*", "A-2f-ctxn", "QE-DBA", "QE+Const", "QE+CtxOnly", "QE+M")
FIXES = ("QE-DBA>QE+M", "B*>A-2f-ctxn", "B*>QE+M")
MIXES = r19_judge.A + r19_judge.B
SEEDS = r19_judge.SEEDS
FITS = r19_judge.FITS
ASSIGN = r19_judge.ASSIGN_SEEDS
METRICS = r19_judge.METRICS
TOP = ("top10", "top10_av", "top10_pos")
LAYERS = ("有来源", "无来源", "其余")
PAIRS = (
    ("QE+M", "QE-DBA"), ("QE+Const", "QE-DBA"), ("QE+CtxOnly", "QE-DBA"),
    ("QE+M", "QE+Const"), ("QE+M", "QE+CtxOnly"), ("QE+CtxOnly", "QE+Const"),
)
SCOPES = ("rgbt", "rgbnt")
SOURCE_SHA256 = "8b4abc35c93e849fc7cb2b6eba2c6399be591efb740556e0f2bf218ffa8e7aa0"


def cell_name(fit, mix, assignment):
    return f"f{fit}_{mix}_a{assignment}.npz"
