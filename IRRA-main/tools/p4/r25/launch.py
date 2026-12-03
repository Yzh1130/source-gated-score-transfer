"""Adapt the R23 stage lifecycle to the R25 launcher."""
import os

from tools.p4.r23 import stage_process


def dispatch(out, stage, task, exclusive, launcher):
    detached = os.environ.pop("R25_DETACH", None)
    previous = os.environ.pop("R23_DETACH", None)
    if detached == "1":
        os.environ["R23_DETACH"] = "1"
    try:
        return stage_process.dispatch(out, stage, task, exclusive, launcher)
    finally:
        os.environ.pop("R23_DETACH", None)
        if previous is not None:
            os.environ["R23_DETACH"] = previous
        if detached is not None:
            os.environ["R25_DETACH"] = detached
