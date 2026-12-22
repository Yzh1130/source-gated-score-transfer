# 公开仓库专用的精简文件，只含路径解析、校验值与 JSON 读写。
# DCAlign-S1 的训练代码不在本仓库中。
import json
import os
from pathlib import Path


NOCOLOR_SHA256 = "2cac89e2b49d955d23d2ab7d4fa379de5d5a509b633b8a647cd1836f17c7a07a"


def dataset_root(config, env=None):
    env = os.environ if env is None else env
    configured = str(config["root_dir"])
    override = env.get("RGBT_ROOT_DIR") or None
    effective = Path(override or configured).expanduser().resolve()
    if not effective.is_dir():
        reason = "RGBT_ROOT_DIR points to a missing directory" if override else "Set RGBT_ROOT_DIR to the dataset parent"
        raise FileNotFoundError(f"RGBT root is unavailable: {effective}. {reason}.")
    return {"configured": configured, "effective": str(effective), "override": override}


def write_json(path, data):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False, default=str)
        stream.write("\n")


def inside(root, path):
    root = Path(root).resolve() / "p4_r23_out"
    path = Path(path).resolve()
    if path == root or not path.is_relative_to(root) or root.resolve() != root:
        raise ValueError(f"R23 path is outside its output tree: {path}")
    return path
