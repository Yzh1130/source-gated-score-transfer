# 这是公开仓库专用的精简文件，只保留判读脚本用到的两个通用读写函数。
# 第二编码器的训练代码不在本仓库中，原因见 README。
import json
from pathlib import Path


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
