from pathlib import Path
import re


def allowed(file):
    path = Path(file).absolute()
    for p in (path, path.resolve()):
        if any(x.lower() in ("sealed_test", "p4_r30_out") or
               re.search(r"(^|[_.-])b1([_.-]|$)", x.lower()) for x in p.parts):
            raise ValueError("Excluded input")
    if path != path.resolve():
        raise ValueError("Redirected path")
    return path


def check_cli(args):
    out = allowed(args.out)
    if "p4_r32_out" not in out.parts:
        raise ValueError("Output must be inside p4_r32_out")
    root = next(p for p in (out, *out.parents) if p.name == "p4_r32_out").parent
    for key in ("test_npz", "train_ir_npz", "item_cams", "assign", "fixed_selection",
                "assign_nested_from", "regress_against", "feats", "r25_out", "b12"):
        value = getattr(args, key, None)
        if not value or (key == "assign" and value == "none") or (key == "b12" and value == "."):
            continue
        path = allowed(value)
        if path.is_relative_to(root/"p4_r32_out"):
            continue
        if key == "item_cams" and path.parent == root/"p4_r18_out/feats" and re.fullmatch("cams_s10[123][.]npz", path.name):
            continue
        if key in ("feats", "train_ir_npz", "test_npz") and path.is_relative_to(root/"p4_r19_out/mlm1"):
            continue
        raise ValueError(f"Excluded path {path}")
    for name in (args.base, args.adapter, args.tag):
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("Invalid name")
        allowed(Path(args.feats)/(name+".npz"))
