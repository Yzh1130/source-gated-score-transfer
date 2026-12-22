"""Single-process readout in an independent worktree."""
import os
import sys
from pathlib import Path
import json
import shutil
import time
import uuid

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.p4.r19 import driver as old
from tools.p4.r22.driver import exclusive
from tools.p4.r31 import digest
from tools.p4.r32.driver import check_idle, GB
from tools.p4.r33 import paths as p, extract


def available(base=Path("/sys/fs/cgroup")):
    """Available bytes under the tightest finite memory controller."""
    dirs = [base,base/"memory"]
    if base == Path("/sys/fs/cgroup") and Path("/proc/self/cgroup").exists():
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            _, controllers, suffix = line.split(":",2)
            if ".." in Path(suffix).parts:
                continue
            home = base/"memory" if "memory" in controllers.split(",") else base
            d = home/suffix.lstrip("/")
            while d != home:
                dirs.append(d)
                d = d.parent
    values = []
    for directory in set(dirs):
        for limit,used in (("memory.max","memory.current"),("memory.limit_in_bytes","memory.usage_in_bytes")):
            file = directory/limit
            if file.is_file():
                cap = file.read_text().strip()
                if cap not in ("max","-1") and int(cap)<2**60:
                    values.append(int(cap)-int((directory/used).read_text()))
    if not values:
        raise RuntimeError("No finite cgroup memory limit and usage")
    return max(0,min(values))


def wait_memory():
    for i in range(121):
        check_idle()
        if available() >= 12*GB:
            return
        if i==120:
            raise TimeoutError("Less than 12 GiB free for two hours")
        print("Waiting for 12 GiB cgroup memory",flush=True)
        time.sleep(60)


def ready(root,minimum,check_memory=True):
    check_idle()
    prev = root/"p4_r31_out"
    files = {}
    for label in ("PRE","FZ","T0","T1","T1b","T2","J"):
        flag = p.safe(prev/("STATUS_"+label))
        if not flag.is_file() or p.read(flag)["status"]!="COMPLETE":
            raise ValueError(f"R31 {label} incomplete")
        files[str(flag)] = p.f.fact(flag)
    progress = p.safe(prev/"T2_progress.json")
    if progress.is_file():
        if any(row["status"]!="COMPLETE" for row in p.read(progress).values()):
            raise ValueError("R31 T2 progress incomplete")
        files[str(progress)] = p.f.fact(progress)
    path = p.safe(prev/"DIGEST31_A.txt")
    files[str(path)] = p.f.fact(path)
    if check_memory and available()<12*GB:
        raise RuntimeError("Less than 12 GiB cgroup memory available")
    space(root,minimum)
    return files


def space(root,minimum):
    free = shutil.disk_usage(root).free
    if free < minimum*GB:
        raise RuntimeError(f"Need {(minimum*GB-free)/GB:.3f} GiB additional disk")
    return free


def source_files():
    paths = [*p.HERE.rglob("*.py"),p.HERE/"p4_r33.sh",p.replay.TRANSFER/"r31_eval.py",
             *(p.replay.P4/name for name in ("r18/run_frozen.py","r18/r18_exact.py","r19/core.py",
             "r19/driver.py","r19/r19_judge.py","r22/driver.py","r31/replay.py","r31/digest.py",
             "r31/freeze.py","r32/driver.py","r32/guard.py"))]
    return {str(path):p.f.sha(p.safe(path)) for path in sorted(paths)}


def pre(root,minimum):
    files = ready(root,minimum)
    cache = {}
    for item in p.ITEMS:
        try:
            files.update(p.inventory(root,item,cache))
        except (KeyError,FileNotFoundError) as exc:
            print(item,"missing",exc)
    print(json.dumps(dict(files=files,code=source_files(),available=available(),free=space(root,minimum)),
                     ensure_ascii=False,indent=2))


def save(root,path,data):
    old.save(p.target(root,path),extract.clean(data))


def retire(root,path):
    stale = p.target(root,root/"p4_r33_out/_stale")
    stale.mkdir(exist_ok=True)
    p.target(root,path).rename(p.target(root,stale/(path.name+"_"+uuid.uuid4().hex)))


def run_item(root,item,minimum,code):
    out = root/"p4_r33_out"
    folder = None
    try:
        folder = p.target(root,out/item)
        result = p.target(root,folder/"result.json")
        manifest = p.target(root,folder/"manifest.json")
        wait_memory()
        space(root,minimum)
        inputs = p.inventory(root,item)
        spec = dict(inputs=inputs,code=code)
        if manifest.exists() and result.exists():
            saved = p.read(manifest)
            if saved["spec"]==spec and saved["sha256"]==p.f.sha(result):
                return dict(status=saved["status"],reused=True,sha256=saved["sha256"])
        if folder.exists():
            retire(root,folder)
        folder.mkdir()
        data = extract.execute(item,root,folder)
        if p.inventory(root,item)!=inputs:
            raise RuntimeError("Input changed during extraction")
        status = "COMPLETE"
        if item=="X6" and all(r.get("status")=="未找到" for r in data["mlm1"].values()):
            status = "未找到"
        save(root,result,data)
        sha = p.f.sha(result)
        save(root,manifest,dict(spec=spec,sha256=sha,status=status))
        return dict(status=status,reused=False,sha256=sha)
    except (Exception,SystemExit) as exc:
        if folder is not None and folder.exists():
            retire(root,folder)
        status = "REBUILD_FAIL" if isinstance(exc,extract.RebuildError) else "FAILED"
        print(item,status,str(exc),flush=True)
        return dict(status=status,error=str(exc))


def run_all(root,minimum):
    code = source_files()
    states = {}
    for item in p.ITEMS:
        check_idle()
        states[item] = dict(status="RUNNING")
        save(root,root/"p4_r33_out/X.json",states)
        states[item] = run_item(root,item,minimum,code)
        save(root,root/"p4_r33_out/X.json",states)
        print(item,states[item],flush=True)
    return states


def summarize(root):
    out = root/"p4_r33_out"
    states = p.read(out/"X.json")
    if set(states)!=set(p.ITEMS) or any(r["status"]=="RUNNING" for r in states.values()):
        raise ValueError("X is incomplete")
    lines = []
    temp = p.target(root,out/("exact_"+uuid.uuid4().hex+".tmp"))
    with temp.open("x",encoding="utf-8",newline="\n") as stream:
        for item in p.ITEMS:
            state = states[item]
            lines.append(f"{item} {state['status']} [X.json]")
            stream.write(digest.exact(out/"X.json",item,"all","status",state)+"\n")
            if state["status"] not in ("COMPLETE","未找到"):
                continue
            path = p.safe(out/item/"result.json")
            if p.f.sha(path)!=state["sha256"]:
                raise ValueError(f"Changed result {item}")
            data = p.read(path)
            for line in extract.describe(item,data["mlm1"]):
                lines.append(line.replace("\n"," ")+f" [{item}/result.json]")
            for key,v in digest.flatten(data):
                seed = next((str(s) for s in p.SEEDS if str(s) in key.split(".") or
                             f"_s{s}_" in key),"all")
                stream.write(digest.exact(path,item,seed,key,v)+"\n")
    if len(lines)>300:
        raise ValueError("DIGEST33 exceeds 300 lines")
    temp.replace(p.target(root,out/"EXACT33.jsonl"))
    p.target(root,out/"DIGEST33.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    if hasattr(os,"nice") and os.nice(0)<10:
        os.nice(10-os.nice(0))
    check_idle()
    root = p.safe(os.environ.get("P4_ROOT","/root/autodl-tmp"))
    out = p.target(root,root/"p4_r33_out")
    stage = os.environ["STAGE"]
    minimum = old.minimum_free(os.getenv("R33_MIN_FREE_GB","10"))
    if stage=="STATUS":
        path = p.safe(out/"X.json")
        states = p.read(path) if path.is_file() else {}
        for item in p.ITEMS:
            print(item,states.get(item,{"status":"IDLE"}))
        return
    if stage=="PRE":
        return pre(root,minimum)
    if stage not in ("X","J"):
        raise ValueError("Unknown stage")
    ready(root,minimum,check_memory=False)
    out.mkdir(exist_ok=True)
    with exclusive(p.target(root,out/".stage.lock")):
        if stage=="X":
            run_all(root,minimum)
        else:
            wait_memory()
            summarize(root)


if __name__=="__main__":
    main()
