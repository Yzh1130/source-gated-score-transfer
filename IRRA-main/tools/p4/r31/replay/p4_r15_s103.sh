# 论文4 第十五轮补跑：把预注册的第三个 base 种子 s103 补入官方测试评估（只此一次）
# 原因：主驱动的 s103 训练核对要求训练日志里有逐迭代的损失行；该配置每轮 74 次迭代、log_period=100，日志里本来就没有这些行，
# 正常完成的 s103 因此被误判为未通过。按预注册 §2.2（训练正常完成即纳入）与 §6（每条主张在每个完成的种子上检查），s103 应纳入。
# 最终判定以 s101、s102、s103 三个种子为准；这一点在看到 s103 的任何测试结果之前写定。
# 顺序：核对 s103 训练（run_record 逐迭代损失、TensorBoard 每轮总损失、验证记录、配置；同一核对先在 s102 上验证）-> 导出 s103 的开发集、训练身份、测试集特征
# -> 只跑 s103 的 4 个测试评估进程 -> 三个种子重新判定 -> DIGEST3.txt。跑完或中途停止都不关机（按 10-27 的要求）。s101、s102 的已有结果一律不改动。
exec 9>/root/autodl-tmp/.p4_r15.lock
flock -n 9 || { echo "已有一个 p4_r15 任务在运行，本次退出"; exit 3; }
pgrep -f "python[0-9.]* .*(train\.py|tools/p4/(train_acd|export_dev_records|export_eval_split|export_train_ir_feats|teacher_ref_stats)\.py|transfer/r1[345]_[a-z]+\.py)" > /dev/null && { echo "检测到已有训练/导出/评估进程在运行，本次退出"; exit 3; }
source /root/miniconda3/etc/profile.d/conda.sh && conda activate rgbt5090 || { echo "conda 环境 rgbt5090 激活失败"; exit 1; }
set -uo pipefail
set -f   # 关闭通配符展开：方法名 B* 原样传给脚本
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 GIT_TERMINAL_PROMPT=0
P4_OUT=/root/autodl-tmp/p4_preexp
REPO=/root/autodl-tmp/IRRA-p4
CODE=$REPO/IRRA-main
DATA_ROOT=$CODE/datasets/TextReID
DEV_SPLIT=$CODE/splits/dev_190.json
R13_IN=/root/autodl-tmp/r13_inputs
TIR13=/root/autodl-tmp/p4_r13_out/train_ir
OUT=/root/autodl-tmp/p4_r15_out
EXPECT_COMMIT=6782c4d98d0aa72ca64a0791bd5aaa7e87d3f566
SHA_BASE_S102=799d5cf52d1e2fd1a51fe53dca32937ecf930a57ea8eb696e2d9651143baca44
SHA_R15=670a89bed5c5a7a367382bc3d9484c1f38455f828826e6f41711db4674fdb82c
SHA_JUDGE=1375f6add366f72e2ff9677d16b6a84fab950a2ece4d99a94494dd5c123e126a
SHA_EXPORT=fbd6d32bdf1d1f8ee608d3498ecb6d472925f95fb4788174b958c47f2c3bb972
FIT_SEEDS='7001 7002 7003'
ASSIGN_SEEDS='7031 7032 7033 7034 7035'
MIXES='M0 M4 M6c M1g M4c60 M9 M5e M5f M4id M10 M4c25 M4c50 M4c75'
METHODS='B* CAET A-SRC-2f A-2f-EM A-2f-ctxn A-2f-ctxn-g GP-same KR RVN QE-DBA KRir RVNir QEir FeatImp FeatImp-g KR+M RVN+M QE+M KRir+M RVNir+M QEir+M GP+M QE+CAET QE+SRC2f QE+EM QE+Orc DB Raw Oracle-A'
GRID=v3
JOB_GB=8
AUTO_SHUTDOWN=0
SHUTDOWN_GRACE_MIN=3
NO_SHUTDOWN=/root/autodl-tmp/p4_r15_no_shutdown
T=tools/p4/transfer
MARK=$OUT/.s103_started

[ -e $OUT/.eval_started ] && [ -f $OUT/DIGEST.txt ] && [ -f $OUT/verdict_constrained.txt ] || { echo "找不到主评估的输出（$OUT 下的 .eval_started、DIGEST.txt、verdict_constrained.txt），不能补跑"; exit 4; }
[ -e $MARK ] && { echo "s103 的测试评估已经补跑过（$MARK 存在）：只评估一次，本次不再运行"; exit 4; }
LOG=$OUT/logs/s103_driver.log
SUM=$OUT/logs/summary_s103.txt
DIGEST=$OUT/DIGEST3.txt
TS=$(date +%m%d_%H%M%S)
[ -e $SUM ] && mv $SUM $SUM.prev_$TS
touch $OUT/logs/.s103_t0   # 本次补跑的起点：停止时只列本次补跑写过的日志
rm -f $NO_SHUTDOWN
mask() { sed -E 's#https://[^@/ ]+@#https://***@#g'; }
say()  { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
note() { echo "$*" >> $SUM; say "$*"; }
run()  { local name=$1; shift; say "START $name"; "$@" > $OUT/logs/$name.log 2>&1; local rc=$?; say "END   $name exit=$rc"; echo "$name exit=$rc" >> $SUM; return $rc; }
sections() {   # 参数：判定文本 保留的小节（正则）；只保留指定小节与各种子的标题行
  awk -v keep="$2" '/^######## /{sec=""; print; next} /^\[/{s=$0; sub(/^\[/, "", s); sub(/\].*/, "", s); sec=s} {if (sec == "" || sec ~ ("^(" keep ")")) print}' "$1"
}
seedblock() {   # 参数：判定文本 种子标签；输出该种子的整段
  awk -v tag="######## $2 |" 'index($0, tag) == 1 {on = 1; print; next} /^######## /{on = 0} on' "$1"
}
finalclaims() { sed -n '/^######## claims over base seeds/,$p' "$1"; }
write_digest() {
  {
    echo "################ 论文4 第十五轮 补跑 s103 摘要（$(date '+%F %T')）################"
    echo "（两种子的完整摘要见 DIGEST.txt；本摘要只列补跑记录、s103 的各段和三个种子的最终判定）"
    echo; echo "======== 补跑记录与核对 ========"; cat $SUM 2>/dev/null
    if [ -f $OUT/verdict3_constrained.txt ]; then
      echo; echo "======== 主口径（判定依据）：s103 全文 ========"; seedblock $OUT/verdict3_constrained.txt s103
      echo; echo "======== 主口径（判定依据）：三个种子的最终判定 ========"; finalclaims $OUT/verdict3_constrained.txt
    fi
    if [ -f $OUT/verdict3_dmap.txt ]; then
      echo; echo "======== 敏感性分析（只报告）：s103 的表 2、4、主张与选择，及三个种子的汇总 ========"
      seedblock $OUT/verdict3_dmap.txt s103 > $OUT/logs/.blk.txt; sections $OUT/logs/.blk.txt 'table 2|table 4|claims|selection'; finalclaims $OUT/verdict3_dmap.txt
    fi
    for K in 3 6; do
      [ -f $OUT/verdict3_p$K.txt ] || continue
      echo; echo "======== 规模分析：测试身份分 $K 份（只报告）：s103 的表 2、4 与链接诊断 ========"
      seedblock $OUT/verdict3_p$K.txt s103 > $OUT/logs/.blk.txt; sections $OUT/logs/.blk.txt 'table 2|table 4|link NN'
    done
    if grep -q '^STOPPED' $SUM 2>/dev/null; then
      echo; echo "======== 停止处的日志末尾 ========"
      for f in $(find $OUT/logs -maxdepth 1 -name '*.log' -newer $OUT/logs/.s103_t0 -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -3 | cut -d' ' -f2); do echo "--- $f"; tail -n 30 $f | mask; done
    fi
    for f in $(find $OUT/test -mindepth 3 -maxdepth 3 -path '*/s103_f*/run.log' 2>/dev/null | sort); do
      grep -q '^total time' $f || { echo "--- 未正常结束的评估：$f"; tail -n 20 $f; }
    done
    for f in $(find $OUT -maxdepth 1 -name 'verdict3_*.txt' 2>/dev/null | sort); do
      grep -q 'Traceback' $f && { echo "--- 判定脚本报错：$f"; tail -n 20 $f; }
    done
  } > $DIGEST 2>&1
}
power_off() {
  [ "$AUTO_SHUTDOWN" = 1 ] || { say "按要求不关机。结果：cat $DIGEST"; return 0; }
  say "将在 $SHUTDOWN_GRACE_MIN 分钟后自动关机；要取消，执行 touch $NO_SHUTDOWN"
  sleep $(( SHUTDOWN_GRACE_MIN * 60 ))
  if [ -e $NO_SHUTDOWN ]; then say "检测到 $NO_SHUTDOWN：取消关机，实例保持开机"; return 0; fi
  say "执行关机：/usr/bin/shutdown"
  sync
  /usr/bin/shutdown
}
finish() { write_digest; say "摘要：$DIGEST"; sync; power_off; }
stop()   { note "STOPPED: $*"; finish; exit 1; }
npz12() {   # 打包结果只保留 r15_test.py 用到的 12 个键
python -B - "$1" "$2" << 'PY'
import sys, numpy as np
src, dst = sys.argv[1:3]; z = np.load(src)
SC = ['clean', 'rgb_missing', 'ir_missing', 'rgb_noise_010', 'ir_noise_010', 'rgb_blur_k7', 'ir_blur_k7']
need = ['clean/text_features', 'clean/txt_pids', 'clean/img_pids', 'clean/query_raw_pids'] + [s + '/' + k for s in SC for k in ('f_rgb', 'f_ir')]
keep = {k: z[k] for k in need if k in z.files}
if len(keep) != 12: raise SystemExit(f'{src}: expected 12 keys, found {sorted(keep)}')
np.savez_compressed(dst, **keep); print(dst, {k: list(v.shape) for k, v in keep.items()})
PY
}
cfgval() {   # 参数：configs.yaml 键名
python -B - "$1" "$2" << 'PY'
import sys, yaml
class L(yaml.SafeLoader): pass
L.add_constructor('tag:yaml.org,2002:python/tuple', lambda l, n: tuple(l.construct_sequence(n, deep=True)))
v = (yaml.load(open(sys.argv[1], encoding='utf-8'), Loader=L) or {}).get(sys.argv[2])
print('' if v is None else v)
PY
}
find_run() {   # 参数：种子 期望哈希（可空）
  local s=$1 sha=$2 d c=""
  for d in $(find $P4_OUT/runs/base_clean_s$s/RGBT-PEDES -mindepth 1 -maxdepth 1 -type d -name "*_base_clean_s$s" 2>/dev/null | sort); do
    [ -f $d/last.pth ] && [ -f $d/configs.yaml ] || continue
    if [ -n "$sha" ]; then [ "$(sha256sum $d/last.pth | cut -d' ' -f1)" = "$sha" ] && c="$c $d"; else c="$c $d"; fi
  done
  echo $c
}
health() {   # 参数：运行目录 对照目录（s102）期望种子；训练是否正常完成：状态、逐迭代损失、每轮记录、TensorBoard、验证记录、配置
python -B - "$1" "$2" "$3" << 'PY' 2>> $LOG
import glob, json, math, re, sys, yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
class L(yaml.SafeLoader): pass
L.add_constructor('tag:yaml.org,2002:python/tuple', lambda l, n: tuple(l.construct_sequence(n, deep=True)))
a, b, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
ca, cb = (yaml.load(open(x + '/configs.yaml', encoding='utf-8'), Loader=L) for x in (a, b))
allowed = {'name', 'output_dir', 'train_seed', 'deg_rng_seed'}
diff = sorted(k for k in set(ca) & set(cb) if ca[k] != cb[k] and k not in allowed)
only = sorted(set(ca) ^ set(cb))
n_ep = int(ca.get('num_epoch') or 0)
fin = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
g = lambda v: format(v, '.4g') if fin(v) else 'NA'
ra, rb = (json.load(open(x + '/run_record.json')) for x in (a, b))
steps, ref_n = ra.get('steps') or [], len(rb.get('steps') or [])
bad_steps = sum(not (st.get('finite') is True and fin(st.get('L_total'))) for st in steps)
ep_cov = sorted({st.get('epoch') for st in steps if isinstance(st.get('epoch'), int)})
epochs = ra.get('epochs') or []
steps_ok = len(steps) == ref_n > 0 and bad_steps == 0 and ep_cov == list(range(1, n_ep + 1))
epochs_ok = len(epochs) == n_ep and not any(e.get('partial') for e in epochs)
ev = sorted(glob.glob(a + '/events.out.tfevents*'))
loss, other_bad = [], 0
if ev:
    acc = EventAccumulator(ev[-1], size_guidance={'scalars': 0}); acc.Reload()
    for t in acc.Tags()['scalars']:
        vals = [x.value for x in acc.Scalars(t)]
        if t == 'loss': loss = vals
        else: other_bad += sum(not math.isfinite(v) for v in vals)
loss_ok = len(loss) == n_ep > 0 and all(math.isfinite(v) for v in loss)
txt = open(a + '/train_log.txt', encoding='utf-8', errors='ignore').read()
n_val = len(re.findall(r'Validation Results - Epoch: \d+', txt))
rows = [[float(v) for v in r.replace('|', ' ').split()] for r in re.findall(r'^\| t2i +\|([^\n]*)', txt, re.M)]
val_fin = len(rows) >= n_ep and all(len(r) == 5 and all(math.isfinite(v) for v in r) for r in rows)
best = re.findall(r'best R1: ([0-9.]+) at epoch (\d+)', txt)
ok = (ra.get('status') == 'completed' and ra.get('train_seed') == seed and ca.get('train_seed') == seed and not diff and not only
      and steps_ok and epochs_ok and loss_ok and n_val == n_ep and val_fin)
last = rows[-1] if rows else []
f_loss = f"首轮 {g(loss[0])}、末轮 {g(loss[-1])}" if loss else "无记录"
f_last = f"末轮 R1 {g(last[0])} mAP {g(last[3])}" if len(last) == 5 else "无末轮数值"
f_best = f"，最佳 R1 {float(best[-1][0]):.2f}（第 {best[-1][1]} 轮）" if best else ""
print(f"status={ra.get('status')} train_seed={ca.get('train_seed')}/{ra.get('train_seed')} | 逐迭代记录 {len(steps)} 条（s102 为 {ref_n} 条），"
      f"非有限 {bad_steps} 条，覆盖 {len(ep_cov)}/{n_ep} 轮 | 每轮记录 {len(epochs)}/{n_ep} 轮 | TensorBoard 总损失 {len(loss)}/{n_ep} 轮、"
      f"全部有限={loss_ok}，{f_loss} | 其他标量非有限 {other_bad} 处（只报告）| 验证 {n_val}/{n_ep} 轮、t2i 数值行 {len(rows)} 条、全部有限={val_fin}，"
      f"{f_last}{f_best} | 与 s102 不同的配置项（允许项之外）：{diff or '无'} | 只在一方的配置项：{only or '无'}")
sys.exit(0 if ok else 1)
PY
}

say "== 0 环境 =="
{ nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv; df -h /root/autodl-tmp; free -g; python -V; } >> $LOG 2>&1
python -B -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" || stop "CUDA 不可用"
python -B -c "import tensorboard.backend.event_processing.event_accumulator" > /dev/null 2>&1 || stop "缺少 tensorboard（读取训练损失记录需要）"
note "补跑说明：主驱动的 s103 训练核对因日志中没有逐迭代损失行而误判；按预注册 §2.2、§6 补入 s103，最终判定以三个种子为准（看到 s103 结果之前写定）"

say "== 1 代码核对（不拉取，沿用主评估的提交）=="
cd $REPO || stop "找不到仓库 $REPO"
[ "$(git rev-parse HEAD)" = "$EXPECT_COMMIT" ] || stop "提交号与主评估不符：$(git rev-parse HEAD)"
[ -z "$(git status --porcelain --untracked-files=no)" ] || stop "仓库已跟踪文件有改动，与主评估时不一致"
cd $CODE || stop "找不到代码目录 $CODE"
[ "$(sha256sum $T/r15_test.py | cut -d' ' -f1)" = "$SHA_R15" ] || stop "r15_test.py 的 sha256 不符"
[ "$(sha256sum $T/judge_test.py | cut -d' ' -f1)" = "$SHA_JUDGE" ] || stop "judge_test.py 的 sha256 不符"
[ "$(sha256sum tools/p4/export_eval_split.py | cut -d' ' -f1)" = "$SHA_EXPORT" ] || stop "export_eval_split.py 的 sha256 不符"
note "代码：HEAD=$EXPECT_COMMIT，工作区干净，三个脚本哈希一致"
NOK0=$(grep -c 'exit=0$' $OUT/logs/test_exit.txt 2>/dev/null); NJ0=$(grep -c '' $OUT/logs/test_exit.txt 2>/dev/null)
note "主评估：s101、s102 的 $NJ0 个测试评估进程中 $NOK0 个正常退出"

say "== 2 s103 训练核对 =="
BR102=$(find_run 102 $SHA_BASE_S102); BR103=$(find_run 103 "")
[ -n "$BR102" ] && [ "$(echo $BR102 | wc -w)" = 1 ] || stop "找不到唯一的 base_clean_s102"
[ -n "$BR103" ] && [ "$(echo $BR103 | wc -w)" = 1 ] || stop "找不到唯一的、有 last.pth 的 base_clean_s103 目录：$BR103"
H102=$(health $BR102 $BR102 102); RC102=$?
note "核对方法先用于 s102：$H102"
[ $RC102 = 0 ] || stop "同一核对在 s102 上不通过，核对方法本身有问题；未补跑"
H103=$(health $BR103 $BR102 103); RC103=$?
note "s103 训练核对：$H103"
note "base s103: $BR103 | last.pth sha256 $(sha256sum $BR103/last.pth | cut -d' ' -f1)"
[ $RC103 = 0 ] || stop "s103 不满足预注册 §2.2 的纳入条件（训练正常完成、损失有限、日志与权重完整）；最终判定仍以 s101、s102 为准（见 DIGEST.txt）"
TBS=$(cfgval $BR103/configs.yaml test_batch_size 2>> $LOG)
[ -n "$TBS" ] || stop "s103 的 configs.yaml 中没有 test_batch_size"

say "== 3 s103 特征导出 =="
STALE=""
for p in $OUT/exports/dev_s103 $OUT/exports/test_s103 $OUT/feats_full/base_full_s103.npz $OUT/feats_full/base_full_s103_manifest.json \
         $OUT/feats_full/test_full_s103.npz $OUT/feats_full/test_full_s103_manifest.json $OUT/feats/base_ref_s103.npz $OUT/feats/test_base_s103.npz \
         $OUT/train_ir/base_ref_s103_train_ir.npz; do
  [ -e $p ] || continue
  [ -n "$STALE" ] || { STALE=$OUT/stale_s103_$TS; mkdir -p $STALE; }
  mv $p $STALE/
done
[ -n "$STALE" ] && note "上一次补跑在评估前停止，其 s103 导出已移到 $STALE"
common() { echo "--checkpoint $1/last.pth --config_file $1/configs.yaml --root_dir $DATA_ROOT --dev_split_file $DEV_SPLIT --eval_degrade_seed 2026 --device cuda --save_modality_features"; }
run expdev_s103 timeout 3600 python -B tools/p4/export_eval_split.py --split dev $(common $BR103) --output_dir $OUT/exports/dev_s103 || stop "s103 开发集导出失败，见 logs/expdev_s103.log"
run packdev_s103 python -B tools/p4/pack_feats.py --export_dirs $OUT/exports/dev_s103 --names base_full_s103 --out_dir $OUT/feats_full || stop "s103 开发集打包失败"
npz12 $OUT/feats_full/base_full_s103.npz $OUT/feats/base_ref_s103.npz >> $LOG 2>&1 || stop "s103 开发集档案不足 12 个键"
run trainir_s103 timeout 7200 python -B tools/p4/export_train_ir_feats.py --checkpoint $BR103/last.pth --config_file $BR103/configs.yaml \
  --root_dir $DATA_ROOT --dev_split_file $DEV_SPLIT --device cuda --batch_size $TBS --num_workers 8 \
  --verify_dev_npz $OUT/feats/base_ref_s103.npz --output $OUT/train_ir/base_ref_s103_train_ir.npz || stop "s103 训练身份特征导出失败"
note "s103 开发集导出器自带指标（drop-blank）：$(awk -F'\t' 'NR>1 && ($1=="clean" || $1=="rgb_missing") {printf "%s R1 %.2f mAP %.2f; ", $1, $2, $5}' $OUT/exports/dev_s103/metrics_dropblank.tsv)"
run exptest_s103 timeout 3600 python -B tools/p4/export_eval_split.py --split test $(common $BR103) --output_dir $OUT/exports/test_s103 || stop "s103 测试集导出失败，见 logs/exptest_s103.log"
run packtest_s103 python -B tools/p4/pack_feats.py --export_dirs $OUT/exports/test_s103 --names test_full_s103 --out_dir $OUT/feats_full || stop "s103 测试集打包失败"
npz12 $OUT/feats_full/test_full_s103.npz $OUT/feats/test_base_s103.npz >> $LOG 2>&1 || stop "s103 测试集档案不足 12 个键"
CNT=$(python -B - $OUT/feats/test_base_s103.npz $OUT/feats/base_ref_s103.npz $OUT/train_ir/base_ref_s103_train_ir.npz $OUT/feats/test_base_s101.npz << 'PY'
import sys, numpy as np
t, d, r, ref = (np.load(x) for x in sys.argv[1:5])
tq, ti = set(t['clean/query_raw_pids'].tolist()), t['clean/img_pids']
ov_dev = tq & set(d['clean/query_raw_pids'].tolist()); ov_tr = tq & set(r['raw_pids'].tolist())
same = all(np.array_equal(t[k], ref[k]) for k in ('clean/query_raw_pids', 'clean/txt_pids', 'clean/img_pids'))
print(f"测试描述 {len(t['clean/query_raw_pids'])}，图像对 {len(ti)}，身份 {len(tq)}；与开发身份重叠 {len(ov_dev)}，与训练身份重叠 {len(ov_tr)}；标签与 s101 的测试档案逐位相同={same}")
sys.exit(0 if not ov_dev and not ov_tr and same else 1)
PY
); RC=$?
TIES=$(python -B -c "import json, sys; t = json.load(open(sys.argv[1])).get('ap_tie_check', {}); n = sum(int(v['tie_dependent_queries']) for v in t.values()); print(f'分数并列影响 AP 的查询 {n} 条（{len(t)} 个场景合计）')" $OUT/exports/test_s103/export_run_record.json 2>&1 | tail -n 1)
note "测试集 s103：$CNT | 导出器自带指标（不校准、空白图融合）：$(awk -F'\t' 'NR>1 && $1=="clean" {printf "clean R1 %.2f mAP %.2f", $2, $5}' $OUT/exports/test_s103/metrics.tsv) | $TIES"
[ $RC = 0 ] || stop "s103 测试档案的身份或标签核对未通过"

say "== 4 s103 测试评估（只此一次）=="
FREEGB=$(df -BG --output=avail /root/autodl-tmp | tail -n 1 | tr -dc 0-9)
[ "${FREEGB:-0}" -ge 10 ] || stop "数据盘剩余 ${FREEGB} GB，不足 10 GB；未评估"
read -r MEMGB NCPU <<< "$(python -B -c "
import math, os
def rd(p):
    try:
        return open(p).read().strip()
    except Exception:
        return ''
av = 0
for l in open('/proc/meminfo'):
    if l.startswith('MemAvailable:'):
        av = int(l.split()[1]) * 1024
lim = rd('/sys/fs/cgroup/memory.max') or rd('/sys/fs/cgroup/memory/memory.limit_in_bytes')
use = rd('/sys/fs/cgroup/memory.current') or rd('/sys/fs/cgroup/memory/memory.usage_in_bytes')
if lim.isdigit() and int(lim) < 2 ** 60 and use.isdigit():
    av = min(av, int(lim) - int(use))
cpus = len(os.sched_getaffinity(0))
q = rd('/sys/fs/cgroup/cpu.max').split()
qa, pa = (q if len(q) == 2 else [rd('/sys/fs/cgroup/cpu/cpu.cfs_quota_us'), rd('/sys/fs/cgroup/cpu/cpu.cfs_period_us')])
if qa.isdigit() and pa.isdigit() and int(qa) > 0:
    cpus = min(cpus, max(1, math.ceil(int(qa) / int(pa))))
print(max(0, av) // 2 ** 30, cpus)
")"
[ -n "$MEMGB" ] || MEMGB=0; [ -n "$NCPU" ] || NCPU=2
PAR=$(( MEMGB / JOB_GB )); NC=$(( NCPU - 1 )); [ $PAR -gt $NC ] && PAR=$NC; [ $PAR -lt 1 ] && PAR=1
JOBS=""
for fs in $FIT_SEEDS; do JOBS="$JOBS constrained:103:$fs:1"; done
JOBS="$JOBS dmap:103:7001:0"
NJ=$(echo $JOBS | wc -w)
WAVES=$(( (NJ + PAR - 1) / PAR ))
touch $MARK
note "s103 测试评估开始：$NJ 个进程，并行数 $PAR（可用内存约 ${MEMGB} GB；可用 CPU ${NCPU} 核）；按每轮约 75 分钟估计，约 $(date -d "+$(( WAVES * 75 + 10 )) min" '+%H:%M')（服务器时间）跑完"
runtest() {   # 参数：规则 种子 拟合种子 是否分子图库
  local rule=$1 s=$2 fs=$3 parts=$4 d=$OUT/test/$1/s$2_f$3 extra=""
  [ $parts = 1 ] && extra="--test_parts 3 6"
  mkdir -p $d
  python -B $T/r15_test.py --b12 . --feats $OUT/feats --assign none --out $d --base base_ref_s103 --adapter base_ref_s103 --tag t_${rule}_s${s}_f$fs \
    --assign_seeds $ASSIGN_SEEDS --mixes $MIXES --skip_joint --methods $METHODS --grid_preset $GRID --select_rule $rule \
    --r_max 0.999999 --tie_break bstar --test_npz $OUT/feats/test_base_s$s.npz --link_map train_lda --train_ir_npz $OUT/train_ir/base_ref_s103_train_ir.npz \
    --test_seed $fs $extra > $d/run.log 2>&1
  echo "test $rule s$s f$fs exit=$?" >> $OUT/logs/test_exit_s103.txt
}
for j in $JOBS; do
  IFS=: read -r rule s fs parts <<< "$j"
  while [ "$(jobs -rp | wc -l)" -ge $PAR ]; do sleep 10; done
  say "START test $rule s$s f$fs"
  runtest $rule $s $fs $parts &
done
wait
cat $OUT/logs/test_exit_s103.txt >> $LOG
NOK=$(grep -c 'exit=0$' $OUT/logs/test_exit_s103.txt)
note "s103 测试评估结束：$NJ 个进程中 $NOK 个正常退出"
VALID=1; [ "$NOK" = "$NJ" ] && [ "$NOK0" = "$NJ0" ] && [ "${NJ0:-0}" -gt 0 ] || { VALID=0; note "WARNING: 有测试评估进程非零退出"; }

say "== 5 三个种子重新判定（预注册 §6）=="
devnpz() { [ $1 = 103 ] && echo $OUT/feats/base_ref_s103.npz || echo $R13_IN/base_ref_s$1.npz; }
judge() {   # 参数：规则 评估集 输出名 额外参数
  local rule=$1 es=$2 name=$3 extra=${4:-} R="" Q="" s dirs
  for s in 101 102 103; do
    dirs=$(find $OUT/test/$rule -mindepth 1 -maxdepth 1 -type d -name "s${s}_f*" 2>/dev/null | sort | tr '\n' ',' | sed 's/,$//')
    [ -n "$dirs" ] || continue
    R="$R s$s=$dirs"; Q="$Q s$s=$(devnpz $s),$OUT/feats/test_base_s$s.npz"
  done
  say "START judge $name"
  python -B $T/judge_test.py --runs $R --qraw $Q --evalset $es --out $OUT/$name.json $extra > $OUT/$name.txt 2>&1
  local rc=$?
  say "END   judge $name exit=$rc"; echo "judge $name exit=$rc" >> $SUM
}
judge constrained test verdict3_constrained
judge dmap test verdict3_dmap
judge constrained p3 verdict3_p3 --no_claims
judge constrained p6 verdict3_p6 --no_claims
SAME=""
for pair in verdict_constrained:verdict3_constrained verdict_dmap:verdict3_dmap verdict_p3:verdict3_p3 verdict_p6:verdict3_p6; do
  IFS=: read -r old new <<< "$pair"
  for s in s101 s102; do
    seedblock $OUT/$old.txt $s | grep -v '^$' > $OUT/logs/.b_old.txt; seedblock $OUT/$new.txt $s | grep -v '^$' > $OUT/logs/.b_new.txt
    [ -s $OUT/logs/.b_old.txt ] && cmp -s $OUT/logs/.b_old.txt $OUT/logs/.b_new.txt || SAME="$SAME $new:$s"
  done
done
note "三种子判定中 s101、s102 的各段与两种子判定逐字一致（不计空行）：${SAME:+否，不一致的段：}${SAME:-是}"
if [ $VALID = 1 ]; then
  { echo; echo "最终判定（主口径，预注册 §6；s101、s102、s103 全部满足才成立）："; finalclaims $OUT/verdict3_constrained.txt; } >> $SUM
else
  note "判定无效：测试评估进程没有全部正常结束，主张判定不能采用；先把摘要发回"
fi
note "ALL DONE"
finish
