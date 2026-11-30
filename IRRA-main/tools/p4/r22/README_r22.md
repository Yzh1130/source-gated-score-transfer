# V8 供体集合对照

在同一 QE-DBA 前端和 QE+M 门控上，改变可接收权重的供体集合。两种方法通过 `--methods` 显式启用：

- `QE+M-dH` 在含红外的供体中排除接收项自身，以 QE+M 的逆温度计算链接权重。
- `QE+M-dH-k` 使用同一批开发 episode，在 5、10、20、30、45、60、80、120 中最大化符合训练掩码的仅红外行的平均同身份对数权重。并列取较小值。选择值、行数和目标函数写入 `selection.json` 的 `r22_` 字段。

门控和截断与 QE+M 相同，仅更新仅红外项。各供体提供迁移前的前端分数。若没有完整项或没有仅红外项，返回前端分数。每单元的 `*_donor_mass.csv` 报告同身份完整、同身份仅红外、其他身份完整、其他身份仅红外四类迁移质量在全部仅红外项上的均值。没有接收项时留空。身份用于开发拟合与离线诊断。

## 服务器启动

在 `/root/autodl-tmp/IRRA-p4/IRRA-main` 下运行。先运行 S0，看到 `STATUS_S0` 为 `COMPLETE` 后运行 S1。

```bash
STAGE=S0 bash tools/p4/r22/p4_r22.sh
STAGE=S1 bash tools/p4/r22/p4_r22.sh
```

默认激活 `/root/miniconda3` 中的 `rgbt5090`。可通过 `P4_ROOT`、`P4_REPO`、`CONDA_BASE`、`SKIP_CONDA=1`、`PYTHON` 覆盖路径或解释器。使用 Python 3.10、CPU 和单线程 BLAS。

## 输入

表中路径均相对 `P4_ROOT`。训练种子 s 为 101、102、103，拟合种子 f 为 7001、7002、7003。S0 使用 s101、f7001，测试 M0/M4 和分配种子 7031。

| 输入 | RGBT-PEDES | RGBNT201-PEDES 全量 / 去重 |
|---|---|---|
| `--feats --base --adapter` | `r13_inputs/base_ref_s{s}.npz`（s101/102），`p4_r15_out/feats/base_ref_s103.npz` | `p4_r18_out/feats/r201_dev_s{s}.npz` |
| `--test_npz` | `p4_r15_out/feats/test_base_s{s}.npz` | `p4_r18_out/feats/r201_test_s{s}.npz` / `p4_r18_out/feats/r201_testnov_s{s}.npz` |
| `--train_ir_npz` | `p4_r13_out/train_ir/base_ref_s{s}_train_ir.npz`（s101/102），`p4_r15_out/train_ir/base_ref_s103_train_ir.npz` | `p4_r18_out/train_ir/r201_s{s}_train_ir.npz` |
| `--fixed_selection` | `p4_r15_out/test/constrained/s{s}_f{f}/*_selection.json` | `p4_r18_out/test/constrained/s{s}_f{f}/*_selection.json` / `p4_r18_out/subset/test/constrained/s{s}_f{f}/*_selection.json` |
| S0 `--regress_against` | `p4_r19_out/s1/rgbt/s101_f7001` | `p4_r19_out/s1/rgbnt/s101_f7001`（全量） |

S0 逐格核对 QE-DBA 和 QE+M 的聚合记录与 R19 S1 存档，发现缺失或差异即退出。RGBNT201 的评价经 `run_frozen.py --expect_sha ... --log ... --` 启动。S1 每套图库 9 个单元，方法为 B*、QE-DBA、QE+Const、QE+M、QE+M-dH、QE+M-dH-k。每单元使用分配种子 7031–7035 和 13 种混合（M0、M4、M6c、M1g、M4c60、M9、M5e、M5f、M4id、M10、M4c25、M4c50、M4c75）。固定前端选择与 R19 S1 相同。

## 输出与续跑

所有阶段日志、单元产物、临时目录和判读都写入 `P4_ROOT/p4_r22_out`。阶段日志为 `S0.log`、`S1.log`，单元日志为 `driver.log`。旧 `p4_*_out` 目录的文件路径、字节数和 SHA-256 在开跑前及每个单元结束后核对。单元有 manifest、记录代码和输入及产物哈希的 `driver_run_record.json`，以及 `.done`。用相同命令续跑时通过校验的单元复用，其余已有单元移动到 `_stale` 保留。阶段写出 `DIGEST22_S0.json` / `DIGEST22_S1.json` 和对应的 `STATUS_S0` / `STATUS_S1`。

`--perq_ext` 仅为 QE-DBA、QE+M、QE+M-dH、QE+M-dH-k 写 AP、R1、R5、R10、mINP、查询索引 q 和身份标识 qid。无前 10 名记录、曲线逐查询记录或第二份逐查询档案。以每条查询每单元每方法 31 字节（q 4、qid 8、AP/mINP 各 8、三项排名各 1）、65 个分配格和 RGBT 2490、RGBNT 全量 836、去重至多 836 条查询估计，S1 数组上限约 0.30 GB。加 CSV、pickle 元数据、日志和 manifest 后，S0+S1 规划约 0.35–0.55 GB，历史保留文件另计。服务器余量约 3.4 GB。驱动启动时检查输出盘余量，每完成一个单元记录字节数，按已完成单元平均大小外推总量，超过可用预算的 80% 时停止。该估计不含真实数据实测。

S1 结束时生成 `reports/S1/r22_judge.md` 和 JSON。逐训练种子报告 A、B 的五项指标差和 95% 身份簇 bootstrap 区间（4000 次，种子 7）。V8a、V8c 和 V8b 使用固定阈值，其余为不一致。RGBNT201 全量与去重必须得出同一标签才采用该标签。RGBT-PEDES 的 B 组另报告 QE+M 减 QE-DBA 的逐种子 R1 区间。
