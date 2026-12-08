# R26 · 图库内分配对照

这轮补充分析在查看原测试结果之后设计。它衡量 QE+M 相对 QE+CtxOnly 的差异中，图库内仅红外项的系数分配和图库平均强度各贡献多少。评估、汇总与打包使用 CPU，启动器禁用 CUDA。

## 启动

从开发仓库检出新分支后，依次运行 P0、E、S 和 PACK。通过 STATUS 查看后台 E 的状态与最近日志。等上一步显示 `COMPLETE` 再开始下一步。

```bash
cd /root/autodl-tmp/IRRA-p4
git -c core.quotepath=false fetch origin p4/r26-alloc
git -c core.quotepath=false switch --track origin/p4/r26-alloc
STAGE=P0 bash IRRA-main/tools/p4/r26/p4_r26.sh
R26_DETACH=1 STAGE=E bash IRRA-main/tools/p4/r26/p4_r26.sh
STAGE=STATUS bash IRRA-main/tools/p4/r26/p4_r26.sh
STAGE=S bash IRRA-main/tools/p4/r26/p4_r26.sh
STAGE=PACK bash IRRA-main/tools/p4/r26/p4_r26.sh
```

`P4_ROOT` 默认为 `/root/autodl-tmp`，`P4_REPO` 默认为该目录下的 `IRRA-p4`。启动器激活 `rgbt5090`，可用 `CONDA_BASE` 指定 Conda 路径。在已有可用环境时可用 `SKIP_CONDA=1` 和 `PYTHON`。E 的并行度由 `R26_PAR` 控制，默认 1。每个评估子进程使用单线程 BLAS 和 PyTorch。内存需求随并行度增加，Linux 上各评估子进程的实测峰值写入单元运行清单。

## 输入与阶段

- **P0** 核对分支、父提交、工作区和冻结脚本 SHA-256，报告 CPU 核数、可用内存与磁盘空间。按数据集、训练种子和拟合种子列出开发集、测试集、训练身份红外特征、固定前端选择及 R25 逐格存档。档案与选择文件沿用 R25 按 R19 `default_specs` 得到的路径。RGBT 的 101、102 开发档案来自 `r13_inputs`，训练身份红外特征来自 `p4_r13_out/train_ir`。训练种子 103 的对应档案和三个测试档案及固定选择来自 `p4_r15_out`。RGBNT 全量的档案与固定选择来自 `p4_r18_out`。R25 逐格存档从 `p4_r25_out/e/<范围>/s<训练种子>_f<拟合种子>/records` 读取。任何必需文件缺失或选择文件有歧义时，P0 列出缺项并返回 `STOPPED`。
- **E** 使用 `rgbt` 和 `rgbnt` 两个范围、训练种子 101–103、拟合种子 7001–7003、分配种子 7031–7035。A 组为 M4、M6c、M1g、M4c60、M9，B 组为 M5e、M5f、M4id。沿用 R25 E 的 R19 S1 固定选择和参数。RGBNT 全量经 `run_frozen.py` 校验 R26 脚本后运行。新单元各写自己的目录，续跑时校验代码、命令、输入与输出哈希。失配单元移入 `_stale` 后重跑。
- **S** 验证 E 的单元清单与 R25 回归后，生成 CSV、`r26_verdict.json`、`r26_verdict.md` 和 `DIGEST26.txt`，并打印摘要。任一存档缺失或 AP 最大绝对差超过 (10^{-9})、R1/R5/R10 或身份、可用性和索引字段出现差异时停止。
- **PACK** 核对 S 的清单后，仅打包 S 的表及摘要并打印字节数和 SHA-256。所有阶段的写入位于 `P4_ROOT/p4_r26_out`，各阶段日志在 `logs`，状态文件为 `STATUS_P0`、`STATUS_E`、`STATUS_S`、`STATUS_PACK`。

## 变体与汇总

两个变体保留 QE-DBA 前端、关联权重、仅红外接收项和并列处理。QE+M-gmean 用图库内实际被施加的、截断后的逐项系数均值代替各项系数；QE+M-perm 将同一组系数随机置换。每格默认 5 次置换，各次独立生成并单独记指标。生成器种子是标签、拟合种子、混合、分配种子及从 1 开始的置换序号构成的紧凑 JSON 数组经 UTF-8 和 SHA-256 处理后，前 8 个字节所表示的大端整数。标签随范围及训练种子变化。空 J、没有完整项或 J 只有一项时，评估沿用 QE+M 的分数。

单独调用评估器时，用 `--r26_alloc gmean perm` 同时启用两个变体，`--r26_permutations 5` 设置次数，`--r26_seed_tag` 提供标签。选项要求同时提供 `--test_npz` 和 `--r25_out`。E 用 `--r25_methods QE-DBA QE+CtxOnly QE+M --r25_fix` 指定三个基线与空固定组合列表。既有 R25 字段保留在 NPZ 中，变体指标与系数元数据加在 `r26_` 字段。常规评估输出沿用冻结格式。实际执行文件的 SHA-256 写在 E 的清单里。

QE+M-perm 先对同一查询的各次置换指标取均值。A、B 组先等权汇总每种混合下的 15 格，再等权汇总组内混合。分层按 R25 统计 A 组查询与单元对，以同身份的仅红外项和完整项是否同时存在区分有来源、无来源与其余。D1 为 QE+M 减 QE+M-gmean，D2 为 QE+M 减 QE+M-perm，D3 为 QE+M-gmean 减 QE+CtxOnly，D0 为 QE+M 减 QE+CtxOnly。区间按身份簇抽样 4000 次，种子 7。分层区间使用比值型 bootstrap。三种子均值等权计算，绝对指标另列样本标准差。系数按图库计算统计值，再按有定义的格等权汇总至训练种子。

判读仅用于 RGBT-PEDES，RGBNT201-PEDES 全量给出同样的描述性数字。V12-1 分别用 A 组 mAP 的 D1、D2 判读。三个下界均大于 0 为“图库内分配有贡献”，三个区间均含 0 或三个上界均小于 0 为“未见图库内分配的贡献”，其余为“随种子而变”。V12-2 使用 A 组 mAP 的 D1 除以 D0。三个份额均至少为 0.5 为“增益多数来自图库内分配”，三个均低于 0.5 为“增益多数来自图库平均强度”，其余为“随种子而变”。任一分母不为正时为“无定义”。V12-3 用无来源层 AP 的 D1，三个区间下界均大于 0 为“逐项分配减轻了无来源层的损失”，其余为“未证实”。B 组 mAP 的 D1、D2 只作描述。

## 合成测试

在 `IRRA-main` 下运行。后台用例需 Linux，可经 WSL 运行。

```bash
python -B -m unittest discover -s tests/p4 -p test_r26_eval.py -v
python -B -m unittest discover -s tests/p4 -p test_r26_agg.py -v
python -B -m unittest discover -s tests/p4 -p test_r26_driver.py -v
```
