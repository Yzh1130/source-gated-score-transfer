# Source-Gated Score Transfer（来源门控的分数迁移）

论文《混合可用性图库下基于来源门控分数迁移的RGB-T文本行人检索》（Source-Gated Score Transfer for Text-to-RGB-T Person Retrieval over Mixed-Availability Galleries，投稿中）的实验代码。

本仓库以作者开发仓库的代码快照为基线，另附下文标注来源的 R23 统计与判读代码。发布内容包括代码、配置、测试、划分名单，以及运行所需的词表、依赖清单与说明文件。全部文件的 sha256 见 FILES.sha256。

## 仓库内容

- IRRA-main/tools/p4/transfer/：迁移层与各对照方法的评估脚本。r15_test.py 是测试评估主脚本，r17_const.py、r18_xcam.py、r19_variants.py、r22_donor.py 在其上增加对照与追加验证；judge_test.py、r17_judge.py 是判定脚本。
- IRRA-main/tools/p4/r18/、r19/、r22/：第二数据集、追加验证与供体集合对照的驱动、运行器与判定脚本。
- IRRA-main/tools/p4/r20/ 与 transfer/r20_dq.py：论文补充材料附录J中只在开发集上做的扩展尝试。
- IRRA-main/tools/p4/ 下的 export_eval_split.py、export_train_ir_feats.py、pack_feats.py：特征导出与打包。
- IRRA-main/ 下的 model、datasets、processor、solver、utils、train.py、test.py：检索编码器的训练与测试代码，在 IRRA 的基础上改造到 RGB-T。
- IRRA-main/splits/：RGBT-PEDES 的开发身份名单，RGBNT201-PEDES 的开发身份名单及其与 RGBT-PEDES 的重叠映射。
- IRRA-main/tests/p4/：单元测试与流程测试。其中一部分依赖作者开发仓库的历史提交、已导出的特征档案或数据集，在本快照中不能运行；不依赖这些的模块见下文“不需要数据的快速检查”。
- standalone/：不在开发仓库内的独立脚本与配置。r17x_readout.py 与 ir10.py 用于论文补充材料附录H（R5丢失组成、仅红外正样本的前10名命中），p4_exact_means.py 与 p4_exact2.py 用于计算三种子均值，b8_recompute2.py 用于参数重算；configs/base_clean.yaml 是在 RGBT-PEDES 上训练检索编码器所用的配置，configs/config_derivation.json 记录该配置的派生方式。

训练入口还导入了若干与本文方法无关的模块（如 model/mraf.py、utils/mdrc.py），它们来自作者的其他工作，本文的训练配置不启用。

## 不包含的内容

数据集图像与文本、模型检查点、特征档案和评估输出都不在仓库中。RGBT-PEDES 与 RGBNT201 须从各自的原作者处获取；RGBNT201-PEDES 的文本标注由其作者授权本文使用，本仓库不提供，需要者请联系其作者。

## 环境

论文结果在以下环境得到：Ubuntu 22.04，Python 3.10，NumPy 1.26.4，SciPy 1.15.3，scikit-learn 1.7.2，pandas 2.3.3，PyTorch 2.9.1。训练与特征导出需要 GPU；评估与判定只用 CPU。评估时须把 OMP_NUM_THREADS、MKL_NUM_THREADS、OPENBLAS_NUM_THREADS 都设为 1，否则浮点结果可能在 1e-6 量级上不同。

## 不需要数据的快速检查

下列测试模块不需要数据集、检查点、特征档案或开发仓库的历史，可在本快照中直接运行。

    cd IRRA-main
    python -B -m unittest discover -s tests/p4 -p test_batch_stats.py -v
    python -B -m unittest discover -s tests/p4 -p test_calib_protocol.py -v
    python -B -m unittest discover -s tests/p4 -p test_configs.py -v
    python -B -m unittest discover -s tests/p4 -p test_export_tools.py -v
    python -B -m unittest discover -s tests/p4 -p test_grad_conflict.py -v
    python -B -m unittest discover -s tests/p4 -p test_make_kappa.py -v
    python -B -m unittest discover -s tests/p4 -p test_mixed_gallery.py -v
    python -B -m unittest discover -s tests/p4 -p test_r17.py -v
    python -B -m unittest discover -s tests/p4 -p test_r17_archives.py -v
    python -B -m unittest discover -s tests/p4 -p test_r18_execution.py -v
    python -B -m unittest discover -s tests/p4 -p test_r18_verdict.py -v
    python -B -m unittest discover -s tests/p4 -p test_r19_judge.py -v
    python -B -m unittest discover -s tests/p4 -p test_r20_calib.py -v
    python -B -m unittest discover -s tests/p4 -p test_r20_interventions.py -v
    python -B -m unittest discover -s tests/p4 -p test_r20_judge.py -v
    python -B -m unittest discover -s tests/p4 -p test_r22.py -v
    python -B -m unittest discover -s tests/p4 -p test_summarize_batch.py -v
    python -B -m unittest discover -s tests/p4 -p test_text_bank.py -v
    python -B -m unittest discover -s tests/p4 -p test_train_state_export.py -v

## 复现流程

各表图对应的代码见下文“论文表图与代码的对应”一节。概要如下，各步的命令行见括号中的说明文件或驱动脚本。

1. 训练检索编码器（GPU）：三个训练种子 101、102、103，各训练 60 轮取末轮权重，不按指标选择检查点。
2. 导出特征（GPU）：export_eval_split.py 导出开发集与测试集的逐模态特征，pack_feats.py 打包；export_train_ir_feats.py 导出训练身份的红外特征。
3. RGBT-PEDES 测试评估与判定（CPU）：r15_test.py 与 judge_test.py（参数见两个脚本开头的说明）。
4. 常数迁移对照与计时（CPU）：p4_r17.sh、r17_const.py、r17_judge.py（IRRA-main/tools/p4/transfer/README_r17.md）。
5. RGBNT201-PEDES（GPU 与 CPU）：IRRA-main/tools/p4/r18/p4_r18.sh，评估脚本经 run_frozen.py 执行，r18_verdict.py 判定。
6. 追加验证（CPU，其中一个阶段需 GPU）：IRRA-main/tools/p4/r19/p4_r19.sh（IRRA-main/tools/p4/r19/README_r19.md）。
7. 供体集合对照（CPU）：IRRA-main/tools/p4/r22/p4_r22.sh（IRRA-main/tools/p4/r22/README_r22.md）。

驱动脚本与说明文件中的默认路径是作者服务器上的路径，使用时需改为自己的路径，部分驱动支持用环境变量覆盖。

## R10 变化的组成统计与 DCAlign-S1（第二编码器）判读

本节 R23 文件除下表另注者外，取自开发提交 `5dcbd1c938a2169a99935c002635f11bb070b1f0`。其余代码仍以 `e4b261ccdad61466d4becdf86bddb0d9185a26c4` 的快照为基线。

| 文件（相对于 `IRRA-main`） | 来源 |
|---|---|
| `tools/p4/r23/r10_exchange.py`、`tools/p4/r23/r23_judge.py` | 取自开发提交，字节一致 |
| `tools/p4/r23/driver.py`、`tools/p4/r23/stage_process.py`、`tools/p4/r23/p4_r23.sh` | 取自开发提交，字节一致 |
| `tests/p4/test_r23_r10x.py`、`tests/p4/test_r23_stage_process.py` | 取自开发提交，字节一致 |
| `tools/p4/r23/training.py` | 公开快照专用，保留 `inside`、`write_json`，从开发提交 `eedde7df31f55c072c799c693a52a2a653e1ea59` 补入 `dataset_root` 和 `NOCOLOR_SHA256` |
| `tools/p4/r23/encoder_cli.py`、`resume.py`、`encoder_stages.py` | 取自开发提交 `eedde7df31f55c072c799c693a52a2a653e1ea59`，字节一致 |
| `tests/p4/test_r23_judge_rules.py` | 公开快照专用。原样提取开发测试中的判读规则和输入夹具 |

### R10 变化的组成统计

`r10_exchange.py` 在同一查询上比较两种方法的命中，分别统计未命中转为命中、命中转为未命中、两者都命中、两者都未命中，以及净变化。输出同时覆盖 R1、R5、R10。

将常数迁移对照（`p4_r17_out/const`、`p4_r18_out/const`、`p4_r18_out/subset/const`）及供体集合对照（`p4_r22_out/s1/rgbt`、`p4_r22_out/s1/rgbnt`、`p4_r22_out/s1/rgbnt_subset`）的逐查询记录和对应 `*_cells.csv` 放在同一输入根目录下，并保留这些相对路径。常数对照读取 `r17*perq_ext.pkl`，供体对照读取 `*perq_ext.pkl`。每个可用范围需要三个训练种子与三个拟合种子的九个单元。使用由复现流程生成的记录。结果写入输入根目录下的 `p4_r23_out/r10x`。X1 计算来源签名时会读取公开仓库的 HEAD，请在公开仓库的 Git 检出中运行。

从 `IRRA-main` 目录运行。`DATA_ROOT` 表示输入根目录，`REPO_DIR` 表示含 `IRRA-main` 的公开仓库目录。`p4_r23.sh` 的默认路径是作者服务器上的目录，使用时用 `P4_ROOT`、`P4_REPO`、`CONDA_BASE` 或直接调用时的 `--root` 指定自己的位置。下面的 Bash 命令假定所需 Python 环境已经激活。

```bash
python -B tools/p4/r23/driver.py --stage X1 --root "$DATA_ROOT"
STAGE=X1 P4_ROOT="$DATA_ROOT" P4_REPO="$REPO_DIR" SKIP_CONDA=1 bash tools/p4/r23/p4_r23.sh
```

公开复现流程经这两个入口只支持 X1。P0 在运行时需要未公开的 `r23/captions.py` 和训练侧核验函数，T0、T1、T2 依赖 P0 或未公开的 DCAlign-S1（第二编码器）训练流程。DCAlign-S1（第二编码器）的评估和判读使用下述独立命令。

### DCAlign-S1（第二编码器）验证

DCAlign-S1（第二编码器）的训练目标与文本处理代码移植自 `Yifei-AHU/RGBT-PEDE` 的提交 `1ca105f668fb71352d888a6c1f37e0b382461d0d`。该仓库未附许可证，这部分代码不随本仓库发布。公开版 `tools/p4/r23/training.py` 只保留路径解析与检查、校验值和 JSON 写出，未包含文本处理、配方派生与训练代码。

取得训练种子 101、102、103 各自的开发集、测试集和训练身份红外特征 NPZ 档案后，用冻结的 `r19_variants.py` 在开发集拟合并在测试集评估。对每个训练种子运行拟合种子 7001、7002、7003，各运行一次，共九个单元。`SEED` 和 `FIT` 表示本次的种子，`DEV_DIR`、`DEV_STEM` 分别表示开发档案所在目录与不含 `.npz` 的文件名，`TEST_NPZ` 与 `TRAIN_IR_NPZ` 表示另两份档案。`UNITS` 表示九个单元的上级目录，`JUDGE_DIR` 应位于 `$DATA_ROOT/p4_r23_out` 下。先创建各单元输出目录与判读目录。

```bash
mkdir -p "$UNITS/s${SEED}_f${FIT}"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B tools/p4/transfer/r19_variants.py --b12 . --feats "$DEV_DIR" --base "$DEV_STEM" --adapter "$DEV_STEM" --assign none --out "$UNITS/s${SEED}_f${FIT}" --tag "r19_s${SEED}_f${FIT}" --assign_seeds 7031 7032 7033 7034 7035 --mixes M0 M4 M6c M1g M4c60 M9 M5e M5f M4id M10 M4c25 M4c50 M4c75 --skip_joint --methods 'B*' CAET A-SRC-2f A-2f-EM A-2f-ctxn A-2f-ctxn-g GP-same KR RVN QE-DBA KRir RVNir QEir FeatImp FeatImp-g KR+M RVN+M QE+M KRir+M RVNir+M QEir+M GP+M QE+CAET QE+SRC2f QE+EM QE+Orc DB Raw Oracle-A QE+CtxOnly QE+SRC2f+kap QE+SRC2f+pI QE+Const QE+NoGate --grid_preset v3 --select_rule constrained --r_max 0.999999 --tie_break bstar --test_npz "$TEST_NPZ" --link_map train_lda --train_ir_npz "$TRAIN_IR_NPZ" --test_seed "$FIT" --perq_ext --nogate_rmax
```

九个单元完成后，`ORIGINAL` 指向原编码器的 `p4_r22_out/s1/rgbt`，用于读取九个单元的 M0 B* 参考格。判读写出 `r23_judge.json` 和 `r23_judge.md`。

```bash
mkdir -p "$JUDGE_DIR"
python -B tools/p4/r23/r23_judge.py --root "$DATA_ROOT" --units "$UNITS" --original "$ORIGINAL" --out "$JUDGE_DIR"
```

A 组含 M4、M6c、M1g、M4c60、M9。B 组含 M5e、M5f、M4id。差值单位为百分点。逐种子等权聚合拟合种子、分配种子和组内混合，配对区间使用身份簇百分位 bootstrap，4000 次，种子为 7。阈值作用于未舍入值。

1. V9-1 每个种子的 A 组 QE+M − QE-DBA mAP 均 ≥ +1.0，且区间下界 > 0。
2. V9-2 每个种子的 B 组 QE+M − QE-DBA mAP 和 R1 均 ≥ −0.3。
3. V9-3 比较 QE+M − QE+Const。每个种子须满足下列至少一个条件。A 组 mAP ≥ +0.5 且区间下界 > 0，同时 B 组 mAP ≥ −0.1、R1 ≥ −0.3。或者 B 组 mAP ≥ +0.3 且区间下界 > 0，同时 A 组 mAP 和 R1 均 ≥ −0.3。

V9-1 与 V9-2 同时成立时标记「重现」。V9-2 失败，或任一种子 A 组 mAP 差及其区间上界均小于 0 时标记「有损失」。V9-1 失败且满足以下任一条件时标记「未观察到增益」。全部 A 组区间均包含 0，或全部 A 组点估计的绝对值均小于 1.0。其余标记「不一致」。V9-3 单列。

本节合成测试从 `IRRA-main` 运行。X1 的来源签名需要在 Git 检出中运行测试，后台生命周期用例需要 Linux。

```bash
python -B -m unittest discover -s tests/p4 -p test_r23_r10x.py -v
python -B -m unittest discover -s tests/p4 -p test_r23_judge_rules.py -v
python -B -m unittest discover -s tests/p4 -p test_r23_stage_process.py -v
```

## R25 · 来源分层与固定前 10 名

本节的 R25 文件来自作者开发仓库提交 `0819ccf201a313415fd518af9e0c363888c9a1f8`。仓库其余文件的来源保持原有约定。

| 文件（相对于 `IRRA-main`） | 来源 |
|---|---|
| `tools/p4/transfer/r25_strata.py`、`tools/p4/r25/common.py`、`tools/p4/r25/record.py`、`tools/p4/r25/strata_agg.py` | 取自开发提交，`r25_strata.py` 整理过说明文字，`common.py` 更新了其中的校验值 |
| `tools/p4/r25/launch.py`、`tools/p4/r25/p4_r25.sh`、`tools/p4/r25/README_r25.md` | 开发提交的原始字节 |
| `tests/p4/test_r25.py`、`tests/p4/test_r25_background.py` | 开发提交的原始字节 |
| `tools/p4/r25/driver.py` | 公开仓库专用版本，保留干净工作区检查并记录实际 HEAD，放宽开发分支名与父提交的限制 |

评估、记录和汇总脚本取自开发提交，评估脚本整理过说明文字，见“说明文字的整理”一节。论文结果由开发版驱动得到。`tools/p4/r25/README_r25.md` 是开发仓库的原说明，分支名、拉取命令和目录对应作者的开发环境。公开仓库按本节运行。

### 两项分析与判读

两项分析均在查看原测试结果后设计，覆盖 RGBT-PEDES 和 RGBNT201-PEDES 全量。来源分层衡量逐项门控相对图库级强度和常数迁移的增益在何种来源条件下出现。以查询身份在本次图库中的可用性划分。有来源层同时有该身份的仅红外项和双模态完整项。无来源层有该身份的仅红外项且没有该身份的双模态完整项。其余层没有该身份的仅红外项。完整项包括同时有两种模态的噪声和模糊样本。身份只用于离线统计。

固定前 10 名衡量冻结头部后还剩多少增益。组合排序保留头方法前 10 名的项目及顺序，其余候选取尾方法的顺序。三个组合为 `QE-DBA>QE+M`、`B*>A-2f-ctxn` 和 `B*>QE+M`。保留比例 ρ 是 A 组中组合相对头方法的 mAP 差除以尾方法相对头方法的 mAP 差。分母不为正时记为无定义。

运行前写定的判读规则如下。差值使用未舍入的百分点。

- **V10** 对有来源和无来源层分别比较 QE+M 相对 QE+CtxOnly 及 QE+Const 的 AP。三个种子的差均 ≥ +0.5 且各自区间下界 > 0，判为额外增益。三个种子的差均 ≤ −0.5 且各自区间上界 < 0，判为损失。其余为未达到门槛。零样本层单列。R10 与仅红外正样本前 10 名命中率只作描述。
- **V11** 每个组合按 A 组逐种子的 ρ 判读。三个均 ≥ 0.5 为保留多数增益，三个均 < 0.5 为保留少数增益，其余为随种子而变。组合的 R1、R5 和 R10 与头方法逐查询一致，只用于正确性核对。另报告 `QE-DBA>QE+M` 在 B 组相对 QE-DBA 的三个种子 mAP 差是否均 ≥ −0.3。

分层按查询与单元组成的观测对加权，固定前 10 名分析按 R19 先平均单元、再等权平均组内混合。区间使用身份簇 bootstrap，4000 次，种子 7。

### 输入与运行

将两数据集的开发集、测试集及训练身份红外特征 NPZ、冻结的前端选择文件，以及常数迁移对照和追加验证的逐查询记录放在输入根目录下，保留原复现流程的相对路径。`DATA_ROOT` 表示你自己的输入根目录。

| 输入 | 相对于 `DATA_ROOT` 的位置 |
|---|---|
| RGBT 开发集 | `r13_inputs`（种子 101、102）与 `p4_r15_out/feats`（103） |
| RGBT 测试集与训练身份红外 | `p4_r15_out/feats`，以及 `p4_r13_out/train_ir`（101、102）或 `p4_r15_out/train_ir`（103） |
| RGBNT 全量开发集、测试集与训练身份红外 | `p4_r18_out/feats` 和 `p4_r18_out/train_ir` |
| 两数据集冻结的前端选择 | `p4_r15_out/test/constrained` 与 `p4_r18_out/test/constrained` 中相应种子单元 |
| 常数迁移与追加验证的逐查询记录 | `p4_r17_out/const`、`p4_r18_out/const` 与 `p4_r19_out/s1` 下的对应单元，用于回归核对 |

P0 校验代码、枚举和校验输入路径并生成计划。E 只用 CPU，根据固定选择在两个数据集各运行九个拟合单元并逐格写记录。S 校验产物和逐查询回归，再生成分层、固定前缀与判读结果。缺少 QE+CtxOnly 的可选追加验证档案时，S 会注明该部分未核对。STATUS 显示进度，PACK 仅打包 S 的摘要。结果写入 `DATA_ROOT` 下的 `p4_r25_out`。

启动脚本和开发版说明中的默认目录是作者服务器的目录。以下命令从公开仓库的 Git 检出根目录运行，先在已激活的 Python 环境中设定 `DATA_ROOT`，通过 `P4_ROOT` 和 `P4_REPO` 使用自己的目录。直接调用 Python 驱动时也可用 `--root`。

```bash
STAGE=P0 P4_ROOT="$DATA_ROOT" P4_REPO="$PWD" SKIP_CONDA=1 bash IRRA-main/tools/p4/r25/p4_r25.sh
STAGE=E P4_ROOT="$DATA_ROOT" P4_REPO="$PWD" SKIP_CONDA=1 bash IRRA-main/tools/p4/r25/p4_r25.sh
STAGE=S P4_ROOT="$DATA_ROOT" P4_REPO="$PWD" SKIP_CONDA=1 bash IRRA-main/tools/p4/r25/p4_r25.sh
```

每个阶段完成后再运行下一阶段。E 支持 `R25_PAR` 并行和 Linux 上的 `R25_DETACH=1` 后台执行。

`r25_strata.py` 不带新选项时沿用 `r19_variants.py` 的输出。`run_record` 的脚本路径和 SHA-256 仍指向冻结的 `r19_variants.py`。实际执行脚本的 SHA-256 由 E 阶段清单记录。

代码签名读取公开版的 `train.py`、`model/build.py`、`utils/options.py`，其字节与作者开发运行时不同。开发侧通过训练入口将 `tools/p4/r23/training.py` 纳入签名。公开版补入路径解析和校验值后，L1 仍从不含 DCAlign-S1 分派的训练入口遍历，R25 的代码签名不含该文件。开发侧签名还有公开快照缺少的 `datasets/dcalign_text.py`、`datasets/preprocessing.py`、`model/dcalign_s1.py`、`tools/p4/r23/captions.py` 和 `utils/qalr_v4_gate.py`。这些签名差异只影响同一检出下的计划校验和续跑匹配，评估与汇总数值不受影响。

合成测试从 `IRRA-main` 目录运行，后台生命周期用例需要 Linux。

```bash
python -B -m unittest discover -s tests/p4 -p test_r25.py -v
python -B -m unittest discover -s tests/p4 -p test_r25_background.py -v
```

## R26 · 图库内分配对照

这项对照衡量完整门控（`QE+M`）相对图库级门控（`QE+CtxOnly`）的增益有多少来自图库内各项的系数分配，有多少来自图库平均强度。对应正文表4中系数重新分配的两行、表5的“系数取均值”一列与补充材料表F5。

本节所列文件来自开发仓库提交 `5e9359d64c71df1b09d519484c077a36834198d4`。仓库其余部分的来源沿用上文的说明。

| 文件 | 来源 |
| --- | --- |
| `IRRA-main/tools/p4/transfer/r26_alloc.py` | 开发版评估脚本，只整理过说明文字 |
| `IRRA-main/tools/p4/r26/record.py`、`IRRA-main/tools/p4/r26/alloc_agg.py` | 开发版记录与汇总脚本，逐字节导出 |
| `IRRA-main/tools/p4/r26/driver.py` | 公开仓库专用版本，只放宽对作者开发分支名与父提交的核对，保留干净工作区和实际提交号检查 |
| `IRRA-main/tools/p4/r26/p4_r26.sh`、`IRRA-main/tools/p4/r26/README_r26.md` | 开发版启动脚本与说明，逐字节导出 |
| `IRRA-main/tests/p4/test_r26_eval.py`、`IRRA-main/tests/p4/test_r26_agg.py`、`IRRA-main/tests/p4/test_r26_driver.py` | 开发版合成测试，逐字节导出 |

### 两个变体与判读

两个变体保留 `QE-DBA` 前端、关联权重、仅红外接收项和并列处理。`QE+M-gmean` 用图库内实际被施加的、截断后的逐项系数均值代替各项系数。`QE+M-perm` 将同一组系数随机置换。每格默认 5 次置换，各次独立生成并单独记指标，汇总时先对同一查询的各次置换指标取均值。生成器种子是标签、拟合种子、混合、分配种子及从 1 开始的置换序号构成的紧凑 JSON 数组经 UTF-8 和 SHA-256 处理后，前 8 个字节所表示的大端整数。标签随范围及训练种子变化。空 `J`、没有完整项或 `J` 只有一项时，评估沿用 `QE+M` 的分数。

| 量 | 定义 |
| --- | --- |
| D1 | `QE+M` − `QE+M-gmean` |
| D2 | `QE+M` − `QE+M-perm` |
| D3 | `QE+M-gmean` − `QE+CtxOnly` |
| D0 | `QE+M` − `QE+CtxOnly` |
| ρ | A 组 mAP 的 D1 除以 D0，按训练种子计算。D0 不为正时为无定义。 |

A、B 组先等权汇总每种混合下的 15 格，再等权汇总组内混合。A 组分层沿用 R25。区间按身份簇抽样 4000 次，种子 7。分层区间采用比值型 bootstrap。

判读仅用于 RGBT-PEDES，RGBNT201-PEDES 全量给出同样的描述性数字。V12-1 分别用 A 组 mAP 的 D1、D2 判读。三个下界均大于 0 为“图库内分配有贡献”，三个区间均含 0 或三个上界均小于 0 为“未见图库内分配的贡献”，其余为“随种子而变”。V12-2 使用 A 组 mAP 的 D1 除以 D0。三个份额均至少为 0.5 为“增益多数来自图库内分配”，三个均低于 0.5 为“增益多数来自图库平均强度”，其余为“随种子而变”。任一分母不为正时为“无定义”。V12-3 用无来源层 AP 的 D1，三个区间下界均大于 0 为“逐项分配减轻了无来源层的损失”，其余为“未证实”。B 组 mAP 的 D1、D2 只作描述。

### 输入与运行

在 `DATA_ROOT` 下放置与 R25 相同的开发集、测试集和训练身份红外特征 NPZ，以及冻结的前端选择文件。按 R25 的相对路径放置，并在 `DATA_ROOT/p4_r25_out/e/<范围>/s<训练种子>_f<拟合种子>/records` 提供 R25 的 E 阶段逐格记录，用于回归核对。

从公开仓库根目录运行，`DATA_ROOT` 表示数据根目录。也可通过启动脚本的 `P4_ROOT` 和 `P4_REPO` 指定数据与仓库根目录。开发版脚本的默认路径是作者服务器上的目录，使用时以自己的路径覆盖。`tools/p4/r26/README_r26.md` 中的分支名、拉取命令和目录对应作者开发环境。公开版以本节的命令为准。

```bash
python -B IRRA-main/tools/p4/r26/driver.py --stage P0 --root DATA_ROOT
python -B IRRA-main/tools/p4/r26/driver.py --stage E --root DATA_ROOT
python -B IRRA-main/tools/p4/r26/driver.py --stage S --root DATA_ROOT
```

P0 核对公开检出的实际提交号、干净工作区、冻结脚本哈希和输入。E 在 CPU 上评估两个范围的 18 个单元，保存逐格记录与清单。S 核对 E 的清单与 R25 存档，随后生成对照、分层与判读结果。三个阶段均使用 CPU，输出写入 `DATA_ROOT/p4_r26_out`。

评估输出的 `run_record` 中，`script` 和 `script_sha256` 指向冻结的 `r19_variants.py`。实际执行的 `r26_alloc.py` 的 SHA-256 记录在 P0 的计划以及 E 单元清单中，RGBNT 全量也用该哈希核验待执行脚本。代码签名范围内，公开版与作者运行时的差异沿用 R25 一节的说明。公开版 `r26/driver.py` 的哈希也随源码差异而改变。这些差异影响同一检出内的计划校验与续跑匹配，评估与汇总的数值路径相同。

## R27 至 R33

论文以 MLM 损失权重为 1 的 IRRA 为基础编码器（`r19/training.py`、`configs/p4/r19_mlm1_override.yaml`）。MLM 损失权重为 2 的编码器只用于敏感性对照。

本节代码取自开发提交 `eedde7df31f55c072c799c693a52a2a653e1ea59`。R31 的 `driver.py`、`digest.py`、`p4_r31.sh` 及修复测试取自 `0c4da4bb51e61d0889bb3392917afb67402c2868`。R27 至 R33 的驱动均保留对应开发版原文，R25、R26 的驱动沿用公开仓库专用版本。

### 阶段、输入与运行环境

下表说明作者的实验流程。各轮目录相对 `IRRA-main/tools/p4/`，入口为 `rNN/p4_rNN.sh`，用 `STAGE` 选择阶段，`STATUS` 在 CPU 上查询状态。各目录的 `README_rNN.md` 保留开发环境说明、运行顺序与判读规则。涉及未公开代码的限制见下文“公开版本的运行范围”。

默认目录指向作者服务器。用 `P4_ROOT` 指定自己的数据与各轮产物根目录，保留各轮的相对目录结构。R27 至 R29 另用 `P4_REPO` 指向仓库根目录，R30 至 R33 从脚本位置定位仓库。涉及 RGBT 图像的流程按相应轮次说明设置 `RGBT_ROOT_DIR`。以下除标明 GPU 的计算外均使用 CPU，设备预检还会读取 GPU 信息。

| 轮次与入口 | 用途与阶段 | 主要输入 |
| --- | --- | --- |
| R27 · `p4_r27.sh` | 开发集诊断。PRE 核对输入，S0 与 R20 回归比对，F 检查前端网格、强度曲线与权重，L 比较三种红外关联空间及未校准对照。D 用冻结的 DINOv2 提取红外特征（GPU），DL 比较 CLS 与 GeM 关联，J 汇总判读。 | R20 的 MLM2 开发输入及 P0 记录、R19 的 MLM1 开发和训练红外档案、S4 选择、图像、划分与本地 DINOv2 权重。 |
| R28 · `p4_r28.sh` | 单独训练红外关联器 B1，论文未采用。PRE 核对输入，S0 与 R27 比对，T 训练两套配方（GPU），X 先做 X0 退化重放核对再导出（GPU），E 比较原关联与独立关联，J 汇总。 | MLM1 模型、开发与训练红外档案、缩减训练集和开发集图像、划分、ViT-B 权重与 R27 的 F 记录。 |
| R29 · `p4_r29.sh` | ViT-L 与 DCAlign-F 开发集实验。PRE 核对环境与输入，H 核对参考模型，S0 核对默认评估与 MLM1 配方。TL、TD 分别训练 ViT-L、DCAlign-F，XL、XD 分别导出开发与训练红外特征（四阶段均用 GPU）。G 检查编码器表现，E 评估迁移，J 汇总。 | 两个数据集的 MLM1 配方与记录、DCAlign-S1 权重与记录、参考实现、预训练权重、训练和开发图像及划分。 |
| R30 · `p4_r30.sh` | PRE 只读核验生产记录、封存清单和环境。XT 先做 XT0 顺序与退化核对，再导出并封存新编码器测试特征（GPU），不计算检索分数。 | R19、R28、R29 的配置、权重、档案与摘要，测试标注、划分和图像。 |
| R31 · `p4_r31.sh` | 冻结与测试评估。PRE 核验封存输入，FZ 固定方法、输入与命令，T0 核对参数与特征，T1 评估各编码器，T1b 比较关联空间与曲线。T2 先核对历史重建，再在基础编码器上按原脚本重跑 R15 至 R26 的测试侧项目。PLAN 只读列出补跑计划，J 汇总。 | 开发、训练红外和封存测试档案，选择文件、相机与划分记录、末轮权重及历史输出。 |
| R32 · `p4_r32.sh` | 冻结后的补充分析。PRE 核验输入并估算资源，S0 与 R31 比对，E 评估对称传播、GSRW、MBSOS、缺失率、双向缺失与截断关联，TM 用合成特征测量不同规模的耗时，J 汇总。 | 两个数据集的 MLM1 档案、封存摘要和可用的 R31 记录。 |
| R33 · `p4_r33.sh` | 只读提取。PRE 核对 R31 完成状态和资源，X 依次提取前列命中、门控参数、来源覆盖及权重、案例、选择记录、训练统计、组成与曲线，J 汇总。X2 只用开发和训练红外档案重建拟合参数。 | R31 正式输出、历史对照与诊断记录、开发和训练红外档案、标注及其摘要。 |

### 公开版本的运行范围

- R29 的 PRE 需要 `r23/training.py` 中未公开的 DCAlign-S1 路径与文本核验函数 `stage_paths`、`records`，因此依赖 PRE 的 TL、TD 及后续导出、评估和汇总无法从头跑通。R29 的 H、TD、XD 分别缺少 `hookcheck.py`、`dcalign_f.py`、`export_fused.py`，它们用于核对、包含或导入未发布的移植代码。
- R30 的 XT 共用 `r30/test_export.py`，该文件在导入时依赖 `export_fused.py`，所有编码器的测试导出均受限。
- R31 的历史副本 `replay/p4_r15_test.sh` 因含固定远端主机名未收录，`replay/p4_r15_s103.sh` 要求原 R15 提交，两者均不用于 T2 的实际评估。
- 在 `IRRA-main` 下用 `python -B -m pytest -o pythonpath=tests/p4` 后接测试文件路径。未收录依赖移植模块的 `test_r29_dcalign_f.py`、`test_r29_export.py`、`test_r30_export.py`，以及 `test_r31_fix1.py` 中读取开发历史的用例，其余修复测试见 `test_r31_fix1_public.py`。

## 论文表图与代码的对应

表中阶段沿用作者运行时的名称，公开版本的入口限制见上节。

| 论文位置 | 代码与阶段 |
| --- | --- |
| 表1 的来源覆盖率 | R33。 |
| 表2，表D1 至 D5 | R31 T1（`r31_eval.py`）。GSRW、MBSOS、QE-DBA+对称传播及其变体来自 R32 E（`r32_eval.py`、`r32/baselines.py`）。 |
| 表3，表E1 至 E3 | 基础编码器训练见 `r19/training.py`，ViT-L 训练见 `r29/train_vitl.py`。评估见 R31 T1。 |
| 表4，表F1 至 F4，图4 | R31 T1、T1b。表4 中系数重新分配的两行与表F5 来自 R31 T2 重跑 R26。 |
| 表5，表F6 | R31 T2 重跑 R25。 |
| 附录F.6 的供体放宽 | R31 T2 重跑 R22。 |
| 图2(a)，表G1 | R31 T1。 |
| 图2(b)，表G2 | R32 E。 |
| 表G3，表G4 | R31 T2 重跑 R18、R19。 |
| 表H1 | R31 T2 的 R17X 与 R33。 |
| 表H2，表H4 | R31 T2 的 R23 X1、R25。 |
| 图3，表B4，表B5，表G5，表H3，附录H.5 | R33 的 `extract.py`、`rankings.py`、`refit.py`、`tables.py` 等提取模块。 |
| 表I1，表I2 | R32 TM、E。 |
| 附录J | R20、R27、R28 的开发集实验。 |

## 论文中的名称与代码中的名称

论文正文与补充材料按内容称呼各方法与缺失机制，代码、配置与输出文件沿用实验阶段的记号，对应关系见下表。

| 论文正文 | 代码 | 说明 |
| --- | --- | --- |
| SGT | `迁移层` | 红外关联、来源门控与分数迁移三步，接在前端之后 |
| 基线 | `B*` | 可用性感知的打分与校准，不做重排 |
| QE-DBA（默认前端） | `QE-DBA` | α-QE/DBA |
| QE-DBA-IR | `QEir` | QE-DBA 在红外链接图上的变体 |
| KR，RVN | `KR`、`RVN` | k-reciprocal 重排与按视觉邻居重排 |
| KR-IR，RVN-IR | `KRir`、`RVNir` | 二者在红外链接图上的变体 |
| 对称传播 | `GP-same` | 含红外项之间的对称分数传播 |
| 基线+SGT | `A-2f-ctxn` | SGT 直接接在基线之后 |
| QE-DBA+SGT（完整方法） | `QE+M` |  |
| 常数强度 | `QE+Const` |  |
| 全强度（不设门控） | `QE+NoGate` |  |
| 仅图库级统计（图库级门控） | `QE+CtxOnly` |  |
| 仅逐项证据 | `QE+SRC2f` |  |
| 系数取图库内均值，系数在图库内随机置换 | `QE+M-gmean`、`QE+M-perm` | 以 QE+M 在每张图库上给出的系数为基础（R26） |
| EM 估计来源基率 | `QE+EM` |  |
| 隐式拒绝（空选项） | `QE+CAET` |  |
| 供体放宽为含红外项 | `QE+M-dH` |  |
| 真值参考 | `QE+Orc` | 读取测试身份标签，只作诊断 |
| 特征插补 | `FeatImp-r`、`FeatImp-g` | 前者用同一逐项门控系数，后者用全局系数 |
| 保留前 10 名 | `固定前 10 名`（`R25`） |  |
| DCAlign-S1 | `第二编码器`（`r23`） |  |
| A1、A2、A3、A4、A5 | `M4`、`M6c`、`M1g`、`M4c60`、`M9` | A 组，机制允许来源存在 |
| B1、B2、B3 | `M5e`、`M5f`、`M4id` | B 组，每个仅红外项都没有来源 |
| 身份内缺失相关性 c | `M4c25`、`M4c50`、`M4c75` | c = 0 为 M4，c = 1 为 M4id |
| 按外观生成缺失的机制 | `M10` |  |
| 模拟可用性图库 | `episode` |  |
| 正文式(5)的最大链接强度 | `f1F` | 式(5)中到其他仅红外项的最大链接强度为 f1I |
| 基础编码器 | `mlm1` |  |
| IRRA（MLM权重2） | `mlm2` |  |
| DCAlign-F | `dcalignf` |  |
| ViT-L | `vitl` |  |
| QE-DBA+对称传播 | `QE+GP-same` |  |
| GSRW，GSRW-IR | `GSRW`、`GSRWir` |  |
| QE-DBA+GSRW | `QE+GSRW` |  |
| MBSOS，MBSOS（未校准），MBSOS-IR | `MBSOS-cal`、`MBSOS`、`MBSOSir-cal` |  |
| 空白图编码，未校准余弦 | `Raw`、`DB` |  |
| 基线+仅逐项证据，基线+EM，基线+隐式拒绝，基线+真值参考 | `A-SRC-2f`、`A-2f-EM`、`CAET`、`Oracle-A` |  |
| 特征插补（系数为1） | `FeatImp` |  |
| 逐项证据+同质性指数，逐项证据+仅红外占比 | `QE+SRC2f+kap`、`QE+SRC2f+pI` |  |
| 开发集选定的缩放因子 | `QE+M-lam`、`QE+M-lam2` |  |
| 截断关联（K = 10，50） | `QE+M-k10`、`QE+M-k50` |  |
| 红外关联空间 WCCN，原始余弦，只中心化 | `L0`、`L1`、`L2` | R31 的 `link_space` 省略时为 L0，显式取 L1 或 L2。R27 用 `link_variant`。 |
| 缺失率0.2，0.8 | `MR20`、`MR80` |  |
| 双向缺失（缺红外0.1，0.2，0.3） | `BD10`、`BD20`、`BD30` |  |
| 按相机1、相机2整体缺失 | `Mcam1`、`Mcam2` |  |
| 异相机限定，异相机限定并重新拟合 | `QE+M-xcam`、`QE+M-xcam-refit` |  |

## 说明文字的整理

下表所列脚本在公开版中整理过注释、文档字符串与提示文字，计算代码与作者运行时相同。引用这些脚本的驱动、启动脚本与测试随之更新了校验值和对应的提示文字。作者的运行记录保存的是整理前的校验值，两者对应如下，均取 sha256 的前 16 位。

| 脚本（相对于 IRRA-main/tools/p4） | 作者运行时 | 公开版 |
| --- | --- | --- |
| `r18/r18_verdict.py` | `ab7884c49f882632` | `549ed303b3f3ad13` |
| `r20/r20_judge.py` | `066452af7dac4c26` | `bf1516ce1577d1a6` |
| `transfer/judge_test.py` | `1375f6add366f72e` | `6eb9f68fee91fd16` |
| `transfer/r13_protocol.py` | `b657ff06ea0172ca` | `d5f65e7da8d72898` |
| `transfer/r14_app.py` | `78465684f8880e0f` | `dfcb5efe55996f9a` |
| `transfer/r15_test.py` | `670a89bed5c5a7a3` | `82b080d9043864a0` |
| `transfer/r17_const.py` | `0871f83d715f64fe` | `504ca32ef9ce83a5` |
| `transfer/r17_judge.py` | `3a5d73fcec8cb448` | `ceade7556af55df1` |
| `transfer/r18_xcam.py` | `ea2951d63034244a` | `2b07d91d4075d257` |
| `transfer/r18_xcam_judge.py` | `e434efe0e44f1fff` | `33c17bce65b22c16` |
| `transfer/r19_variants.py` | `9be549c92312fb2b` | `8b4abc35c93e849f` |
| `transfer/r20_dq.py` | `2398106019898ef1` | `bb2b738aacc8cec8` |
| `transfer/r22_donor.py` | `7800d40697d69dda` | `3e649c3d0550d674` |
| `transfer/r25_strata.py` | `9a251d31b0e1449f` | `03492957747afdc5` |
| `transfer/r26_alloc.py` | `1844222966833751` | `cb6293e107b7472a` |
| `transfer/r27_s0.py` | `c5b5150993131a41` | `5577e6e46a0775c4` |
| `transfer/r28_s1b.py` | `681176bf3e997498` | `042ec233c55233aa` |
| `transfer/r29_s1a.py` | `9f822b17e868398c` | `7524a461510693ec` |
| `transfer/r31_eval.py` | `4e061b40b5472141` | `4b4544de918aa58d` |
| `transfer/r32_eval.py` | `9b7b711766f89c86` | `2a67a886b2382ce5` |

## 许可与致谢

代码在 IRRA（Jiang 与 Ye，CVPR 2023，Cross-Modal Implicit Relation Reasoning and Aligning for Text-to-Image Person Retrieval）的开源实现基础上修改。IRRA 采用 MIT 许可（IRRA-main/LICENSE），本仓库中新增与修改的部分同样按 MIT 许可发布；IRRA-main/README.md 是上游项目的说明。分词器词表 IRRA-main/data/bpe_simple_vocab_16e6.txt.gz 来自 OpenAI CLIP。

## 联系

问题请在本仓库提 Issue。
