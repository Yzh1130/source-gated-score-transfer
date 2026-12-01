# Source-Gated Score Transfer（来源门控的分数迁移）

论文《混合可用性图库下基于来源门控分数迁移的RGB-T文本行人检索》（Source-Gated Score Transfer for Text-to-RGB-T Person Retrieval over Mixed-Availability Galleries，投稿中）的实验代码。

本仓库以作者开发仓库的代码快照为基线，另附下文标注来源的 R23 统计与判读代码。发布内容包括代码、配置、测试、划分名单，以及运行所需的词表、依赖清单与说明文件。全部文件的 sha256 见 FILES.sha256，论文补充材料表N1所列冻结脚本的校验值与之一致。

## 仓库内容

- IRRA-main/tools/p4/transfer/：迁移层与各对照方法的评估脚本。r15_test.py 是测试评估主脚本，r17_const.py、r18_xcam.py、r19_variants.py、r22_donor.py 在其上增加对照与追加验证；judge_test.py、r17_judge.py 是判定脚本。
- IRRA-main/tools/p4/r18/、r19/、r22/：第二数据集、追加验证与供体集合对照的驱动、运行器与判定脚本。
- IRRA-main/tools/p4/r20/ 与 transfer/r20_dq.py：论文补充材料附录M中只在开发集上做的扩展尝试。
- IRRA-main/tools/p4/ 下的 export_eval_split.py、export_train_ir_feats.py、pack_feats.py：特征导出与打包。
- IRRA-main/ 下的 model、datasets、processor、solver、utils、train.py、test.py：检索编码器的训练与测试代码，在 IRRA 的基础上改造到 RGB-T。
- IRRA-main/splits/：RGBT-PEDES 的开发身份名单，RGBNT201-PEDES 的开发身份名单及其与 RGBT-PEDES 的重叠映射。
- IRRA-main/tests/p4/：单元测试与流程测试。其中一部分依赖作者开发仓库的历史提交、已导出的特征档案或数据集，在本快照中不能运行；不依赖这些的模块见下文“不需要数据的快速检查”。
- standalone/：不在开发仓库内的独立脚本与配置。r17x_readout.py 与 ir10.py 用于论文补充材料附录N.4第(5)步（R5丢失组成、仅红外正样本的前10名命中），p4_exact_means.py 与 p4_exact2.py 用于第(8)步（三种子均值），b8_recompute2.py 用于第(9)步（参数重算）；configs/base_clean.yaml 是在 RGBT-PEDES 上训练检索编码器所用的配置，configs/config_derivation.json 记录该配置的派生方式。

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

完整步骤、参数与各表图对应的产物见论文补充材料附录N。概要如下，各步的命令行见括号中的说明文件或驱动脚本。

1. 训练检索编码器（GPU）：三个训练种子 101、102、103，各训练 60 轮取末轮权重，不按指标选择检查点。
2. 导出特征（GPU）：export_eval_split.py 导出开发集与测试集的逐模态特征，pack_feats.py 打包；export_train_ir_feats.py 导出训练身份的红外特征。
3. RGBT-PEDES 测试评估与判定（CPU）：r15_test.py 与 judge_test.py（IRRA-main/tools/p4/transfer/README_r15.md）。
4. 常数迁移对照与计时（CPU）：p4_r17.sh、r17_const.py、r17_judge.py（IRRA-main/tools/p4/transfer/README_r17.md）。
5. RGBNT201-PEDES（GPU 与 CPU）：IRRA-main/tools/p4/r18/p4_r18.sh，评估脚本经 run_frozen.py 执行，r18_verdict.py 判定。
6. 追加验证（CPU，其中一个阶段需 GPU）：IRRA-main/tools/p4/r19/p4_r19.sh（IRRA-main/tools/p4/r19/README_r19.md）。
7. 供体集合对照（CPU）：IRRA-main/tools/p4/r22/p4_r22.sh（IRRA-main/tools/p4/r22/README_r22.md）。

驱动脚本与说明文件中的默认路径是作者服务器上的路径，使用时需改为自己的路径，部分驱动支持用环境变量覆盖。

## R10 变化的组成统计与第二编码器判读

本节新增的 R23 文件来自开发仓库提交 `5dcbd1c938a2169a99935c002635f11bb070b1f0`。仓库其余代码仍以 `e4b261ccdad61466d4becdf86bddb0d9185a26c4` 的快照为基线。

| 文件（相对于 `IRRA-main`） | 来源 |
|---|---|
| `tools/p4/r23/r10_exchange.py`、`tools/p4/r23/r23_judge.py` | 取自开发提交，字节一致 |
| `tools/p4/r23/driver.py`、`tools/p4/r23/stage_process.py`、`tools/p4/r23/p4_r23.sh` | 取自开发提交，字节一致 |
| `tests/p4/test_r23_r10x.py`、`tests/p4/test_r23_stage_process.py` | 取自开发提交，字节一致 |
| `tools/p4/r23/training.py` | 公开快照专用。原样保留判读使用的 `inside` 路径检查与 `write_json` 写出函数 |
| `tests/p4/test_r23_judge_rules.py` | 公开快照专用。原样提取开发测试中的判读规则和输入夹具 |

### R10 变化的组成统计

`r10_exchange.py` 在同一查询上比较两种方法的命中，分别统计未命中转为命中、命中转为未命中、两者都命中、两者都未命中，以及净变化。输出同时覆盖 R1、R5、R10。

将常数迁移对照（`p4_r17_out/const`、`p4_r18_out/const`、`p4_r18_out/subset/const`）及供体集合对照（`p4_r22_out/s1/rgbt`、`p4_r22_out/s1/rgbnt`、`p4_r22_out/s1/rgbnt_subset`）的逐查询记录和对应 `*_cells.csv` 放在同一输入根目录下，并保留这些相对路径。常数对照读取 `r17*perq_ext.pkl`，供体对照读取 `*perq_ext.pkl`。每个可用范围需要三个训练种子与三个拟合种子的九个单元。使用由复现流程生成的记录。结果写入输入根目录下的 `p4_r23_out/r10x`。X1 计算来源签名时会读取公开仓库的 HEAD，请在公开仓库的 Git 检出中运行。

从 `IRRA-main` 目录运行。`DATA_ROOT` 表示输入根目录，`REPO_DIR` 表示含 `IRRA-main` 的公开仓库目录。`p4_r23.sh` 的默认路径是作者服务器上的目录，使用时用 `P4_ROOT`、`P4_REPO`、`CONDA_BASE` 或直接调用时的 `--root` 指定自己的位置。下面的 Bash 命令假定所需 Python 环境已经激活。

```bash
python -B tools/p4/r23/driver.py --stage X1 --root "$DATA_ROOT"
STAGE=X1 P4_ROOT="$DATA_ROOT" P4_REPO="$REPO_DIR" SKIP_CONDA=1 bash tools/p4/r23/p4_r23.sh
```

公开复现流程经这两个入口只支持 X1。P0、T0、T1、T2 阶段依赖未公开的第二编码器流程。第二编码器的评估和判读使用下述独立命令。

### 第二编码器验证

第二编码器的训练目标与文本处理代码移植自 `Yifei-AHU/RGBT-PEDE` 的提交 `1ca105f668fb71352d888a6c1f37e0b382461d0d`。该仓库未附许可证，这部分代码不随本仓库发布。公开版 `tools/p4/r23/training.py` 只含判读用的路径检查与 JSON 写出函数。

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

## 许可与致谢

代码在 IRRA（Jiang 与 Ye，CVPR 2023，Cross-Modal Implicit Relation Reasoning and Aligning for Text-to-Image Person Retrieval）的开源实现基础上修改。IRRA 采用 MIT 许可（IRRA-main/LICENSE），本仓库中新增与修改的部分同样按 MIT 许可发布；IRRA-main/README.md 是上游项目的说明。分词器词表 IRRA-main/data/bpe_simple_vocab_16e6.txt.gz 来自 OpenAI CLIP。

## 联系

问题请在本仓库提 Issue。
