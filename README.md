# Source-Gated Score Transfer（来源门控的分数迁移）

论文《混合可用性图库下基于来源门控分数迁移的RGB-T文本行人检索》（Source-Gated Score Transfer for Text-to-RGB-T Person Retrieval over Mixed-Availability Galleries，投稿中）的实验代码。

本仓库是作者开发仓库在一个提交上的代码快照，只含代码、配置、测试、划分名单，以及运行所需的词表、依赖清单与说明文件。全部文件的 sha256 见 FILES.sha256，论文补充材料表N1所列冻结脚本的校验值与之一致。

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

## 许可与致谢

代码在 IRRA（Jiang 与 Ye，CVPR 2023，Cross-Modal Implicit Relation Reasoning and Aligning for Text-to-Image Person Retrieval）的开源实现基础上修改。IRRA 采用 MIT 许可（IRRA-main/LICENSE），本仓库中新增与修改的部分同样按 MIT 许可发布；IRRA-main/README.md 是上游项目的说明。分词器词表 IRRA-main/data/bpe_simple_vocab_16e6.txt.gz 来自 OpenAI CLIP。

## 联系

问题请在本仓库提 Issue。
