# 第二十轮开发集评价

本目录提供 PRE、S0、开发集 P0 与 P1-inputs。P0 依据规格 v2.1 及补充说明 1、2，P1-inputs 依据规格 v3。两阶段均使用身份隔离的开发集两折评价。

候选四依据第二十一轮规格 v1。新增开发集 A0 关联诊断与 A1 检索筛选。

## 来源与数值约定

`tools/p4/transfer/r20_dq.py` 的来源为 `r19_variants.py`，源文件 SHA256：

```text
9be549c92312fb2b7f39911bee4a43119caa93060e10b27cd3340aa6292c0a7d
```

来源脚本在模块顶层解析参数、载入档案并执行拟合，不能通过普通 import 获得一个可添加命令行选项的未执行入口，因此保留其完整数值代码和继承的测试模式，另加默认关闭的 R20 分支。不加任何 R20 选项时，cells、diag_cells、selection、summary 与来源脚本逐位相同；继承的测试模式仅用于本机合成档案的等价测试，驱动不构造或调用该模式。

其他既有代码通过 import 复用：`r19.core` 的链接与相机函数，`r19.driver` 的单元签名、完成标记、stale、线程池、阶段锁和子进程资源记录，`r19.r19_judge` 的身份簇抽样函数。R20 驱动的初始化、守卫和结束记录单独实现，因为输出根、保护目录策略和阶段状态不同；单元执行函数不复制。开发身份分折通过 AST 读取 `r20_dq.py` 中同一 `split_folds` 函数体，并给定相同的身份集合、种子与折数，避免导入顶层拟合入口。判读中不同混合的查询集合不等长时，共享同一批身份重抽索引并逐混合重算查询均值；等长集合与已有抽样函数逐例对拍。

## 可选计算

全部 R20 选项默认关闭。`--dq_gate` 在原 60 个 episode、相同训练行及相同四维标准化设计矩阵上，以关联正确质量 u 拟合分数型逻辑回归。`ka` 使用最终固定值；原门控不重新拟合、不被替换。二元标签的重复行加权拟合与原 src2N 做概率自检。DQ 的拟合标签始终显式含 0 与 1；可拟合性按总样本权重检查，不能拟合时记录 unfit，不产生 DQ 方法行。原包装器的单类常数规则不会替换此拟合。

新方法只在 `--methods` 中出现时输出。OrcE、OrcU、OrcA 和 wc/cc 是使用真值的诊断方法；DQ 是可部署门控。`effective_weights` 与原 `post_update` 使用相同的行和截断。wc 与 cc 分别删除错误/正确供体权重，被删质量留在自身分数，不对剩余供体重新归一化。新增 mass_correct、mass_wrong 使用实际截断后权重，原诊断列口径保留。

`--calib` 要求 `--dq_gate`。映射为 lambda × s^eta，lambda 为原网格中的正值，eta 为 0.5、0.75、1、1.5、2。两种信号使用同一选择函数、选择图库和网格。R1 的每类约束为 dR1≥−0.5、dR10≥−1.0，R2 的 dR10 下限为−2.0；无可行点时按最差类 dR10 回退。选择值、可行性和未舍入网格统计写入带 r20 前缀的 selection 字段。

二维选择的目标值相差小于 1e-12 时视为并列，依次取较小 lambda、较小 abs(log eta)、较小 eta，不为 eta=1 设特例。目标值两两相差至少 1e-12 时，eta=1 的选择与冻结 `core.select_lambda` 对拍一致；近并列边界存在已知差异，因为旧一维函数取精确最大值。旧 `QE+M@lambda`、`--lam_curve` 的路径继续调用冻结函数。每次二维选择记录 tie_triggered、tie_objective、tie_candidates；摘要列出触发拟合及未舍入候选值。

`--curves2d M DQ OrcU` 和 `--curves1d OrcE` 只报告评估网格点，不用于在评估图库选参；二维名称带逗号。新增曲线不存逐查询记录或区间。原 `--lam_curve` 保持原数值路径。`--topk_protect 10` 使用 QE-DBA/B★ 的前十名固定排序，逐查询验证 R1、R5、R10 不变；其余候选保留更新分数。

## 开发产物

每个评价单元输出既有 `r12_<tag>_cells.csv`、`diag_cells.csv`、`selection.json`、`summary.csv`，并按选项输出：

- `r20_<tag>_perq_dev.pkl`：键为 `(split, fold, evalset, mixture, aseed, method)`，每条记录有 q、qid、AP、R1、R5、R10、mINP。q 直接使用原代码的 qe，是开发档案的全局查询下标；qid 为 qraw[qe]。训练种子在单元 manifest 中。R1/R5/R10 为 0/1，AP/mINP 与 cells 同为百分数。
- `r20_<tag>_items.npz`、`fitrows.npz`、`items_schema.json`：仅红外评估项、episode 训练行及列类型。gidx 是档案全局图库下标。r_M 是截断前 src2N 概率，r_DQ 在无模型时为 NaN；u 与最终关联温度一致。
- `r20_<tag>_gate.json`：每次拟合的系数、标准化常数、温度、选择结果、样本统计、自检差和三个拟合计时。DQ 开启时也记录拟合状态，unfit 不使其他方法中断。
- `r20_<tag>_lossdecomp.csv`：K=5、10 的丢失/获得查询数、互斥 e1–e4、k1_count，以及按仅红外 entrant 计的 u/corr/wrong 均值。
- `r20_<tag>_camhomo.csv`：h 为最近邻仅红外比例，h_I 为与原 gal_ctx 完全一致的 h−pI，kappa/pI 与 gal_ctx2 一致。置换固定全局最近邻，在相机内仅置换可用性标签，报告原始 h 的 residual/z；不把相机作为门控输入。

## 正式输入与禁用输入

路径沿用 R19 README。令 s=101、102、103：

| 数据集 | 输入 | 路径 |
|---|---|---|
| RGBT | s101/s102 开发档案 | `/root/autodl-tmp/r13_inputs/base_ref_s{s}.npz` |
| RGBT | s103 开发档案 | `/root/autodl-tmp/p4_r15_out/feats/base_ref_s103.npz` |
| RGBT | s101/s102 训练红外 | `/root/autodl-tmp/p4_r13_out/train_ir/base_ref_s{s}_train_ir.npz` |
| RGBT | s103 训练红外 | `/root/autodl-tmp/p4_r15_out/train_ir/base_ref_s103_train_ir.npz` |
| RGBNT | 开发档案 | `/root/autodl-tmp/p4_r18_out/feats/r201_dev_s{s}.npz` |
| RGBNT | 训练红外 | `/root/autodl-tmp/p4_r18_out/train_ir/r201_s{s}_train_ir.npz` |
| RGBNT | 相机来源 | `/root/autodl-tmp/p4_r18_out/feats/cams_s{s}.npz` |

PRE 共核对 15 个文件。相机来源只访问 dev_cams；派生文件只含同样的 dev_cams 与空 test_cams。读取开发档案中的 PID 与原始身份映射核对长度、双相机身份数及五个划分种子两折的统计。

禁用输入清单逐名为：

```text
test_base_s101.npz
test_base_s102.npz
test_base_s103.npz
r201_test_s101.npz
r201_test_s102.npz
r201_test_s103.npz
r201_testnov_s101.npz
r201_testnov_s102.npz
r201_testnov_s103.npz
```

另拒绝任何以 test 开头的 NPZ。禁用参数为 `--test_npz`、`--test_seed`、`--fixed_selection`、`--assign_nested_from`、`--max_per_id`、`--allow_crossfit_test`。单元开始前检查参数、内联参数、输入路径及目录内文件；命中即 STOPPED，不启动子进程。

## 阶段与守卫

输出根为 `/root/autodl-tmp/p4_r20_out`。PRE 的全部文件，包括 STATUS_PRE、digest 和锁，严格位于 checks 内。S0/P0 的 STATUS 与 DIGEST 位于输出根。成功状态只有 COMPLETE；阶段执行时为 RUNNING，失败为 STOPPED。P0 要求 S0 完成，且 S0 提交到 HEAD 的评价依赖路径没有差异。

S0 在两数据集 s101 上执行默认开发等价与扩展选项不扰动检查，不使用任何测试档案。P0 为两数据集×三训练种子×五划分种子的 30 个评价单元；每单元两折、三个分配种子，RGBNT 使用仅开发相机派生与相机混合。`R20_SMOKE=1` 则为两个顺序评价单元，输出 p0_smoke，并运行仅格式检查，不计算判据或路线。

旧 p4_r15_out、p4_r17_out、p4_r18_out 逐文件内容哈希；p4_r19_out 中不大于 64 MiB 的文件做内容哈希，大文件核对字节数与 mtime_ns。守卫不解析受保护文件内容。每单元结束及阶段结束重算，变化则停止派发并等待已运行单元结束。旧签名不匹配的单元保留在 _stale，不删除。完整命令行、输入哈希、线程设置和源码哈希均进入 manifest。

## 启动

从服务器 Git 根执行，默认 conda 环境为 rgbt5090，BLAS/OMP/MKL 均为一个线程：

```bash
cd /root/autodl-tmp/IRRA-p4
env STAGE=PRE R20_PAR=1 R20_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r20/p4_r20.sh
env STAGE=S0 R20_PAR=1 R20_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r20/p4_r20.sh
env STAGE=P0 R20_PAR=1 R20_MIN_FREE_GB=10 R20_SMOKE=1 bash IRRA-main/tools/p4/r20/p4_r20.sh
env STAGE=P0 R20_PAR=3 R20_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r20/p4_r20.sh
env STAGE=P1 R20_SMOKE=1 R20_PAR=1 R20_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r20/p4_r20.sh
env STAGE=P1 R20_PAR=3 R20_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r20/p4_r20.sh
```

已激活环境时可用 `SKIP_CONDA=1 PYTHON=/absolute/python`。本机合成演练另用 `P4_ROOT`、`P4_REPO`、`R20_SPEC_JSON`、`R20_SYNTHETIC=1` 指向独立夹具；`--spec` 只在 synthetic 模式开放，不能替换正式协议。Windows 无 wait4 时 RSS 写 null，不能视为实测零占用。冒烟耗时预测根据单元数与混合×分配种子数比例给出，两种估计都只作资源预算。

## 判读与独立干预函数

P1-inputs 在 P0 命令上启用 `--gate_x`。QE+MX 拟合二元 E 标签，QE+DQX 拟合供体质量 u。两者共用 `[z(f1F), z(Δ), z(margF), z(recip), z(lrank), z(κ̂), z(p̂_I)]`，沿用 P0 的拟合行、标准化参数、选择图库及 R1/R2 规则。DQX 不可拟合时，该折不输出 DQX 方法及曲线。

更新源码后先完成 PRE 和 S0。S0 的 expanded 检查覆盖 MX、DQX 及其曲线。P1 使用同一批 30 个评估单元和 3 个相机派生单元，冒烟使用 2 个评估单元，写入 `p1_smoke`、`reports/P1_smoke` 与 `checks/P1_smoke_estimate.json`。全量 P1 使用 `p0` 中既有 cells 做复现核对，启动、单元结束和阶段结束均对该目录做逐文件内容哈希。报告写入 `reports/P1`，状态和摘要为 `STATUS_P1` 与 `DIGEST20_P1.txt`。

P1 判读用 X1 比较 DQX 与 M，用 X2 比较 DQX 与 MX，I 单独报告 MX 与 M。三者沿用 Q1 的约束及身份簇区间。复现核对比较配对单元中六个基准方法的全部数值列，超过 1e-12 或缺失配对时将决定写为“复现核对不一致，先核查”。Mcam 指标增加 MX、DQX，特征替换归因仍使用四列的 M、DQ 门控。

判读按逐查询→混合→组聚合，身份簇重抽 4000 次、种子 7。三个训练种子分别计算未舍入判据和区间；三种子均值只作描述。可评估折少于八折时记不可评估，并按不成立处理。曲线只使用 cells，冒烟只检查产物格式，不产生判据、路线或下一阶段启动文件。

Q2 的 Lmax 取全部 50 个二维网格点及原点的最大代价，包括被支配点；两信号的较小 Lmax 确定 21 点共同范围。包络仅由非支配点插值，末点之后取最大增益，不外推；共同最大代价小于 0.05 时使用原小代价回退。逐折使用各折自己的点与范围。

相机归因按种子、Mcam 混合及门控分别输出八种配置。每折先平均仅红外行，再对可评估折简单平均；双相机身份少于三个的折不汇总。替换均值来自同一拟合的 A 组，图库级上下文每张图库计一次。读法与三条件使用补充说明 1 的未舍入阈值；原门控读法参与三条件，DQ 读法只报告。`cam_attribution.csv` 保存逐折配置，`cam_support.csv` 保存每个种子、混合的条件；摘要按种子报告两种混合是否同时满足，保留“只描述，不作方法结论”的口径。无可评估折写“开发集不可识别”。

`interventions.apply_episode` 只接受可用性、身份、链接、可选相机及显式 RNG。按身份升序取目标，每个目标事务式执行、配对转换并当场验证；失败整体撤销。全部目标结束后再报告条件是否仍成立，不再次撤销。回调可返回按全局项下标索引的 `(E,u)` 映射，或全量/仅红外行对齐数组。该模块不被评价脚本或驱动导入。

## 候选四学习关联 A0/A1

`--assoc_learn` 拟合 4a，`--assoc_jacc` 选择 4b。两项默认关闭。4a 使用 rk、rr、mu、snn、hub 五列配对特征，在与 κₐ 完全相同的 episode 正例训练行上标准化。L-BFGS-B 使用解析梯度，κ 在 [1,300]，θ 的正则系数为 0.01，maxiter=500，gtol=1e-8。非收敛时使用终值并保留状态。4b 复用 kr_gallery 和稀疏 min-sum，按训练多正样本对数似然选择 80 个网格点。与最大似然的差小于 1e-12 时，依次取较小 w、k1、κ′。稀疏 min-sum 与稠密版本在浮点舍入精度内对拍。

推理仅接收链接余弦、可用性与拟合参数。QE+A、QE+J 以及各自 R1/R2 使用原 src2N 门控。二维选择共用原选择图库、map_signal、select_2d、网格和回退规则，同一折的选择图库与评价图库使用同一组关联参数。曲线为 `QE+A@λ,η` 与 `QE+J@λ,η`。丢失分解直接接收权重矩阵，已加入两种原生方法。新增方法的 AUC 并列扰动及摘要重抽索引复用已有抽样结果，关联实现新增随机数为零。

`--dump_gate` 另写 `r20_<tag>_assoc.json`，逐 split/fold 保存 κₐ、4a 全部拟合返回值、4b 选定值与完整网格、特征计算及拟合耗时。已有方法的数值产物与起点提交 f948dfaf 对拍。运行记录中的源码哈希、时间和显式启用选项按实际执行记录。

`--assoc_diag_only` 至少需要启用一种关联。此入口沿用 episode 与 src2N 的设计，在拟合后直接遍历评价链接图库，并在构建检索选择图库之前结束该折。输出仅含 `assoc_items.npz`、`assoc_items_schema.json`，以及按 dump_gate 选项输出的门控与关联拟合 JSON。未开启变体的诊断列为 NaN，E=0 的 ll 为 NaN。schema 记录列名、类型、行数和脚本 SHA256。

A0 的 30 个单元使用 MIXES 的九种混合与原分配种子。RGBNT 单元沿用包装器，命令仅需开发特征与训练红外特征。判读先在每张图库的 E=1 行平均，再对分配种子、A 组五种混合及十个划分/折依次等权平均。报告同时保留全部仅红外行的正确、错误质量。只有 RGBT 三个种子均达到 Δu_A≥0.05 且正折至少七折，并且逐项 u_M、E 与 P0 在 1e-12 内一致，决定才为 proceed_A1。4b 达到同一门槛时单独报告，RGBNT 只报告。

A1 必须先通过 require_s0，且 A0 的 decision.code 为 proceed_A1、DIGEST20_A0.txt 中的提交等于 HEAD。驱动另要求 STATUS_A0=COMPLETE，避免失败或正在重跑的 A0 留下旧报告时启动。A0 与 A1 在启动、每单元结束和阶段结束时对 p0、p1 进行内容哈希快照核对，包括原先缺失目录的创建。

A1 的单元、相机混合与 P0 相同，冒烟使用两评价单元并只检查格式。Y1、Y3 共用冻结 Q1，Y2 使用 A 组 4a−4b 的 mAP 点估计及身份簇区间。RGBNT 不伤使用 Y1 的 rgbnt_nonharm。六种基准方法的复现核对复用 P1 的 reproduction_check。报告保存原生/R2 对比、三组前沿、操作点及 tie、全部新方法指标、迁移质量、Mcam、丢失分解与拟合汇总。

输出目录为 `a0`、`a1`、`a1_smoke`，判读目录为 `reports/A0`、`reports/A1`、`reports/A1_smoke`。状态与摘要为 STATUS_A0/A1、DIGEST20_A0/A1.txt，冒烟预算为 checks/A1_smoke_estimate.json。

```bash
env STAGE=PRE R20_PAR=1 bash IRRA-main/tools/p4/r20/p4_r20.sh
env STAGE=S0 R20_PAR=1 bash IRRA-main/tools/p4/r20/p4_r20.sh
env STAGE=A0 R20_PAR=15 bash IRRA-main/tools/p4/r20/p4_r20.sh
env STAGE=A1 R20_SMOKE=1 R20_PAR=1 bash IRRA-main/tools/p4/r20/p4_r20.sh
env STAGE=A1 R20_PAR=15 bash IRRA-main/tools/p4/r20/p4_r20.sh
```

上述命令供服务器启动时使用。未在服务器运行。
