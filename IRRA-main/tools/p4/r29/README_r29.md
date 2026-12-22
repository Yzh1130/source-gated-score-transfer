# R29 Stage 1a 开发集实验

仅使用训练子集和身份隔离的开发集。使用 Python 3.10 和已有 rgbt5090 环境，在 IRRA-p4 仓库根目录启动。输出根目录为 /root/autodl-tmp/p4_r29_out。RGBT_ROOT_DIR 默认指向 /root/autodl-tmp/IRRA-p4/IRRA-main/datasets/TextReID。权重应事先放在 /root/.cache/clip。官方源码应位于 /root/autodl-tmp/third_party/RGBT-PEDE，提交为 1ca105f668fb71352d888a6c1f37e0b382461d0d。

## 启动顺序

逐行运行，等待每个阶段结束。加 R29_DETACH=1 可后台启动，用 STATUS 查看对应 PID 和状态，日志在 logs。R29_MIN_FREE_GB 控制启动及各单元开始前的剩余空间下限。CPU 计算子进程使用单线程 BLAS。R29_PAR 只影响正式 E 的并发量，按冒烟内存和可用内存调整。TL、TD、XL、XD 共用 GPU 锁，不能同时运行。

```bash
env STAGE=PRE R29_PAR=1 R29_MIN_FREE_GB=40 bash IRRA-main/tools/p4/r29/p4_r29.sh
env STAGE=H R29_PAR=1 R29_MIN_FREE_GB=40 bash IRRA-main/tools/p4/r29/p4_r29.sh
env STAGE=S0 R29_PAR=1 R29_MIN_FREE_GB=40 bash IRRA-main/tools/p4/r29/p4_r29.sh
env STAGE=TL R29_SMOKE=1 bash IRRA-main/tools/p4/r29/p4_r29.sh
env STAGE=XL R29_SMOKE=1 bash IRRA-main/tools/p4/r29/p4_r29.sh
env STAGE=TD R29_SMOKE=1 bash IRRA-main/tools/p4/r29/p4_r29.sh
env STAGE=XD R29_SMOKE=1 bash IRRA-main/tools/p4/r29/p4_r29.sh
env STAGE=S0 R29_SMOKE=1 bash IRRA-main/tools/p4/r29/p4_r29.sh
env STAGE=E R29_SMOKE=1 bash IRRA-main/tools/p4/r29/p4_r29.sh
env STAGE=TL R29_DETACH=1 R29_MIN_FREE_GB=40 bash IRRA-main/tools/p4/r29/p4_r29.sh
env STAGE=XL R29_MIN_FREE_GB=40 bash IRRA-main/tools/p4/r29/p4_r29.sh
env STAGE=TD R29_MIN_FREE_GB=40 bash IRRA-main/tools/p4/r29/p4_r29.sh
env STAGE=XD R29_MIN_FREE_GB=40 bash IRRA-main/tools/p4/r29/p4_r29.sh
env STAGE=G bash IRRA-main/tools/p4/r29/p4_r29.sh
env STAGE=E R29_PAR=2 R29_DETACH=1 bash IRRA-main/tools/p4/r29/p4_r29.sh
env STAGE=J bash IRRA-main/tools/p4/r29/p4_r29.sh
env STAGE=STATUS bash IRRA-main/tools/p4/r29/p4_r29.sh
```

PRE 只读检查输入，记录工具版本、两个仓库提交、GPU、磁盘、文件大小及 SHA-256 到 checks/pre.json。H 以小型随机骨干执行官方模型训练和推理方法，核对同名方法遮蔽、两种模式下的模块输出，结果见 hook/result.json。S0 对两个数据集的 s101 冒烟单元核对原版与默认路径，同时核对六份 MLM1 运行配置。S0 正式和冒烟模式检查相同，记录分开保存。

|阶段|依赖|输出|
|---|---|---|
|TL、TD|PRE|train 下的末轮 last.pth、configs.yaml、训练记录|
|XL、XD|分别需要 TL、TD|exports 下的开发集与 train_ir 档案，sealed 下按编码器、数据集和种子命名的哈希记录|
|G|XL、XD|reports/G/gates.json|
|E|S0 与对应导出|e 下的迁移结果和逐查询记录|
|J|G、完整 E|reports/S1A/summary.md、contrasts.json 和根目录 DIGEST29_S1A.txt|

冒烟数据位于 smoke 子目录。TL 和 TD 冒烟各取 rgbt s101 一轮。XL、XD 和 E 冒烟沿用该种子。TL 只有冒烟遇到 CUDA 显存不足才在全新进程对未冻结块启用梯度检查点，第二次失败即停止。正式 TL 自动读取成功冒烟的训练记录。批大小始终为 64。用 training.json 中的秒数、峰值显存和 60 轮估算核对资源。重复启动按 manifest、完成标记和输出哈希复用，失配单元移到 _stale。保护历史输出时对测试路径只查文件元数据。

## 固定配方与输出

ViT-L/14 沿用 R19 MLM1，单计 MLM，输入 378×126，步长 14，保留类别向量后将位置网格从 16×16 双线性插值到 27×9。冻结视觉输入、前 12 块及文本输入、前 6 块。其余骨干参数初始学习率 0.000005，其他组逐项沿用原 solver。两数据集各跑 101、102、103 三个种子，取第 60 轮。开发集取 feats/dev.npz，指标读 export/metrics.tsv。

DCAlign-F 严格加载相同种子的 R23 DCAlign-S1 第 60 轮参数。第二阶段使用 ga，损失为 0.1 SDM + UIB + BIA。冻结原模型，训练 fusion_module，学习率使用官方 fuse_lr 0.0001。没有独立的第二阶段轮数，取 10 轮末轮。出现非有限损失记录 nonfinite.json，停止该种子且不导出、封存或替代，在 G 标记不进主表。原加法导出只用于取得模态特征和核验顺序。融合模块逐词元独立，在 dev.npz 的五种双模态状态附加 f_fused。以 clean/f_fused 重算完整图库指标，读 exports 对应目录下的 metrics.tsv。两种编码器都用开发集核验 train_ir.npz 的红外特征。

仅评估一条路线可设置 R29_ENCODER=vitl 或 R29_ENCODER=dcalignf 启动 E。单路线状态为 PARTIAL，随后不带该变量运行 E 可复用已完成单元。正式 E 沿用 R27 F 的混合、划分和方法，移除 --b2a 和 --frontend_grid_s0。仅 DCAlign-F 添加 --fused_complete。完整项读取当前状态的融合向量并 L2 归一化，缺键即停止。单模态及红外关联映射不变。

ViT-L/14 在各自数据集的三个种子 clean R1 均值达到 MLM1 同口径均值加 1.00 才进主表，否则只进补充材料。DCAlign-F 均值低于 DCAlign-S1 均值减 1.00 或任一种子损失非有限时不进主表。比较使用未舍入值。E 只报告 A、B 组上 QE+M、QE+Const 和 QE-DBA-IR 相对 QE-DBA 的 ΔmAP 和 ΔR10。每种混合内按查询合并跨种子和划分的重复观测，再按混合等权平均。按原始身份联合重抽样 4000 次，给出 95% 区间。

封存记录只含末轮检查点与配置的路径、大小和 SHA-256。方法冻结前不导出测试特征。
