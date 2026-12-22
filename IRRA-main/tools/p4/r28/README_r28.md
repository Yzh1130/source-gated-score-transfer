# 第二十八轮 Stage 1b

B1 单独训练红外关联器。检索端保留原 MLM1 编码器。只使用缩减训练身份和开发集，所有新入口均须显式调用。

## 运行

在仓库根目录执行。默认使用 rgbt5090 环境，输出根目录为 /root/autodl-tmp/p4_r28_out。预留至少 10 GiB，建议结合实际可用量与冒烟记录调整。以下先运行冒烟，再运行正式阶段。后台命令返回只表示已启动，必须通过 STATUS 等到对应阶段 COMPLETE 后再启动下一阶段。STOPPED 时查看根目录摘要与单元 driver.log。

```bash
env STAGE=PRE R28_PAR=1 R28_GPU_PAR=1 R28_MIN_FREE_GB=10 R28_SMOKE=1 R28_DETACH=0 bash IRRA-main/tools/p4/r28/p4_r28.sh
env STAGE=S0 R28_PAR=1 R28_GPU_PAR=1 R28_MIN_FREE_GB=10 R28_SMOKE=1 R28_DETACH=0 bash IRRA-main/tools/p4/r28/p4_r28.sh
env STAGE=T R28_PAR=1 R28_GPU_PAR=1 R28_MIN_FREE_GB=10 R28_SMOKE=1 R28_DETACH=0 bash IRRA-main/tools/p4/r28/p4_r28.sh
env STAGE=X R28_PAR=1 R28_GPU_PAR=1 R28_MIN_FREE_GB=10 R28_SMOKE=1 R28_DETACH=0 bash IRRA-main/tools/p4/r28/p4_r28.sh
env STAGE=E R28_PAR=1 R28_GPU_PAR=1 R28_MIN_FREE_GB=10 R28_SMOKE=1 R28_DETACH=0 bash IRRA-main/tools/p4/r28/p4_r28.sh
env STAGE=J R28_PAR=1 R28_GPU_PAR=1 R28_MIN_FREE_GB=10 R28_SMOKE=1 R28_DETACH=0 bash IRRA-main/tools/p4/r28/p4_r28.sh
env STAGE=PRE R28_PAR=1 R28_GPU_PAR=1 R28_MIN_FREE_GB=10 R28_SMOKE=0 R28_DETACH=0 bash IRRA-main/tools/p4/r28/p4_r28.sh
env STAGE=S0 R28_PAR=1 R28_GPU_PAR=1 R28_MIN_FREE_GB=10 R28_SMOKE=0 R28_DETACH=0 bash IRRA-main/tools/p4/r28/p4_r28.sh
env STAGE=T R28_PAR=1 R28_GPU_PAR=1 R28_MIN_FREE_GB=10 R28_SMOKE=0 R28_DETACH=1 bash IRRA-main/tools/p4/r28/p4_r28.sh
env STAGE=STATUS bash IRRA-main/tools/p4/r28/p4_r28.sh
env STAGE=X R28_PAR=1 R28_GPU_PAR=1 R28_MIN_FREE_GB=10 R28_SMOKE=0 R28_DETACH=1 bash IRRA-main/tools/p4/r28/p4_r28.sh
env STAGE=STATUS bash IRRA-main/tools/p4/r28/p4_r28.sh
env STAGE=E R28_PAR=2 R28_GPU_PAR=1 R28_MIN_FREE_GB=10 R28_SMOKE=0 R28_DETACH=1 bash IRRA-main/tools/p4/r28/p4_r28.sh
env STAGE=STATUS bash IRRA-main/tools/p4/r28/p4_r28.sh
env STAGE=J R28_PAR=1 R28_GPU_PAR=1 R28_MIN_FREE_GB=10 R28_SMOKE=0 R28_DETACH=0 bash IRRA-main/tools/p4/r28/p4_r28.sh
env STAGE=STATUS bash IRRA-main/tools/p4/r28/p4_r28.sh
```

R28_PAR 控制 E 的并发，子进程使用单线程 BLAS、OMP、MKL。T 默认串行，确认两进程显存与主机内存有余量后可将 R28_GPU_PAR 设为 2。X 按数据集串行。重复运行会校验签名和输出，失配的旧单元进入 _stale。保护 R15、R17、R18、R19、R20、R22、R23、R25、R26、R27 的输出。仅记录受限文件的大小和修改时间，不打开其中的测试档案。

## 阶段与结果

- PRE 在 checks/pre.json 登记输入、环境、提交与可用磁盘。默认使用 /root/.cache/clip/ViT-B-16.pt。RGBT_ROOT_DIR 可指定 RGBT 数据父目录，RGBNT201 使用 IRRA-main/datasets/TextReID。原训练运行目录按 S3 的数据集、种子和名称唯一定位。
- S0 对两个数据集分别比较 R27 与 R28 的最小单元，另在 RGBT s101 split2026 比较 R27 F 中的共同方法。逐查询只比较记录，脚本哈希各自保留。结果在 s0 下。
- T 依赖 PRE。t 下按数据集、配方和种子分目录。只从 train_ir 对应的 T 目录读取训练图。按身份留出 10%，每 10 轮与初始留出 mAP 比较，下降即记 collapsed，进程正常退出且不存权重。任一崩溃排除整套配方。run_record.json 中的 mAP 是比例。正常结束只保存末轮可训练参数、BN 推理缓冲区和配置。
- R1 对全部视觉块的 q、k、v 和输出投影加入秩 16 的低秩分支，使用 CLS 和 BNNeck。R2 解冻末四块、ln_post 及视觉投影，将 24 行 patch 划成四条，GeM 后分别降维至 256，拼接为 1024 维。两者均用 16×4 采样，标签平滑交叉熵加批内最难三元组，60 轮固定训练。
- X 依赖 T。先执行两份 s101 的 X0。在原配置规定的批次上重放归一化后的退化，再抽样比较每状态 64 项。余弦低于 0.999 即停止。x0 下保存最差五项和分状态最小值。通过后在 x 下写各合格单元的 b1.npz。各状态与训练特征均以未归一化的 float32 保存。身份、来源哈希与顺序摘要用于配对核验。
- E 依赖 S0 和 X。e 下有 30 个评价单元，每单元顺序执行 L0 和合格配方的 L4，各含 eval 与 a0。L4 对有独立红外特征的状态使用对应行，其他有红外的状态回退到 clean。ir_missing 仍屏蔽红外。训练特征使用收缩 0.5 的原 WCCN，按新链接空间重拟合门控。方法名追加 -L4。
- J 依赖 E。reports/S1B 下的 s1b_report.json 保留完整数值与逐折记录，summary.md 和 DIGEST28_S1B.txt 列出规则、选择、训练轨迹与两套配方的开发指标。只按 RGBT-PEDES 三种子的 A 组平均 Δu 选配方，平局取 R1。三种子逐个检查关联、曲线、常数与红外前端对照、组内损失以及 RGBNT201 约束。比较使用原精度。
- 冒烟目录和状态均带 _smoke 后缀，依赖独立。T 仅训练 RGBT s101 的两套配方各一轮。X 运行两份 X0，按 R1、R2 顺序导出首个可用的冒烟模型。E 两数据集各跑一个最小单元，只有 RGBT 有冒烟 B1。无可用模型时只跑 L0。J 冒烟只检查数据可读性，输出 schema.json，不作方法选择。各阶段资源记录见 checks_smoke。
