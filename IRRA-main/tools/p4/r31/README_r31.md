# R31 方法冻结与 CPU 测试

路线为 fallback_A，method_changed 为 false。沿用 QE-DBA 前端、src2N 来源门控、train_lda 训练身份映射。所有选择沿用开发集规则，测试结果仅用于报告。B1 不在本轮范围内。历史 R20 没有测试调用。

## 操作顺序

在仓库根目录逐条启动。每次等前一阶段结束后再继续。后台返回仅表示已启动，可重复使用最后一行查看状态。脚本从自身位置定位仓库。默认 conda 环境 rgbt5090，输出根目录 /root/autodl-tmp/p4_r31_out。

```bash
env STAGE=PRE R31_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r31/p4_r31.sh
env STAGE=FZ R31_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r31/p4_r31.sh
env STAGE=T0 R31_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r31/p4_r31.sh
env STAGE=T1 R31_MIN_FREE_GB=10 R31_SMOKE=1 R31_PAR=1 R31_DETACH=1 bash IRRA-main/tools/p4/r31/p4_r31.sh
env STAGE=T2 R31_MIN_FREE_GB=10 R31_SMOKE=1 R31_PAR=1 R31_DETACH=1 bash IRRA-main/tools/p4/r31/p4_r31.sh
env STAGE=T1 R31_MIN_FREE_GB=10 R31_DETACH=1 bash IRRA-main/tools/p4/r31/p4_r31.sh
env STAGE=T1b R31_MIN_FREE_GB=10 R31_DETACH=1 bash IRRA-main/tools/p4/r31/p4_r31.sh
env STAGE=T2 R31_MIN_FREE_GB=10 R31_DETACH=1 bash IRRA-main/tools/p4/r31/p4_r31.sh
env STAGE=J R31_MIN_FREE_GB=10 R31_PAR=1 R31_DETACH=1 bash IRRA-main/tools/p4/r31/p4_r31.sh
env STAGE=STATUS bash IRRA-main/tools/p4/r31/p4_r31.sh
```

- PRE 核对输入、封存清单和磁盘，结果在 PRE.json。旧目录只读。测试档案只按字节取 SHA256。估算用可用历史单元的耗时和体积均值乘单元数，耗时再除以并行度。T1b 暂用 T1 代理。没有依据的值为 null，统计、哈希、日志、保留旧目录等有额外开销。
- FZ 重新核对 PRE 计划，写 freeze.json 和 freeze.lock.json，打印摘要。方法文件、固定参数、输入、命令和提交号一次登记。每次启动另在 manifests 下登记外围文件摘要。修复外围文件后仍使用冻结命令。禁止删除冻结文件重选方法。
- T0 先在 CPU 比较三对末轮参数，排除融合模块。第一次解析封存档案前写 .sealed_opened。T0.json 列出各键的身份核对或最小余弦和最大绝对差。前提成立且核对失败才排除 DCAlign-F 与 ViT-L。前提不成立只记录原因。
- T1 冒烟只跑 RGBT MLM1 s101 f7001。正式运行至多 72 个单元。MLM2 使用原主评估的选择，其余在开发集内选择。RGBNT 使用 R18 相机和 R19 的 Mcam1、Mcam2。只对 DCAlign-F 开启完整项融合。逐格差异写 T1.json 的 REGRESSION_FAIL，失败编码器保留标记。
- T1b 对 MLM1 两个数据集分别运行 L1、L2 和曲线，共 54 个单元。以 T1 的 MLM1 为 L0。L1 直接归一化红外特征，L2 先减训练均值。曲线使用原 λ 和 γ 网格，额外保留逐查询记录供区间计算。
- T2 冒烟仅执行 12 个历史重建核对单元。正式运行按 replay.DEPS 串行推进阶段，阶段内可并行。T2_progress.json 记录各阶段的进度、差异和读出文件。缺少参照或核对失败时该阶段及其下游停止，独立阶段继续。PARTIAL 表示有缺项，返回非零。J 允许读出已完成的部分，保留失败状态。
- J 生成 J.json、DIGEST31_A.txt、DIGEST31_B.txt 和 EXACT31.jsonl。精确记录沿用 R18J 前缀和 src、set、seed、key、v 字段。三种子均值用十进制半入法保留两位，标准差使用样本口径。每个身份簇配对区间按种子 7 重抽 4000 次，跨训练种子先对齐查询并平均。V9 仅作描述。前沿以 A 组相对 QE-DBA 的 R10 损失非负部分为代价，mAP 改变量为收益。
- STATUS 只读状态与进程号。每阶段状态在 STATUS_阶段名，冒烟另加 _smoke。异常退出后应先核查进程和锁的归属。日志位于 logs 及单元目录的 driver.log。

## 历史依赖

R15 的 constrained、dmap 和子图库读出之后，R17 复核归档与逐查询对齐，运行常数对照和 R17X 的 R5 组成统计。R18 重建去重子集，运行全量、去重、跨相机和精确读出。R19 S0 对照 R17 与 R18，S1、S2、S4 保留各自方法列表。S2 还包含相机切片、嵌套分配和每身份上限。R22 S0 对照 R19 S1，S1 提供供体对照。X1 使用 R22、R17、R18 的逐查询结果。R25 读取 R17、R18 和 R19 S1，R26 对照 R25。

R19 S4、R23 T2 原始输入分别是 MLM1 和 DCAlign-S1，无对应的 MLM2 原始单元。重建核对使用原编码器，替换后 R23 T2 的九条评估命令与 R19 S4 的 RGBT 完全一致，逐条检查并共用 S4 单元。原 R23 读出程序仍单独运行，以重跑的 R22 S1 为参照。历史固定选择在重跑中统一指向 R19 S4 的对应选择。沿用历史原脚本和输出格式。replay 子目录中两份 R15 启动脚本仅供追溯，内含历史训练和关机操作，切勿执行。

## 资源与续跑

仅 CPU，BLAS 和每个评估进程单线程。R31_PAR 可显式指定正整数。缺省取 CPU 核数减一与可用内存扣除 6 GiB 后可容纳单元数的较小值，最少 1、最高 15。每单元预留至少 3 GiB，冒烟后取实测最大 RSS 的 1.5 倍与 3 GiB 的较大值。R31_MIN_FREE_GB 默认为 10 GiB。冒烟估计按单元平均实测秒数乘正式单元数再除并行度，Linux 使用 wait4 记录子进程峰值 RSS。

阶段互斥。复用前核对方法、冻结摘要、输入内容、命令及单元产物摘要。失配目录移入 _stale。冒烟和正式运行共享相同评估单元，状态分别记录。T2 统计使用隔离输出树，重建核对目录为 rebuild，MLM1 重跑目录为 T2。使用本机测试环境时，可指定 P4_ROOT、SKIP_CONDA=1 与 PYTHON。
