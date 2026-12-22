# R32  补充基线与分析

仅使用 MLM1 和 CPU。待 R31 结束，确认服务器工作区干净后逐行执行。每个后台阶段启动后反复用末行查询，等对应状态 COMPLETE 再继续。冒烟状态名为 E_smoke。驱动启动时检查 R31 进程，所有旧输出只读。

```bash
cd /root/autodl-tmp/IRRA-p4
git status --short
git -c http.version=HTTP/1.1 fetch origin refs/heads/p4/r32-baselines:refs/remotes/origin/p4/r32-baselines
git switch p4/r32-baselines
git rev-parse HEAD
env STAGE=PRE R32_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r32/p4_r32.sh
env STAGE=S0 R32_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r32/p4_r32.sh
env STAGE=E R32_SMOKE=1 R32_PAR=1 R32_DETACH=1 R32_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r32/p4_r32.sh
env STAGE=E R32_DETACH=1 R32_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r32/p4_r32.sh
env STAGE=TM R32_DETACH=1 R32_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r32/p4_r32.sh
env STAGE=J R32_DETACH=1 R32_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r32/p4_r32.sh
env STAGE=STATUS R32_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r32/p4_r32.sh
```

## 阶段与输出

默认环境 rgbt5090。输出根目录 /root/autodl-tmp/p4_r32_out。每阶段写同名 JSON、STATUS_阶段名、manifests 和 logs。STATUS 只读。阶段互斥，单元复用前检查命令、代码摘要、输入及产物。失配文件移入 _stale。旧轮目录只作输入。守卫核对原路径和最终目标，禁止封存目录和 B1。

- PRE 核对输入和散列。按数据集读取 R31 T1 可用单元的时间与体积，以均值乘单元数估算，时间再除以并行数。缺记录时留空。用本机合成距离计算测得的每个三元组时间、实际开发与测试形状、网格及混合数，估计全量桥接开销。该数据集最大估算单元加历史均时超过 1800 秒时，该数据集统一改用最近 200 个桥接点并保留直接边。实际分支见 PRE.json 的 bridge_limit，0 表示全量。估算未计入全部新增方法和进程开销。
- S0 使用同一份经摘要核对的 MLM1 测试档案临时副本，避开 R31 对正式路径的冻结命令限制。两版按精简参数执行，排除目录和时间字段比对，临时副本自动清理。有历史主表时另核对共有格。
- E 两个数据集各九单元。冒烟使用 RGBT s101 f7001，正式运行复用。每进程 BLAS 单线程。默认并发按主机可用资源与 cgroup v1 或 v2 配额较小者计算，保留一核和 6 GiB，每单元预留 max(3 GiB, 1.5 倍冒烟峰值 RSS)，最高 15。可指定 R32_PAR。最低磁盘保留默认 10 GiB。
- TM 用 default_rng(7) 产生 512 维合成特征，100 条查询，半数图库项仅红外。每步骤预热一次、重复五次取中位数，另用 tracemalloc 测一次调用的新增分配峰值。参照 R17 和可核实的 v4 补充材料 B.14。未找到 v5。排除加载、编码器、离线拟合与排序。投影单列，关联含相关矩阵和 softmax，门控按块重新计算所需的全量邻居统计，迁移使用已准备的权重。分项有重复计算，不宜直接相加。全量关联只到一万项。十万项用块计算截断与前端。合成 WCCN 和逻辑回归在计时外拟合，关联温度系数 20，前端含 B★、DBA、QE、模拟校准，使用 kd=3、kq=5、β=0.3、α=3。仅描述规模耗时。
- J 的 reports 下按数据集保存原始选择、逐种子结果、样本标准差及区间。DIGEST32.txt 标出来源，EXACT32.jsonl 沿用 R18J。配对按查询先平均拟合与分配，再等权平均混合，按身份簇重抽 4000 次，种子 7。BD 子群仅平均该查询满足掩码的单元，无观测时排除，跨种子取可用均值。完整项和仅 RGB 项的逐位一致性及掩码在 perq_ext.pkl 的 meta.bd 中。

## 固定口径

正文表 2 预定 QE+GP-same、QE+GSRW、MBSOS-cal。补充材料列 GP-same、GSRW、GSRWir、MBSOS、MBSOSir-cal。所有选择只用五种开发图库，沿用 constrained、B★ 并列规则和 v3 网格。每种图库 ΔR1 至少 −0.5 时按平均 ΔmAP 最大选择。全部不可行时最大化最差 ΔR1，并列取先出现者。

QE+GP-same 重选原 γ。GSRW 只做推理，K 为 50、75、100，λ 为 0、0.3、0.5、0.7、0.9、0.95，τ 为 0.05、0.1、0.2。写回 2 加扩散分数，尾部原值保留。记录 λ 为零的次数。

MBSOS 用 float32 和 32 条查询一块，λ 为 0.1、0.3、0.5、0.7、0.9、0.95、1。联合空间向量在单位球面上，欧氏距离满足三角不等式。跨可用性边不缩放，只有 λ 小于 1 且同可用性的边可能缩短路径。λ 为 1 时联合空间 MBSOS 与直接距离排序相同，数值并列受浮点精度影响。原始分数与 DB 对照。两个校准版本对每个 λ 在开发集按 B★ 的三种可用性、相同身份配对和 fit_affine 拟合后选择。ir 版本沿用历史 ir_affinity。截断仅改变关联 softmax 支持集，保留门控和拟合值。
