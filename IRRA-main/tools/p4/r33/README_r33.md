# R33 · 从 R31 输出提取论文表格和案例

在 R31 正式阶段全部完成后使用。可与 R32 同时运行。只在独立工作树启动，使用 Python 3.10 和 rgbt5090 环境。入口从自身位置定位仓库。进程只用 CPU，nice 至少为 10，BLAS 单线程，不写字节码，不启动训练或测试评估。

## 启动

首次在服务器建立独立工作树。核对 HEAD 后逐行执行，PRE 成功再运行 X。再次运行时从 cd 开始。磁盘下限示例为 10 GiB，可用 R33_MIN_FREE_GB 调整。

```bash
git -C /root/autodl-tmp/IRRA-p4 -c http.version=HTTP/1.1 fetch origin refs/heads/p4/r33-extract:refs/remotes/origin/p4/r33-extract
git -C /root/autodl-tmp/IRRA-p4 worktree add --detach /root/autodl-tmp/IRRA-p4-r33 origin/p4/r33-extract
cd /root/autodl-tmp/IRRA-p4-r33
git rev-parse HEAD
env STAGE=PRE R33_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r33/p4_r33.sh
env STAGE=X R33_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r33/p4_r33.sh
env STAGE=J R33_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r33/p4_r33.sh
env STAGE=STATUS R33_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r33/p4_r33.sh
```

## 输出与复用

- PRE 只向终端打印。它核对 STATUS_PRE、FZ、T0、T1、T1b、T2、J 对应的正式状态均为 COMPLETE，检查可用的 T2 进度记录和非空 DIGEST31_A.txt。R31 驱动仍在运行、正式阶段未完成、内存或磁盘不足都会阻止启动。清单列出实际输入路径、字节数与 SHA256，缺失的候选文件为 null。依赖标注清单解析的路径由 PRE 现场确定。
- X 按 X1 至 X8 顺序执行，写入 /root/autodl-tmp/p4_r33_out。X.json 记录各项状态。每项目录保留 result.json 和 manifest.json。输入、代码与结果摘要都一致才复用，失效目录移到 _stale。历史核对失败标 REBUILD_FAIL 并打印差异，普通故障标 FAILED，继续下一项。先看 STATUS 再引用结果。
- J 写出同一根目录下的 DIGEST33.txt 和 EXACT33.jsonl。摘要按项标来源，超过 300 行则拒绝发布。明细每行由 R18J 空格和含 src、set、seed、key、v 的 JSON 对象组成。原值与 Decimal ROUND_HALF_UP 两位均值并存。无定义值为 null。X.json 和各项 manifest 可用于追溯。
- STATUS 只读，打印各项状态。未启动时为 IDLE。X6 缺失的种子单独注明未找到，全部缺失时整项显示未找到。
- 仅使用 R33 的 .stage.lock。以 cgroup v1 或 v2 有限上限减当前用量，取可见层级中最小余量。没有有限上限时拒绝估算。X 每项与 J 要求至少 12 GiB，每分钟复查，最多等待两小时。前序输出目录只读，禁止 R30 封存区、B1、R32 输出和重定向路径。所有输出均限定在 p4_r33_out。

## 数据口径

训练种子为 101、102、103，拟合种子为 7001、7002、7003，分配种子为 7031 至 7035。历史常数对照在 p4_r17_out/const、p4_r18_out/const 和 p4_r18_out/subset/const。MLM1 的相对目录相同，上级为 p4_r31_out/T2。T1、T1b 的 MLM1 单元分别在 p4_r31_out/T1/mlm1 和 p4_r31_out/T1b/curve 下。paths.py 列出各项读取的文件。

| 项 | 统计和核对 |
| --- | --- |
| X1 | 对所有已保存的前一名和前十名记录合并可用性证据，未知项单列。分母只含确定有同身份仅红外项的对。按身份簇重采样 4000 次，随机种子 7。输出两组的三个方法、配对差区间、变化次数和均值。share 为两个增幅的比值，分母为零时留空。 |
| X2 | 只从开发档案和 train_ir 重建 B4、B5 所需参数，先核对历史 s101 f7001，再逐单元核对 MLM1。下节说明核对范围。 |
| X3 | 对六个历史或 T2 来源的 diag_cells.csv 逐单元计算 r_src、wrong_src，先按种子汇总，再跨种子汇总。无来源时保留未定义值。 |
| X4 | 用 s101 f7001 a7031 的既有排序判定 M4 的两类和 M4id 的一类。按保存的查询编号升序取前三条，第一条为主例。另给测试内下标。由 R19 的 data_rgbt.json 解析并核对标注摘要、身份及顺序，仅列出图像相对路径。 |
| X5 | T1 的选择按拟合种子升序列出。T1 仅 RGBNT201 使用单类保护。T2 全量合计 constrained、const、xcam，去重合计前两者。 |
| X6 | 从 R19 S3 的 health.json 提取训练统计。缺失时检查训练目录中的 run_record.json 和 train_log.txt，记录检索范围。 |
| X7 | 抄录 R17X，检查 R18 是否同时保存了组成和风险比。需要补算时只对 RGBNT201 已保存的常数对照记录执行 r17x_readout，历史范围核对为 92.4% 至 94.2%。 |
| X8 | 从单元 cells.csv 提取五种混合、三条强度曲线与两个工作点，按混合、拟合种子、分配种子等权平均。用 DIGEST31_A、B 中可对应的两位差值核对，允许半个末位单位。由两个两位绝对值相减时允许一个末位单位。 |

## X2 的边界

开发集重拟合所得，与 R31 所用参数的一致性依据见报告。输出不代表测试结果。

refit.py 校验 transfer/r31_eval.py 的 SHA256，再抽取初始化和开发折拟合语句，保留原行号供 run_frozen 识别单类事件。开发查询和图库全部进入第 0 折。沿用 T1 的种子、v3 网格、constrained 选择、bstar、train_lda、r_max 及常数和强度网格。无测试输入，不执行测试循环、跨相机独立拟合或历史缩减评估。门控输入依次为标准化的 f1F、Delta、两个上下文分量，前两项取 mu_x 和 sd_x 的第 0、5 列。

历史主门控截距和第一系数须分别为 -1.2734、0.8807。随后核对 MLM1 各单元的 selection 全表、输入摘要、运行设置、WCCN 对应统计、r17log 选择和温度、可用的共享标准化量、开发 episode 记录、控制台参数以及 RGBNT201 单类事件。跨相机特有的系数与温度不用于核对主门控。各单元 matched 给出实际通过的字段，差异阻止发布整项。

## 原始脚本

vendor 内四个脚本逐字节保留。前三个来源于本机公开副本 source-gated-score-transfer/standalone，最后一个来自过程档案。统一使用本轮入口。ir10 和 r18_diag_read 只提取所需函数，避免执行顶层命令。b8_recompute2 仅供查阅，整个流程不调用它。

| 文件 | 来源 | SHA256 |
| --- | --- | --- |
| ir10.py | standalone/ir10.py | 8b061f096153cc9fa41767b4482bdb107b1021184b7768780db646c2546f4931 |
| b8_recompute2.py | standalone/b8_recompute2.py | e0c5b79bcd2bfcad4c285bc9dc0fae86dabff483d494b8a3c83cf566c434535c |
| r17x_readout.py | standalone/r17x_readout.py | 421cae2bcd9303470dba01cfa9f9cbfe3972fc0c4271b14c9a693397a38f5132 |
| r18_diag_read.py | 2过程文档/p4_archive/20261030/r18_diag_read.py | 0905b60a68caa481accbc6553cdf47ba027c10358381e9849e140ab491bbc413 |
