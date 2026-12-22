# 第二十七轮 Stage 0

只使用开发档案和缩减训练集的红外图像及特征。特征编码器保持冻结。所有新计算默认关闭。分支中的十个新增文件与历史入口分开，运行器只写入 `/root/autodl-tmp/p4_r27_out`。先在仓库根目录执行命令。脚本默认激活 `rgbt5090` 并将 BLAS、OMP、MKL 各设为单线程。

## 运行次序

```bash
env STAGE=PRE R27_PAR=1 R27_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r27/p4_r27.sh
env STAGE=S0 R27_PAR=1 R27_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r27/p4_r27.sh
env STAGE=F R27_SMOKE=1 R27_PAR=1 R27_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r27/p4_r27.sh
env STAGE=L R27_SMOKE=1 R27_PAR=1 R27_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r27/p4_r27.sh
env STAGE=F R27_DETACH=1 R27_PAR=1 R27_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r27/p4_r27.sh
env STAGE=L R27_DETACH=1 R27_PAR=1 R27_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r27/p4_r27.sh
env STAGE=D R27_SMOKE=1 R27_PAR=1 R27_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r27/p4_r27.sh
env STAGE=D R27_DETACH=1 R27_PAR=1 R27_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r27/p4_r27.sh
env STAGE=DL R27_SMOKE=1 R27_PAR=1 R27_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r27/p4_r27.sh
env STAGE=DL R27_DETACH=1 R27_PAR=1 R27_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r27/p4_r27.sh
env STAGE=J R27_PAR=1 R27_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r27/p4_r27.sh
env STAGE=STATUS bash IRRA-main/tools/p4/r27/p4_r27.sh
```

后台命令只确认启动。通过 STATUS 查看 PID、状态、日志末 20 行和剩余空间。等依赖阶段显示 COMPLETE 后再启动下游。F、L 依赖 S0，DL 依赖正式 D。J 依赖正式 F、L，首次可省去 DL。DL 完成后重跑 J 会纳入两套 DINOv2 结果。PRE 只清点输入与环境，STATUS 只读，J 只汇总正式目录。

S0、F、L、D、DL 支持 `R27_SMOKE=1`，分别写入带 `_smoke` 的目录和独立状态文件。每个数据集只跑 s101，检索用 split 2026 两折、分配种子 2026、M4 和 M4id，RGBNT201 加 Mcam1。S0 对同一最小单元做四次回归。D 按数据集分别处理开发与训练列表。冒烟串行，耗时和单元峰值在 checks_smoke 下。正式 CPU 阶段按可用内存预留系统和驱动开销后再提高 R27_PAR。D 始终串行。Windows 无 wait4 时峰值记为空。

## 输入与保护

* MLM2 路径来自 R20 的 default_spec。S0 将 R20 与新入口的默认、显式 L0、附加诊断结果逐项比对，另检查 p4_r20_out/p0 的相同 cells 和 items。
* MLM1 路径来自 p4_r19_out/mlm1 的 feats、train_ir 和 eval。核对 S4 三个拟合种子 7001 至 7003 的 QE-DBA 与 QEir 选择，将文件纳入签名。S4 使用全开发身份，无法对应某一半折。每个开发拟合折沿用 P0 的 v3 网格和 constrained 规则独立选前端与常数 γ，隔离另一折身份。RGBNT201 使用 R18 同种子的 dev_cams 和原单类保护包装器。
* 每阶段保留 STATUS、DIGEST、logs 和单元清单。R15、R17、R18、R19、R20、R22、R23、R25、R26 的输出受快照保护。仅 R19 中超过 64 MiB 的文件按大小和纳秒修改时间比较。变化或禁用输入会停止派发。单元签名、完成标记和已存输出摘要均相符时复用，否则保存在 _stale 后重算。
* D 需要本地 facebook/dinov2-base 的 config.json 和 model.safetensors 或 pytorch_model.bin，默认目录为 /root/autodl-tmp/cache/dinov2-base。提取脚本离线运行。RGBT_ROOT_DIR 可指定含 RGBT-PEDES 的父目录，默认从 p4_preexp/configs/p4/base_clean.yaml 获取。RGBNT201 位于 IRRA-main/datasets/TextReID。只使用 T 目录。按锁定标注与身份划分重建开发图库，训练图库另核对 file_paths。仅当每行的身份和路径均相同时才共享推理，各来源单独写 NPZ 与 JSON。
* D 使用 fp16 前向，输入高 336、宽 112，双三次缩放加 ImageNet 归一化。具名支持位置插值时显式开启。校验 192 个 patch，转 fp32 后分别计算 CLS 和跳过寄存器的 GeM，输出单位向量。DL 核对来源哈希、特征哈希、权重一致性、条数、身份、下标与范数。

## 方法与输出

F、L、DL 每阶段有两数据集 × 三训练种子 × 五划分种子，共 30 个评价单元。正式单元含两折、三个分配种子。A 组为 M4、M6c、M1g、M4c60、M9，B 组为 M5e、M5f、M4id。M6b、M10 以及 RGBNT201 的 Mcam1、Mcam2 只报告。

* `--curves_s0` 对 QE+M 和 QE+EM 的整份权重乘 λ，常数曲线用 γ 乘关联矩阵。0 对应前端，步长 0.1，终点 1。常数选择仍用原 const_grid。
* `--b2a` 按完整项逐列排列正权重，同权时图库下标小者在前。r50、r30、r70 分别以 0.5、0.3、0.7 的名次减一方衰减，sq 用名次平方根的倒数。主曲线使用 r50。删减的质量留给自身，最后按 r_max 截断。
* `--leak_diag` 在 diag_cells 追加截断后的 leak_e0、correct_e1、wrong_e1 和两个分母。原 leak 和其他列保留。身份只用于拟合和离线统计，新增推理规则与查询无关。
* `--frontend_grid_s0` 在选定参数后逐点输出 v3 的 180 个配置与各自叠加同一主权重的结果。网格报告不会反馈到选择过程。
* `--link_variant` 默认 L0。L1 直接用单位向量，L2 减去训练红外均值后归一化。L3cls 与 L3gem 使用 `--dino_dev` 和 `--dino_train`，复用训练身份 WCCN。整个链接图、温度、门控和红外前端一起重算。L、DL 分目录保存检索及 A0 行。原方法名 B*、QEir 对应 B★、QE-DBA-IR。非 L0 方法加空间后缀。`--no_platt` 仅将 B★ 输入余弦直接送入后续流程，保留 QE 自身校准，方法后缀为 -raw。
* J 的 reports/S0 下包含 s0_report.json、summary.md、DIGEST27_S0.txt 和 frontend.csv。查询差值先在混合内按查询平均，再对混合等权平均。身份簇抽样 4000 次，种子 7。曲线沿用 R20 的配对单元均值，固定 η=1，原点单独加入。Lmax 包含被支配点，包络末点后保持常值。共同范围不足 0.05 时用低代价规则。
* 仅 r50 参与筛选。每种子要求 RGBT-PEDES A 组 S2 至少 0.30，可评估折至少 8，正折至少为折数乘 0.70 后向上取整。相对 QE+M 的 B 组和 M4id 的 mAP 差均至少 −0.05 个百分点，RGBNT201 A 组至少 −0.10。三个种子均通过才进入候选。其余数值只作描述。
