# R30 测试特征导出与封存

仅为 Stage 3 准备固定检查点的特征。方法冻结前禁止打开本轮封存的特征档案。禁止将其作为开发阶段输入。

## 启动

在服务器仓库根目录依次执行以下命令。启动脚本从自身位置定位仓库，也可在其他工作目录用脚本绝对路径启动。默认使用 rgbt5090 环境、本地 CLIP 缓存和 /root/autodl-tmp 下历轮输出。无需安装依赖。

```bash
export RGBT_ROOT_DIR=/root/autodl-tmp/IRRA-p4/IRRA-main/datasets/TextReID
env STAGE=PRE R30_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r30/p4_r30.sh
env STAGE=XT R30_MIN_FREE_GB=10 R30_DETACH=1 bash IRRA-main/tools/p4/r30/p4_r30.sh
env STAGE=STATUS R30_MIN_FREE_GB=10 bash IRRA-main/tools/p4/r30/p4_r30.sh
```

先等 PRE 成功，再启动 XT。后台启动返回只表示进程已启动，完成情况以 STATUS 为准。省略 R30_DETACH=1 可前台运行。R30_MIN_FREE_GB 按 GiB 检查剩余空间。阶段锁和串行子进程保证本轮同时最多有一个导出进程。

## 输入与执行顺序

- PRE 只读检查历史输入，在 p4_r30_out/checks/pre.json 登记路径、大小、SHA256、单元计划、环境、磁盘、GPU 和提交号。核对 R29 封存文件、R28 和 R19 生产记录、配置、标注文件、划分和权重。保护目录沿用 R29，按文件元数据检查变更，排除仍可能更新的 R28 和 R29 目录。
- PRE 不打开测试图像和历史测试 NPZ。历史 NPZ 的摘要取自 R19 打包记录，核对大小、修改时间及已有下游清单中的输入摘要。XT 在每个相关单元开始前按字节复算输入 SHA256，含复用单元。每个数据集从 XT0 起按标注顺序核对 RGB 和红外图像对的组合摘要。
- XT 首先对 rgbt、rgbnt 各做一次 XT0。按 test 标注原序重建图库，逐项核对身份和可用路径。用 MLM1 s101 按种子 2026 重放退化。每个 IR 状态以 default_rng(7) 无放回抽 64 项，逐项余弦均须达到 0.999。未达阈值时只额外报告最差五项的序号与余弦并停止。
- 随后导出 RGBT 的 3 份 DCAlign-F、两个数据集的 6 份 ViT-L/14 和至多 12 份 B1。种子为 101、102、103。B1 按数据集、配方、种子逐项核对，complete 才执行，collapsed 只登记跳过，其他状态停止。训练特征继续使用 p4_r28_out/x 下的 b1.npz。
- 多模态导出复用测试标注、原编码路径、模态记录器和 pack12。只编码原始标注中的文本与图像，不调用检索入口或生成分数。ViT-L 保留 12 键，DCAlign-F 另用 append_fused 追加五个双模态状态的 f_fused。B1 只写各红外状态的 f_ir、test/raw_pids 和 provenance，数组为未归一化的 float32。读取历史 NPZ 时只访问键名、图库身份及路径，XT0 另读各状态的 f_ir。

## 封存与恢复

输出根目录为 /root/autodl-tmp/p4_r30_out。每个档案位于 sealed_test/单元名/单元名.npz，单元名以 test_ 开头。写完即计算 SHA256，逐单元原子更新 sealed_test/manifest.json，记录路径、字节数、来源摘要、导出命令和条目数。XT0 只登记核验记录。

重新运行 XT 时检查 PRE 摘要、提交、输入、单元签名、登记记录及产物的大小、时间戳和文件标识。封存后不再打开产物复算摘要。失配目录移入 sealed_test/_stale 后重建。输入变化或提交变化后须重新运行 PRE。PRE 会重置 XT 状态，保留封存清单供下次判定复用。

STATUS 只读阶段状态和最近单元记录，不读特征或回放日志。exit_code 为 null 表示运行中或尚无最终退出码，-1 表示尚未启动，0 表示成功，其他非零值表示失败。后台日志在 logs/，阶段状态在 STATUS_PRE 和 STATUS_XT，最近单元在 checks/progress.json。若阶段中断，先确认进程已经退出并检查锁的归属。
