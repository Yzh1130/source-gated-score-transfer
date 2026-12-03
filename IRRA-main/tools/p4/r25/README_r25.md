# R25 · 来源分层与固定前 10 名

这两项补充分析在查看原测试结果之后设计。评估、记录、汇总和打包都使用 CPU。默认范围是原编码器的 RGBT-PEDES（`rgbt`）和 RGBNT201-PEDES 全量（`rgbnt`）。这一版的 `R25_SCOPES` 只接受 `rgbt,rgbnt`。

## 启动

从服务器开发仓库目录逐行执行。见到 P0 `COMPLETE` 才启动 E。E 后台运行期间用 STATUS 查看日志，E `COMPLETE` 后执行 S。S `COMPLETE` 后执行 PACK。

```bash
cd /root/autodl-tmp/IRRA-p4
git -c core.quotepath=false fetch origin p4/r25-strata
git -c core.quotepath=false switch p4/r25-strata
STAGE=P0 bash IRRA-main/tools/p4/r25/p4_r25.sh
R25_DETACH=1 STAGE=E bash IRRA-main/tools/p4/r25/p4_r25.sh
STAGE=STATUS bash IRRA-main/tools/p4/r25/p4_r25.sh
STAGE=S bash IRRA-main/tools/p4/r25/p4_r25.sh
STAGE=PACK bash IRRA-main/tools/p4/r25/p4_r25.sh
```

`P4_ROOT` 默认为 `/root/autodl-tmp`，`P4_REPO` 默认为该目录下的 `IRRA-p4`。启动脚本激活 `rgbt5090`，可通过 `CONDA_BASE` 指定 Conda 位置。已有可用 Python 环境时可用 `SKIP_CONDA=1`，`PYTHON` 可指定解释器。`R25_PAR` 控制 E 的并行子进程数，默认 1，每个子进程的 BLAS 与 PyTorch 均用 1 线程，并禁用 CUDA。

## 输入与状态

P0 核对分支提交、冻结脚本 SHA-256、训练种子 101–103 与拟合种子 7001–7003 的开发集、测试集、训练身份红外特征、固定前端选择文件和存档。P0 打印 CPU 核数与容器配额（可读时）、可用内存和磁盘空间，并写 `p4_r25_out/plan.json`。必需输入缺失或出现歧义时 P0 以 `STOPPED` 退出。可选的 R19 S1 QE+CtxOnly 存档缺失时标为未核对。

路径沿用 `tools/p4/r19/driver.py` 的 `default_specs` 和 S1。RGBT 的 101、102 开发档案位于 `r13_inputs`，训练红外特征位于 `p4_r13_out/train_ir`，103 对应 `p4_r15_out/feats` 与 `train_ir`。RGBT 测试与固定选择来自 `p4_r15_out`。RGBNT 全量的特征、训练红外与选择来自 `p4_r18_out`。旧逐查询记录分别读取 `p4_r17_out/const` 与 `p4_r18_out/const`，QE+CtxOnly 读取 `p4_r19_out/s1` 下相应数据集及种子单元。详细文件名、存在性、输入哈希与最终 argv 请看 P0 的计划。

E 的调用从实际 R19 S1 生成。RGBNT 全量经 `run_frozen.py` 对 R25 脚本核验后运行。仍使用 `--link_map train_lda`、`--fixed_selection`、`--test_seed`、`--perq_ext` 和 `--lam_curve`。S1 的调用不含 S2 的 `--item_cams` 或 S4 的 `--nogate_rmax`。R25 只运行 A、B 八种混合和六个指定方法，每个范围各九个单元，每单元五个分配种子 7031–7035。原有输出写入 E 单元目录，新记录逐格写入其 `records` 子目录。已完成单元会核对签名与输出哈希后跳过，旧的失配产物保留在 `_stale`。

`--r25_out` 只用于有 `--test_npz` 的执行。默认记录 B*、A-2f-ctxn、QE-DBA、QE+Const、QE+CtxOnly、QE+M 及三个固定前 10 名的组合。单独调用评估器时，请用 `--methods` 选择所需方法，确保 `--r25_methods`（如指定）与 `--r25_fix` 两侧都被评估。固定组合用原排序函数确定头尾，再用唯一排名分数调用原指标函数。冻结输出的运行记录保留 R19 来源标识，E 清单另记录 R25 实际执行文件的 SHA-256。

## 汇总

S 验证 E 单元的完整性，并先与保存的逐查询 AP、排名和命中数据及本次格级 mAP 核对。回归失败时停止并保留日志。每个单元的查询按其身份的图库项分为有来源、无来源和其余。可用性 0 为完整（含噪声和模糊的双模态项）、1 为仅红外、2 为仅 RGB。身份标识只用于离线分析。

分层按查询—单元对加权，先汇总每个训练种子，再给等权三种子点估计。仅红外正样本前 10 名命中率只计算有来源和无来源层。区间计算采用与 ir10 相同的比值形式，从该种子该范围的全体查询身份簇有放回抽样，分母为零的抽样丢弃。固定前 10 名分析按 R19 先平均单元再等权平均组内混合，复用冻结的身份簇区间。两者均抽样 4000 次，种子 7。三种子均值行提供点估计。

V10 分别判读 QE+M 相对 QE+CtxOnly、QE+Const 的两个来源层 AP 差。三个种子均达到 +0.5 且区间下界大于 0，记额外增益。三个种子均达到 −0.5 或更低且区间上界小于 0，记损失。其余未达到门槛。零样本层单列。V11 按 A 组逐种子的保留比例 ρ 判读，三个均 ≥ 0.5 为多数，三个均 < 0.5 为少数，其余随种子而变。分母不为正记为无定义。B 组另外记录 QE-DBA>QE+M 相对 QE-DBA 的三个 mAP 差是否均 ≥ −0.3。R10、仅红外正样本命中和组合与头方法的命中一致性不设效果门槛。

S 的终端摘要与 `reports/r25_verdict.md` 相同，完整逐种子与逐混合数据在 CSV 和 JSON，`DIGEST25.txt` 记录输入输出哈希。PACK 只归档 S 的表与摘要，产物留在 `p4_r25_out`，逐单元记录保留原位。

## 合成测试

从 `IRRA-main` 运行。POSIX 后台生命周期用例需 Linux，Windows 可经 WSL 运行。

```bash
python -B -m unittest discover -s tests/p4 -p test_r25.py -v
python -B -m unittest discover -s tests/p4 -p test_r25_background.py -v
```
