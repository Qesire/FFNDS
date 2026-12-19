# H3：先与原作者做配对比较

**V1.1 详细实现入口：** [计算图与实施手册](STRUCTURAL_IMPLEMENTATION_V1.md) · [节点记录契约](../../research/h3_author_compare/STRUCTURAL_V1_TRACE_CONTRACT.json)。质量上界与截断分因、原始/余量对偶尺度、实际删除行探针、双CSR回退及活动核/整轨计时按此执行，仍先实现并完成完整生成。

**V1.1 启动修订：** [风险审查](STRUCTURAL_V1_AUDIT.md) · [完整方法](STRUCTURAL_PIPELINE_V1.md)。参考剂量1/4、可编辑上限1/2；原子按 CSR 分块，显式 LP 对偶与零价格定价，带预算的漂移恢复/刷新；仍先实现和运行完整生成，再依据 N0–N10 定位。

**当前完整方法实施契约（2026-12-19）**　[STRUCTURAL_PIPELINE_V1.md](STRUCTURAL_PIPELINE_V1.md)。先实现并运行 P1 全链路：step6 真实捕获 → 有向支持生成 → 跨层主问题与对偶定价 → 原生 CSR → step7–28 真实生成。节点 N0–N10 在同一次执行中记录；先得到质量/稀疏率/净延迟，再按记录定位问题。

**当前研究路线（2026-12-19）：** [数学发现与稀疏支持构造](STRUCTURAL_METHODS.md)。P1 以自然保护查询不变量为基础，直接从合法连接变量构造不同预算和响应方向的真实有限状态，联合求解功能约束下的最小执行成本；P2 保留为第二研究方向，按同批量实际成本启用。下一任务为当前层向量原子约束求解及跨层联合成本前沿。以下为历史实验记录与冻结执行协议。

**离线诊断记录**　[第二次读回与删块选择](DELAY.md) · [八窗条件恢复与自由演化](../../evidence/H3_DELAY.md) · [汇总](../../research/h3_author_compare/DELAY_RESULTS.json)。用相同后缀标签核对第二次读回能否弥补第一次读回的误判，仅作离线诊断。

**前轮记录**　[保护查询的计算链与复现](CHAIN.md) · [八窗结果](../../evidence/H3_CHAIN.md) · [公开汇总](../../research/h3_author_compare/CHAIN_RESULTS.json)。当前写入、完整动作行、后继读回和真实后缀分别评分。新 CSR 构造只在离线对照中启用。

**前轮记录**　[终端响应与冻结 M5 实验](TERMINAL.md)和[六窗证据](../../evidence/H3_TERMINAL.md)。读者核降低了相对两种模型对照的向量预测误差，但首选动作没有稳定优势。单层节省未抵消构造开销。P1 保留原 CSR，P2 暂停，默认路由不变。

**前轮读者实验**　[教师、读者和分组支持实验](OBSERVABILITY.md)与[四窗真实后缀结果](../../evidence/H3_OBSERVABILITY.md)。

**前版部署复核**　[部署一致的按需双组求解](DEPLOYED_SEARCH.md)使用[独立替代配置](../../configs/h3_author_compare/protected_deployed_triton.json)，直接从 M5 搜索。原四窗均复现有限菜单的部署最优，受约束的 M5 读者审计仍有退化。[四窗复核](../../evidence/H3_DEPLOYED_SEARCH.md)说明真实加速范围和净删块限制。下文保留前版生成协议。

**真实 H3 实验进展（2026-12-18）**　[保护查询联合求解](PROTECTED_JOINT.md)通过[独立配置](../../configs/h3_author_compare/protected_joint_triton.json)启用。两次完整生成和四份部署重放的[实验摘要](../../evidence/H3_PROTECTED_JOINT.md)区分了表内搜索、实际部署和成片表现。共享投影暂时只做数值和成本对照。

**原始研究总纲（2026-12-18）：** [RESEARCH_THESIS.md](RESEARCH_THESIS.md)。主线为保护查询不变量驱动的跨层有限动作求解（P1），RMS/FFN 投影摊销为第二优先级（P2）；条件更新跳过与其他工程优化作为后续应用。先在共同真实窗口、同菜单和同预算下验证联合求解相对现有坐标搜索的增量，再比较构表成本并推进净删块。下文保留原版本的执行与实验协议。

**完整功能路由执行入口（2026-12-17）：** [FULL_FUNCTIONAL.md](FULL_FUNCTIONAL.md)。新增全方法配置、Z/U 候选组合、实际低维尾部求值、模态竞争、区间筛选、等预算跨步刷新及可选 gather/FlexAttention/Triton。原精确配置继续作为独立参照。本轮新鲜 CPU、Triton interpreter 与 SM80 编译记录见 [KERNEL_VALIDATION.json](../../research/h3_author_compare/KERNEL_VALIDATION.json)；历史 52 项检查单独保留。

**专用硬件基线（2026-12-17）：** [KERNEL_BASELINE.md](KERNEL_BASELINE.md) 提供专用 CSR kernel、方法集成、dense Flash/外部作者 kernel 对照，以及不依赖模型权重的 A100 作业入口。独立 GPU kernel 数值与耗时仍需同 mask 的基准收据。

本目录在 FFNDS 独立研究分支上，把功能评分接入原作者 H3 实验。已有同后端 M5 对照与本轮运行的输入和环境合约相符，轨迹差异仍需独立排查。以下保留原 Functional 路径的版本记录。

实施状态见 [IMPLEMENTATION_STATUS.json](../../research/h3_author_compare/IMPLEMENTATION_STATUS.json)。执行器交付版本记录了 52 项本地单元检查全部通过；12 月 16 日文档与代数补充曾在无 PyTorch 的解释器下重跑，25 项通过、11 项或测试模块跳过，J11 源码绑定检查通过。[真实原块 CPU 绑定记录](../../research/h3_author_compare/CPU_BINDING_CHECK.json)来自前版随机小权重与较新的依赖模块，完整 pin、checkpoint 与同后端配对由集群收据核对；历史检查范围保持原记录。

本轮补充：[原作者环境与 A100 接近方案](AUTHOR_ENVIRONMENT_ALIGNMENT.md)、[对 Wan Distill FFN 的具体迁移推导](WAN_DISTILL_FFN_TRANSFER.md)。作者 `main` 的 M5 与独立的 `kaiqin` 工程线分别记录；本轮直接对照保持冻结的 main。Wan 新推导附合成数学验算，生产 Wan 数值路径保持原版本。

## 第一轮的直接对照

作者的 `paper + warmup` M5 保留音频、短段和对角块，在最后一次 dense warmup 实测块注意力质量、执行 Top-p 并冻结路由。新方法保留输入、分块、保护、预热和逐 token 注意力，用下游受保护位置的读取结果选择少量等预算换块。

| 臂 | 实际执行 | 作用 |
|---|---|---|
| `dense` | 作者 dense 入口 | 成片参照与完整 BF16 资源门槛 |
| `author_m5` | 作者 `--rule paper --route-from warmup` | 带模态保护的直接对手 |
| `functional_m5` | 同一 M5 掩码，附加少量合法换块 | 检验下游功能评分提供的信息 |

M5 是作者已有的明确版本，区别于逐步池化的 M0 和保留 T2T 象限的 M6。首轮固定 M5 以隔离新增评分的作用，结论限定于这一直接对照。

### 冻结设置

[author_first.json](../../configs/h3_author_compare/author_first.json) 固定以下设置：

- 原始 case、参考媒体、画布、帧数和 Ref2VA 工作流；seed 0。
- 30 个 sigma 网格点、29 次模型调用；前 6 次调用和第 0 层 dense。校准调用号为零起算 5。
- Top-p 0.9、短段阈值 1024、head group 8、row chunk 2048。M5 使用实际注意力记录路由；保留的 pooling=sub 参数在冻结记录路径中不参与评分。
- 首轮仅第 24→25 层、2 个未保护 query 块、当前层 head 0、每处 2 个候选交换。下一层读取评估覆盖全部 heads。
- 每种读者模态预选 8 个训练位置与 8 个留出位置。留出位置只报告，候选始终包括原 M5 掩码。
- drop/add 块实际 token 数相等；保护行、保护列、对角块保持。边缘块按实际大小计算 token-pair 预算。

这是小覆盖率的机制比较。成片变化很小时先查看合法候选数、接受率和留出误差，再判断是否扩大覆盖。

用于下一阶段与作者比较成片的固定扩大版是 [coverage_compare.json](../../configs/h3_author_compare/coverage_compare.json)：窗口 12→13、24→25、36→37；每窗 16 个 actor 块，当前层 heads 为 0/7/14/21/28/35/42/49，每坐标 4 个候选。三个窗口都满足两块一组的驻留要求。先用机制版完成一个原始 case 的完整三臂，再按计划中的 H2、H4 判断是否运行扩大版的全部原始 case。扩大版有独立输出根目录，既保留原结果，也完整记入实际新增校准成本。这两个范围预先固定，便于区分“没有可用功能信息”与“覆盖太少”。

## 状态生命周期

1. 作者在原 warmup 输入上生成 M5 mask，主轨迹照常执行 dense。
2. 用作者 masked 后端分别得到当前层完整 M5 shadow 和 full-mask shadow。这样把路由影响与原 dense 调度后端的数值差异分开。原 dense 默认进入 PyTorch SDPA，历史实际 kernel 尚无收据证明。
3. 固定 M5 的保护位置状态和下一层 Q。全部未交换来源的 K/V 都来自完整 M5 shadow。
4. 在未保护 query 块执行同预算交换。改变的行经过原 WO、门控、残差、归一化、FFN；token 身份与 RoPE 位置保持。
5. 下一层固定读者读取候选 K/V，包含所有下一层 heads，再经过原输出投影、门控和 FFN。以同后端 full-mask shadow 为目标，比较按模态分组的误差。
6. 通过数值控制的候选写回原 `sparse.recorded`，后续由作者原执行路径读取。主 warmup 输出与采样器调用数保持。

影子求值调用原块类的计算定义，避开父块的捕获与设备调度 hook，保留原子模块。一个当前层 head 的改变经过 WO 和 FFN 后会影响下一层多个 heads；同编号 head 不能代表完整下游影响。

BF16 概率舍入和 GEMM 行数变化会带来差异。实现记录相同 mask 的重算控制，要求接受的改进超过该观测差。`math_ops.py` 单独验证有限候选摊销的代数与误差；首轮实际选择按原模块执行，实数秩界不被当作 BF16 精确保证。

有拟接受交换时，还会用作者完整 head-group、完整序列 FFN 重新求值最终组合，再决定写回。报告分别标记无合法候选、无实测改进、整块复核回退和真正修改。合成 BF16 测试已展示：8 个可变 key 原子、16 个交换的未量化概率动作秩为 7，而原 BF16 概率/PV 输出的数值秩达到 16；这个例子解释了为何摊销阶段必须报告实际 span residual。

真实原块的小尺寸绑定可单独复现：

```bash
"$H3_PYTHON" -B -m tools.h3_author_compare.check_binding --upstream-dir "$H3_UPSTREAM_DIR"
```

默认读取并核对已安装的固定 H3 类源码。该命令不加载 checkpoint，也不替代完整 case 的资源和质量检查。

## 依赖与资产

通过 `H3_UPSTREAM_DIR` 使用原作者的授权 checkout。公共 FFNDS 分支存放我们的适配器、数学代码、通用配置和方案；原作者源码、case 内容、媒体、权重、逐样本收据和生成结果保留在实验环境。

入口冻结作者 commit 和官方 Diffusers commit，并核对实际安装的 H3、模型管理与卸载源码。模型从已准备好的本地快照加载。收据记录媒体 SHA256、模型 config 哈希与 shard 身份、版本、GPU、Slurm、原命令、真实调用数和 token-pair density。shard 身份采用快照/文件元信息，不声称逐次重哈希全部大权重。

## 集群执行

实际提交记录对应 `P107-A100 / competition / qos_p107-a100`，默认一张 A100。`Students / qos_stu_medium_2gpu` 是历史配置；按当前集群可用资源覆盖环境文件。

```bash
# 在此 FFNDS 研究分支根目录
cp tools/h3_author_compare/cluster/env.example /absolute/private/h3-compare.env
# 填入授权 checkout、本地模型快照、输出目录和集群 Python。
export H3_REPO_DIR="$PWD"
source /absolute/private/h3-compare.env

# 首次依赖准备见 EXPERIMENT_PLAN.md；先固定作者原 demo 做三臂完整检查。
export H3_CASE_LIST="$H3_OUTPUT_DIR/pilot_cases.txt"
"$H3_PYTHON" -m tools.h3_author_compare.cli cases \
  --upstream-dir "$H3_UPSTREAM_DIR" --only demo --output-case-list "$H3_CASE_LIST"
bash tools/h3_author_compare/cluster/bootstrap.sh /absolute/private/h3-compare.env

# 导出环境文件里的 H3_*；外部 cases.txt 每行一个原 case 名。
"$H3_PYTHON" -m tools.h3_author_compare.cli matrix \
  --upstream-dir "$H3_UPSTREAM_DIR" --case-list "$H3_CASE_LIST" \
  --output "$H3_OUTPUT_DIR" --model-path "$H3_MODEL_PATH" \
  --config "$H3_CONFIG" --placement "$H3_PLACEMENT" \
  --tasks-file "$H3_OUTPUT_DIR/tasks.jsonl"

# 显式选择任务矩阵，不与环境文件中的 case-list 模式冲突。
bash tools/h3_author_compare/cluster/submit.sh /absolute/private/h3-compare.env \
  --tasks-file "$H3_OUTPUT_DIR/tasks.jsonl"
```

每个 array task 对应一个 case/seed，在同一张卡上先完整跑 dense，再依次运行两个稀疏臂，不同 case 交替稀疏臂顺序。每臂独立进程。dense 资源门槛失败后保存原因，停止该 case。

扩大版使用新的输出根目录，将 `H3_CONFIG` 指向 `coverage_compare.json`，枚举 cases 时省去 `--only demo`，其他步骤相同。完整操作与依赖安装以实验计划为准。

作者说明单次运行约需 96GB 显存，具体历史 GPU 型号未记录。`placement=author` 使用原组件卸载；`placement=block_offload` 仅给 Transformer 使用官方相邻两块一组卸载，保留原 FP32/BF16 边界。24→25 在同一驻留组，运行时检查两层确实同卡。当前脚本没有 conditioner 分片或逐层卸载；40GB A100 的完整流程仍有条件编码器门槛。三个臂始终使用相同 placement，实际显存是否足够由完整运行验证。

更换 placement 会分开输出目录。OOM 不触发精度、分辨率、帧数或 seed 的自动变更。

## 输出与验收

输出：`<output>/<case>/seed_000000/<placement>/gen_<arm>.{mp4,npz,json,receipt.json}`；三臂完成后生成 `comparison.json`。

- 原作者指标：相对同输入 dense 的视频 PSNR/SSIM、音频 SNR/log-mel L1。形状、长度和采样率必须相同。
- 机制读数：训练/留出读取误差，候选/接受数，保护与预算不变量，数值重算控制，校准成本。
- 工程读数：请求耗时、加载与保存耗时、显存、失败状态。
- 成片审查：保留视频，按原提示和参考检查主体、细节、运动、左右声道、音画对应。

上述距离指标不直接等于语义质量或同步准确性。作者当前 masked attention 仍计算完整 QK，首轮只比较质量、预算与评分成本；真实稀疏内核的加速须另测。

假设、区分性观察及推进条件见 [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)。
