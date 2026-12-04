# FFNDS 研究导航

**2026-12-04 · 从完整计算图延展研究谱系。** [性质、特征、干预点与下游作用](literature/20261204/computation_lineage/README.md)连接条件编码、attention、FFN、跨步状态、蒸馏/采样、VAE和成片评价；含73个细粒度/分组节点、72条类型化研究关系和140项论文映射。46项方法细读、20项外层接口映射、5项新增支持文献与69项继承的粗粒度映射分别标记。加速与质量仍按配置关联。

**2026-12-04 · 注意力加速文献核验。** [25项重点文献、加速与质量指标总账](literature/20261204/README.md)记录原文版本、训练要求、四步适用性、计时范围、完整数值表与判定标准；附件内部计数保留待源表复核身份。

查询当前算法，从[方法定义](../docs/method/DEFINITION.md)、[推导](../docs/method/DERIVATION.md)或[执行计算图](../docs/method/COMPUTATION_GRAPH.md)进入。日期目录用于追溯具体实现、队列、原片与评价条件。

按模型和任务查阅[保留方法目录](20261201/methods/README.md)与[当前接手说明](agent_protocol/CURRENT_CONTEXT_PACKET.md)。Wan2.2 I2V 的独立 FFN 命令行默认使用固定 P64 的 [`wide8192`](../tools/ffnds_fourstep/README.md)。旧方案的停用理由、原始证据与适用范围见[归档目录](../archive/20261201/methods/README.md)。

**2026-12-01 · Wan2.1 T2V 四步。** 重校双锚 J11 为参照，31 列预测残差版与真残差版分别面向速度和显存，均保留双锚 FFN。两条开发视频、一条冻结确认视频和两组同卡完整计时已封存。Chipmunk 保留为外部对照。[T2V 成片与计时](../reports/20261201/wan21-fourstep-methods/README.md) · [Chipmunk 单源实测](20261130/wan21_t2v_distill/CHIPMUNK_STEADY_TIMING.md)

**2026-11-30 · Wan2.2 I2V 四步联合主方法 J11。** Dense4、M00 与 J11 的 50 源质量和 12 源计时均已完成。J11 相对 M00 单片慢 0.346 秒，1095 实测峰值少 11.77 GiB，七项质量非劣。原计划中的 F10、A01 消融暂停，人工盲评待填写。[方法定义](20261130/partial_int8_joint/README.md) · [正式结果](20261130/partial_int8_joint/school_execution/MAIN_COMPARISON_RESULTS.md)

### 既有路线与当时的任务

**2026-11-29 方法族与四步基线：**[四步主基线与40步两条路线](20261129/global_video_review/METHOD_FAMILY_AND_D4_BASELINE.md)恢复50源D/W/M主实验和正式计时，明确完整 centered＋wide8192 为本研究四步主基线，INT8 为较小状态的已实测变体；已执行S18整网预测与未完成的40步模块恢复迁移分属不同位置。

**2026-11-29 回到整体与完整视频：**[当前观测、完整生成与第一条 m-Hold 视频](20261129/global_video_review/README.md)接入已完成的260窗坐标回放，恢复“模块内当前观测／整网跳步”两条路线和完整状态分析。已按用户指定将单条真实在线生成改为 **vbi_1095**，复用原生40 Dense／Hold／VGen 的四路全片打包器也已同步。当前工作区没有 GPU、原 stage 或原片，新 m-Hold 视频尚未运行；不再增加局部门作为视频前置条件。


**2026-11-29 四步新评分与方法推导：**[D4 恢复接口、信息保存与条件缓存](20261129/d4_recovery_and_conditional_cache/README.md)复算五源 175 个评分，核对等码字配对与低层容量，并给出分离恢复、条件创新两条 CPU 已验证候选。

**2026-11-29 四步推导续篇：**[连续恢复、端点几何与条件缓存边界](20261129/d4_joint_readout_continuation/README.md)独立复核上述结果，给出无需 beta 网格的联合 PRESS 闭式强度、可选 Torch 接口、复用已有最终 latent 的 Gram 工具，以及条件 rank32 / 全坐标低精度的判别条件。

**2026-11-29 接入与表示补充：**[四步续推与统一接口](20261129/d4_recovery_and_conditional_cache/CONTINUATION.md)与上述连续恢复采用同一 eta 方法，补充独立 Cholesky/LOO 核验、raw P 解码合同，以及直接创新码字的等价变换和有限精度构造。

**2026-11-29 原始40步结果与分析收束：**[信息、响应与误差传播](20261129/native40_synthesis/README.md)复算S18四候选五源结果，以现有成片选择界收束失败范围；统一D4恢复与N40预测的信息条件，推导响应空间/方向/强度分解，并提供复用200个已有原生检查点的离线交叉回放入口。本篇保留首次摘要分析与 CPU 证书的证据范围；随后完成的真实教师回放及进一步结论见下一条。

**2026-11-29 原生检查点与跳步教师续析：**[方向失配、响应空间与预测对象](20261129/native40_synthesis/next_analysis/README.md)保留200个原生窗口与60个预登记跳步窗口的原分析。随后[坐标回放](20261129/native40_synthesis/next_analysis/coordinate_execution/RESULTS.md)已完成：m-Hold在固定跳步窗口上的均值由9.63479%降至9.59421%，新增模型调用和视频均为零。其完整自有轨迹、整体判断与执行入口见上方“回到整体”条目。

| 要回答的问题 | 先读什么 |
|---|---|
| 怎样推导一个读出算子，或从成片反例构造新方法？ | [算子与张量分析](../.agents/skills/operator-tensor-analysis/SKILL.md)可核对轴、收缩、误差传播与执行代价。[主动抽象与问题重构](../.agents/skills/active-abstraction/SKILL.md)可从观测不足的案例提出新的表示和可区分的预测。 |
| 每层看见什么，哪些量可以离线或融合？ | [算子、锚点与计算图](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/outputs/FFNDS_anchor_scale24/保留锚点方法总结.md) · [真实读出实现](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/work/anchored_scale/exact_port.py) |
| 怎样复核来源、画幅和 24 源速度？ | [校准来源](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/provenance.json) · [24 源清单](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/outputs/FFNDS_anchor_scale24/COHORT.json) · [配对计时与功能等价性](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/outputs/FFNDS_anchor_scale24/计时与等价性.md) |
| 运动方向、局部纹理和人眼结论如何对应？ | [原批方向与运动统计](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/outputs/FFNDS_anchor_scale24/实验结果.md) · [VBench 完整评测](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/outputs/FFNDS_anchor_scale24/vbench/VBench完整评测.md) · [原批视频快照](https://github.com/Qesire/FFNDS/releases/tag/ffnds-results-20261121) |
| 64、96、128 的局部结果能否迁移到视频？ | [第 19 层逐源预算统计](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/work/anchor_next_capacity/budget_summary.json) · [固定 128 逐片运动和区域指标](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/outputs/FFNDS_anchor_next/budget128/逐片方向与区域实测.md) · [轮换布局结果](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/outputs/FFNDS_anchor_next/逐片方向与区域实测.md) |
| 怎样核查新片、缓冲复用与缓存编码？ | [本轮六份审片文件的指纹](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/outputs/FFNDS_anchor_next/审片文件指纹.csv) · [A100 缓冲计时](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/work/anchor_next_perf/A100_RESULT.json) · [固定 64/128 的整片配对](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/outputs/FFNDS_anchor_next/budget128/配对计时.json) · [无损编码核验](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/work/anchor_next_memory/GPU.json) |
| 为什么保留某些反例？ | [去掉逐位置状态的三片盲审](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/outputs/FFNDS_zero_fused_DEV3/人工判读.md) · [0951 左摇跨种子人审补记](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/outputs/FFNDS_0951_seeds/跨种子人工复核.md) · [0951 同景分步、选层对照](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/outputs/FFNDS_0951_improvement/0951改进实测.md) |

## 11 月 28 日：注意力研究分支的整体分析

此处记录 BF16 wide8192＋high OUT-ABS＋low mass-centered OUT-D 的研究解释和候选构造，证据范围与根交接中的 FFN 默认方法分别保留。

| 需要判断的问题 | 入口 |
|---|---|
| 当前方法到底覆盖哪些变化，P64 信息怎样跨模块传播？ | [方法定义与时间因果图](20261128/method_causal_formalization/METHOD_AND_CAUSAL_GRAPH.md) |
| 怎样让缓存压缩接受当前教师校正，并研究真实原始40步？ | [功能拓扑、恢复几何与40步重设计](20261128/topology_geometry_40step/README.md)；包含推导、源码绑定与CPU证书，尚无新GPU质量或速度结果。 |
| 怎样按每族五条视频检验新机制并复用资产？ | [五视频实验族与资产树](20261128/five_video_experiment_families/README.md)保留原规划；D4四候选与Native40四个S18候选已完成五源视频和评分。[N40结果与统一分析](20261129/native40_synthesis/README.md)保留首次结果；最新[教师回放与机制续析](20261129/native40_synthesis/next_analysis/README.md)已接入 200 个原生及 60 个跳步窗口，区分真实结果和新构造的 CPU 证据。 |

## 按问题查历史研究

这些条目保留其当时的模型、输入与评测口径。历史目录中的“下一步”和设备配额对应原任务。它们对解释旧结果仍有用，当下工作的取舍见[当前接手说明](agent_protocol/CURRENT_CONTEXT_PACKET.md)。

| 问题 | 历史记录 |
|---|---|
| G19 的 Q1r2 如何折叠和计时？ | [G19 推导与实测](20261107/G19_METHOD_DERIVATION_AND_RESULTS_20261107.md) |
| G20 中 Q1r2、ICC、Chipmunk 怎样复现比较？ | [严格复现结果](../reports/20261117/ffnds_strict_reproduction/README.md) · [G20 两条研究线](../reports/20261114/g20_two_track_core/README.md) |
| 早期少数层的局部改善能否迁移？ | [六站点状态条件 FFN](../reports/20261118/state_conditioned_ffn_operator/README.md) · [全 80 站点状态调制割线](../reports/20261119/state_coupled_secant_ffn_operator/README.md) |
| 更早的研究目标、队列和审批上下文来自哪里？ | [历史入口的归档映射](../archive/20261121/handoff/README.md) · [历史实验与证据索引](EXPERIMENT_EVIDENCE_INDEX.md) · [逐 scope 状态记录](ACTIVE_RESEARCH.json) |

