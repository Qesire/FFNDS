# Wan 机制学习与开放研究树

**按真实计算流程学习模型，按信息依赖分析每个算子，研究机会从机制节点独立生长。** 本目录仅在 `research/wan-learning-tree` 维护。当前进度（2026-12-12）到 G17 文本交叉注意力写回。下一站从 norm2 进入 FFN。

## 当前入口

[第五讲 · 提示词没变，为什么同一块背景读到了不同的文字？](05_CROSS_ATTENTION.md) 接着第四讲的残差，区分文本 K/V 复用、旧输出误差与可见填充行折叠。运行[独立复算](check_cross_attention.py)核对 128 组干预。

[第四讲 · 改一个视频位置，其他位置为什么也会变？](04_SELF_ATTENTION.md) 沿同一次干预读完图 01–08。提供[门户数值复算](check_portal_attention.py)和[双头与紧凑表示核查](check_self_attention.py)。

先读[首帧固定，Wan 每一步还要重算什么？](PORTAL_REVIEW.md)。在 [SeetheTruth 论文详情分支](https://github.com/Qesire/SeetheTruth/tree/feat/research-portal-paper-detail/portal)构建门户后，进入「视频与扩散生成」同名专题。选中第 0、1 步的首层 QKV，比较文本的传递路径，再用四通道实验核对 LayerNorm 的共享分母。

- [阶段机制回顾与继续学习位置](MECHANISM_REVIEW.md)：本阶段统一笔记、公式、边界、主MAC重算、既有实验索引。
- [研究机会优先队列](RESEARCH_PRIORITY_QUEUE.md)：近期学术研究、确定性工程、长期战略储备分别排序；不是执行授权。
- [机制位点—文献—效果矩阵](MECHANISM_LITERATURE_MATRIX.md)：逐篇记录信息读取点、干预点、作用机制、实际缩减的计算域、作者效果和证据范围；补足G14高影响竞争边界。 [旧文献清查台账](LITERATURE_AUDIT_20261211.md)保留。

## 学习主线（保持机制流程）

| 顺序 | 节点 | 状态与讲义 | 派生研究枝 |
| --- | --- | --- | --- |
| 01 | 输入构造：VAE、noise、UMT5、image、mask | 已学；[第一讲](01_INPUT_BRANCHES.md) | R01/R05/R02a |
| 02 | 生成外循环：Flow Matching、Scheduler、蒸馏、CFG | 已学；[第二讲](02_FLOW_MATCHING_AND_SAMPLING.md) | R07/R08/R09 |
| 03 | DiT 入口：Patch、text、time embedding | 已学；[第一讲](01_INPUT_BRANCHES.md)、[阶段回顾](MECHANISM_REVIEW.md#3-dit-入口已学习g03) | R01/R02a/R03/R04/R10 |
| 04 | Block 与 residual：LayerNorm、AdaLN、门控 | 已定位实际顺序；[第三讲与推导](03_INFORMATION_DEPENDENCY.md)，接第四讲的投影与读出 | R03c/R06/R10 |
| 05a | QKV、Q/K RMSNorm、3D RoPE、Self-Attention 与写回 | [第四讲](04_SELF_ATTENTION.md)，已到 G15 | R04/R05/R06/R10 |
| 05b | LN3、文本 Cross-Attention 与残差 | [第五讲](05_CROSS_ATTENTION.md)，已到 G17 | R02a/b |
| 06 | FFN：W1/GELU/W2、门控、QDQ、写入 | 待深入 | 历史FFNDS及新增研究 |
| 07 | 跨层/跨步变化、闭环生成、历史完整研究谱系 | 待深入 | 将原证据按机制归位 |

[信息依赖分解](03_INFORMATION_DEPENDENCY.md) 是贯穿上述节点的分析方法，不取代学习顺序：对象与轴 → 真实执行 → 直接及传递依赖 → 数学交互与可利用性质 → 研究机会 → 文献与实际成本。固定信息、提前可知调度、在线动态状态和历史观测分别处理。学习与研究排序是两个独立入口。

## 从这里已经能够推导哪些研究机会？

[研究机会总索引 R01–R10](RESEARCH_OPPORTUNITIES.md) 保留历史编号和推导，[新排序](RESEARCH_PRIORITY_QUEUE.md) 是当前决策视图，原始推导仍可回溯。优先级首先按优化潜力、计算覆盖和研究拥挤度，之后考虑实施成本；当前R05全域、R04/R03c/R10跨层推广为前两位，不改变学习主线。

## 证据根

- [FFNDS 原计算图 G0–G6（固定版本）](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/docs/98_端到端计算图与证据注解_20261025.md)
- [研究导航](../RESEARCH_NAVIGATION.md)、[发现图谱](../EXPERIMENT_FINDINGS_ATLAS.md)
- [旧完整发现谱系](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/research/EXPERIMENT_FINDINGS_ATLAS.md)
- [算子与张量分析 skill](../../.agents/skills/operator-tensor-analysis/SKILL.md)

第四讲提供合成 CPU 数值复算。部署配置和现有实验证据保持原样。文献查证范围与访问限制见清查台账。