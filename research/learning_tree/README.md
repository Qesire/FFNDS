# Wan 机制学习与开放研究树

本目录仅在独立分支 `research/wan-learning-tree` 维护。目标是把 FFNDS 的研究结果与 Wan 的真实计算对象逐层联系起来，让理解和研究发现沿同一计算图成长。主分支继续维护既有实现与实验证据。

## 共同研究根：信息依赖分解

[03 信息依赖分解](03_INFORMATION_DEPENDENCY.md)是所有研究枝的共同根：固定条件 → 条件专门化 → 动态变化与交互 → 紧凑表示 → 后缀响应及计算预算。R01–R09 保留原身份，按依赖关系连接；R10 由 R01/R03/R04 联合推导首层精确紧凑 QKV。每个节点区分直接/传递依赖、绑定时间、精确等价和近似、可见信息与实际省算。

## 学习主线

1. [输入、条件与表示（G00–G03）](01_INPUT_BRANCHES.md)
2. [Flow Matching、采样及闭环误差（G01–G09）](02_FLOW_MATCHING_AND_SAMPLING.md)
3. [信息依赖分解、DiT Block 入口与精确紧凑投影（G03/G11–G21）](03_INFORMATION_DEPENDENCY.md)；下一节点深化归一化与 AdaLN，随后研究注意力和 FFN。
4. 之后沿信息/表示、函数/动力学、计算/执行三条机制线整理全部历史 FFNDS 结果。

## 从这里已经能够推导哪些研究机会？

[研究机会与独立文献初查（R01–R09）](RESEARCH_OPPORTUNITIES.md)

| 分支 | 研究对象 | 当前入口 |
| --- | --- | --- |
| R01a/b/c | 静态条件、Patch、Mask | 生命周期、仿射分解、秩一广播 |
| R02a/b | 文本投影与 Cross-Attention | 精确 K/V、动态 Query 的函数增量 |
| R03a/b/c | 时间条件与 RoPE | 唯一时间计算、坐标缓存、AdaLN 差分 |
| R04 | 动态 latent 跨步变化 | 固定专家下的初始低维像空间 |
| R05a/b/c | 表示与计算域 | VAE 压缩、动态 token、恢复 |
| R06 | 条件敏感度 | 运动、区域、方向的预算 |
| R07 | Scheduler | 固定时间表中的误差/计算预算 |
| R08 | 闭环动力学 | 方向与反事实、实时观测和校正 |
| R09 | CFG | 条件和无条件共享/差模 |
| R10（R01/R03/R04 子枝） | 首层 Patch–LN–AdaLN–QKV | 紧凑二次型、条件权重折叠，FP64 合成等价 |

阅读顺序由主线的计算依赖确定。每个研究机会记录其节点、严格数学结论或实验依据、论文与实现、口径及开放问题。外部论文报告、原生证据和候选方法分开。新研究枝在首次出现的讲次内登记，并更新机会索引；文献深入和实验设计可沿该枝独立开展。发现已有成熟实现时，保留机制、可迁移知识及原生适用条件。

## 证据根

- [FFNDS 原计算图 G0–G6（固定版本）](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/docs/98_端到端计算图与证据注解_20261025.md)
- [研究导航](../RESEARCH_NAVIGATION.md)、[发现图谱](../EXPERIMENT_FINDINGS_ATLAS.md)
- [旧完整发现谱系](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/research/EXPERIMENT_FINDINGS_ATLAS.md)
- [算子与张量分析 skill](../../.agents/skills/operator-tensor-analysis/SKILL.md)

当前 R01–R10 的文献为定向初查；R10 已进行 FP64 合成验证，未启动模型作业，未改变现行方法、实验授权或主分支。