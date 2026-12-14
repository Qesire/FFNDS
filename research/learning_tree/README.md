# Wan 机制学习与开放研究树

**按真实计算流程学习模型，按信息依赖分析每个算子，研究机会从机制节点独立生长。** 本目录仅在 `research/wan-learning-tree` 维护。当前机制主线到 G20 前馈残差写回。2026-12-14 补入 [H3 联合注意力的稀疏、RoPE 与解释性迁移](05C_H3_SPARSE_ROPE_TRANSFER.md)，将共享分母、位置作用和声画同步接到同一组恢复实验。随后补入 [H3 功能稳定与响应诊断](05D_H3_FUNCTIONAL_SPARSE_METHOD.md)，扩展池化条件、时间覆盖与训练自由度。当前方法候选包含 [原生跨模态行列重构](05E_H3_NATIVE_BORDER_COMPLETION.md)与新增的[原生几何、展平及张量积核](05F_H3_NATIVE_GEOMETRY_AND_LAYOUT.md)。后者由真实坐标恢复多轴算子，区分地址置换与张量展开，保留原 RoPE 并按内容残差选择轴分组；两个独立合成脚本已验证满矩阵秩核的结构收缩、混合归一化与布局覆盖。两条候选的 H3 真实张量适用性及 GPU 效率待测。第六讲还沿末块走到输出头，比较一次局部改动能否留到预测。下一站接回多层、多步生成过程。

## 当前入口

第一次阅读可以沿着一个问题往下走。只把“固定镜头”改成“跟拍”，同一辆红车与同一盏路灯的运动从哪里开始分开？

| 停下来的地方 | 固定什么，改变什么 | 最早可以看到什么 |
| --- | --- | --- |
| [第一讲 · 输入](01_INPUT_BRANCHES.md) | 照片、初始噪声和网格相同，只换提示词 | 文本编码可变，Wan 的首次分块投影保持原样 |
| [第二讲 · 采样](02_FLOW_MATCHING_AND_SAMPLING.md) | 让两个提示词各走完第一次更新 | 经交叉注意力和速度预测，两份潜视频可以分开 |
| [第三讲 · 状态与时间](03_INFORMATION_DEPENDENCY.md) | 把第二次调用的入口视频换回相同状态，保持两条不同的指令 | 首层自注意力重新一致，当前文字稍后再进入视频 |
| [第四讲 · 跨帧](04_SELF_ATTENTION.md) | 在首层入口只改车身附近的一行，再关掉自注意力门控 | 远处可以读到差异，写回时又被挡住 |
| [第五讲 · 文字](05_CROSS_ATTENTION.md) | 比较车头相对灯杆和相对画框的两条轨迹 | 过灯时刻可相同，路灯相对画框的运动能区分拍法 |
| [第六讲 · 前馈写回](06_FFN.md) | 先复制车头收到的文字更新，再复制加完更新的整行 | 前者保留两处原有差异，后者在相同时间调制下使本层的两行输出一致 |
| [H3 · 输入](02B_H3_INPUT_AND_LOOP.md)及[联合读取](05B_H3_SINGLE_STREAM.md) | 加一句“过灯时鸣笛”，单独替换音频或视频 | 本层直接读取、下一层经文字中转、下一步经采样保留是三个观察点 |
| [H3 · 稀疏与 RoPE](05C_H3_SPARSE_ROPE_TRANSFER.md) | 同一层入口与候选名单固定，分别恢复各来源份额和组内读出 | 区分分母变化、内容损失及其交互，并核对位置等价操作 |
| [H3 · 功能稳定与响应诊断](05D_H3_FUNCTIONAL_SPARSE_METHOD.md) | 当前值与跨模态边固定，改变条件和 VV 块门 | 观察后续有向响应，区分选边误差与表示适配，六项合成验证已运行 |
| [H3 · 原生边界重构与残差精算](05E_H3_NATIVE_BORDER_COMPLETION.md) | 固定原始 Q/K/V，用真实模态行列重构 VV 基底 | 四角交互、小字典跨块共享、共同分母与误差界；五组数学验证及必要反例已运行 |
| [H3 · 原生几何、展平与张量积核](05F_H3_NATIVE_GEOMETRY_AND_LAYOUT.md) | 固定逻辑边与原位置，改变物理布局及内容轴分组 | 64-token 不同几何、独立 Q/K 置换、满矩阵秩与低分离秩、完整 Value 收缩；两个独立合成 oracle 已运行 |
| [H3 · 逐行写回](06B_H3_FFN.md) | 只改视频的本层读出，换到末层再试 | 本层视频 FFN 可以响应，声音最快等到下一次联合读取 |
| [三模型对照](06C_FFN_INTERVENTIONS.md) | 清空前馈激活，再试关写回门 | 混元单流的总门也会挡住注意力，Wan 的输出偏置让两次干预有区别 |

上述预测对应固定的 Wan2.2 I2V A14B 四步配置、H3-Base-FL2VA 单首帧默认全注意力和原版 HunyuanVideo 13B。报告与作者文章给出设计目的，讲义逐处标出对应的源码、推论和待验证的成片表现。

从一辆驶过路灯的红车出发，接着[第一讲的首帧和文字](01_INPUT_BRANCHES.md)、[第二讲的采样写回](02_FLOW_MATCHING_AND_SAMPLING.md)和[第三讲的逐位置调制](03_INFORMATION_DEPENDENCY.md)往下走。

[第四讲 · 车向右开，前后两帧怎样交换信息？](04_SELF_ATTENTION.md) 要追踪同一个物体，有时要换到另一个坐标。沿着视频位置之间的读取，判断变化在哪里扩散，又在哪里被门控拦下。

[第五讲 · 同一张首帧，固定镜头和跟拍从哪里分开？](05_CROSS_ATTENTION.md) 固定机位与跟拍让路灯呈现两种运动。把干预放到自注意力前后，分清视频内部的传递与文字对多个位置的共同影响。沿下一层和下一步找回提示词的两条路径。

在 [SeetheTruth 研究门户](https://github.com/Qesire/SeetheTruth/tree/feat/research-portal-paper-detail/portal) 的「视频与扩散生成」中可依次打开[四步去噪回顾](PORTAL_REVIEW.md)及第四至六讲。每讲末尾有自测。需要核对具体张量时，再看[第四讲实验附录](04_SELF_ATTENTION_LAB.md)和[第五讲实验附录](05_CROSS_ATTENTION_LAB.md)。

[第六讲 · 相同的文字更新为何能引出不同反应？](06_FFN.md) 固定时间，只改车头。先关门追踪原有状态，再删去一对方向相反的隐藏通道。想复算相邻位置的共同偏移与反向偏移，可以打开[实验附篇](06_FFN_LAB.md)和[合成对照脚本](check_ffn.py)。

[H3 的逐行写回](06B_H3_FFN.md)接着追踪车头的新状态何时能传给声音。读完后，在[三模型对照](06C_FFN_INTERVENTIONS.md)中选择关门或清空激活，检验三者究竟留下了哪些信息。

## 同场景对照 · MiniMax H3 与 Wan

在同一张红车首帧上增加一条要求，车头经过路灯时响一声喇叭。先固定一个问题，再横向换模型。

| 想弄清的行为 | Wan2.2 I2V A14B | MiniMax-H3-Base-FL2VA 单首帧 |
| --- | --- | --- |
| 哪些量跨步保留？ | [输入](01_INPUT_BRANCHES.md)和[采样](02_FLOW_MATCHING_AND_SAMPLING.md)沿视频状态更新 | [输入与两套时间表](02B_H3_INPUT_AND_LOOP.md)分别写回目标音频和视频 |
| 换掉文字后，视频最早何时读到？ | [视频自注意力](04_SELF_ATTENTION.md)后，由[交叉注意力](05_CROSS_ATTENTION.md)接入 | [首轮联合注意力](05B_H3_SINGLE_STREAM.md)就能读取 |
| 视频能否通过文字再影响别处？ | 这一层使用外部文本表。视频状态在后续视频注意力里继续传递 | 文字隐藏行本层可读视频，下一层能提供新键值。HunyuanVideo 的双流阶段也有这条路径 |

当前优先观察 H3 原生几何下的内容耦合与混合归一化，比较轴分组结构核和原生跨模态行列两条 VV 表示，并将功能稳定探针用于定位重构误差；Wan 的既有计算流程作为机制对照。各讲义采用对应的公开版本，比较信息来源、模型内部的读取与采样器的写回。这里的场景用于推导和设计对照，真实声画响应需要生成实验验证。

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
| 06 | 逐行前馈、门控与残差 | [第六讲](06_FFN.md)到 G20，[附篇](06_FFN_LAB.md)区分量化与锚点缓存 | [跨模型干预](06C_FFN_INTERVENTIONS.md)与 FFNDS 的相邻关系 |
| 07 | 跨层/跨步变化、闭环生成、历史完整研究谱系 | 待深入 | 将原证据按机制归位 |

[信息依赖分解](03_INFORMATION_DEPENDENCY.md) 是贯穿上述节点的分析方法，不取代学习顺序：对象与轴 → 真实执行 → 直接及传递依赖 → 数学交互与可利用性质 → 研究机会 → 文献与实际成本。固定信息、提前可知调度、在线动态状态和历史观测分别处理。学习与研究排序是两个独立入口。

## 从这里已经能够推导哪些研究机会？

[研究机会总索引 R01–R10](RESEARCH_OPPORTUNITIES.md) 保留历史编号和推导，[新排序](RESEARCH_PRIORITY_QUEUE.md) 是当前决策视图，原始推导仍可回溯。优先级首先按优化潜力、计算覆盖和研究拥挤度，之后考虑实施成本；当前R05全域、R04/R03c/R10跨层推广为前两位，不改变学习主线。

## 证据根

- [FFNDS 原计算图 G0–G6（固定版本）](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/docs/98_端到端计算图与证据注解_20261025.md)
- [研究导航](../RESEARCH_NAVIGATION.md)、[发现图谱](../EXPERIMENT_FINDINGS_ATLAS.md)
- [旧完整发现谱系](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/research/EXPERIMENT_FINDINGS_ATLAS.md)
- [算子与张量分析 skill](../../.agents/skills/operator-tensor-analysis/SKILL.md)

第四至六讲的实验采用合成张量，运动场景用来提出问题。部署配置和现有实验证据保持原样。文献查证范围与访问限制见清查台账。

