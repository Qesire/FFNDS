# Wan 机制学习与开放研究树

> 2026-12-20：新增[第十二讲：Ref2VA结构与真实行为拆解](12_H3_REF2VA_STRUCTURE_EVIDENCE.md)，补全多参考输入、角色/时钟、值与写回、层/步动力学、真实后缀与成本。旧保护查询方法为机制工具和历史实验，当前不预设新稀疏算法。私有协作资料留在授权研究笔记。

更新：[第十一讲：方法核心与模态几何](11_H3_METHOD_CORE_AND_MODAL_GEOMETRY.md)完成逐机制查重，明确加权能量、随机教师、log-gate 梯度与缺块补算的已有先例。保留的研究命题是：受保护行提前提供真实 next-Q，当前 query 的局部精算穿过原 FFN，按需提供下一次读取的教师来源。几何分析区分物理布局、共同选边、来源池化与角色保护；相同预算下纯模态和混模态分区均可胜出。新增 [可复算反例与相位见证](assets/receiver_lookahead/mixed_geometry_oracle.py)，尚无真实 H3 媒体或 GPU 性能结论。

更新：第十讲从 H3 原计算图导出 [真实接收者前视与稀疏方法](10_H3_CAUSAL_RECEIVER_SPARSITY.md)、[正权能量与细粒度块训练](10A_RECEIVER_ENERGY_AND_BLOCK_TRAINING.md)，并以 [针对性查新](10B_RECEIVER_METHOD_LITERATURE_BOUNDARY.md)划定机制边界。已独立复算双层增量恢复与穿过完整FFN的块门梯度；真实H3训练、成片与GPU收益仍待测量。

更新：第九讲把限制继续落实为 [相位与功能恢复构造](09_CONSTRUCTIVE_PHASE_RECOVERY.md)、[构造性文献谱](09A_CONSTRUCTION_LITERATURE.md) 和 [24项完整解法表](09B_FULL_SPECTRUM_SOLUTIONS.md)。包含原token正权求积、局部联合矩、谐波恢复与已执行CPU见证。


**按真实计算流程学习模型，按信息依赖分析每个算子，研究机会从机制节点独立生长。** 本目录在研究分支 research/wan-learning-tree 维护，仓库内路径为 research/learning_tree/。Wan 机制主线已从 G20 前馈残差写回继续贯通完整模型与采样闭环。

2026-12-14 的后续讲解已补齐 [07：Wan 与 H3 完整楼层图](07_WAN_H3_COMPLETE_TOWERS.md)。[Wan 第七至十一讲](07A_WAN_WHOLE_MODEL.md)沿同一辆红车展开两个 40 层专家、输出头、采样器、24 层 UMT5 与视频 VAE；[H3 全模型](07B_H3_WHOLE_MODEL.md)继续贯通 27/64 层图文条件、两层 refiner、50 层联合主干及 36 层视频解码和七级音频解码。图中的层号绑定源码参数；逐层语义分工仍由真实观察建立。

2026-12-14 的 H3 讨论现以 [05G：执行机制总复盘](05G_H3_EXECUTION_MECHANISM_REVIEW.md)收束：按请求准备、每步入口、主干层内计算和采样写回展开 12 个阶段，逐处记录输入输出、原 token/角色/位置不变量、干预边界与证据。它将 [05C 的联合分母与 RoPE](05C_H3_SPARSE_ROPE_TRANSFER.md)、[05D 的功能响应诊断](05D_H3_FUNCTIONAL_SPARSE_METHOD.md)、[05E 的原生行列重构](05E_H3_NATIVE_BORDER_COMPLETION.md)和 [05F 的布局与有条件张量积近似](05F_H3_NATIVE_GEOMETRY_AND_LAYOUT.md)按作用位点重新连接，原推导和合成 oracle 继续保留。

本轮明确三项边界：4³/64 是注意力分组或执行粒度，不是原 H3 token 化；固定 VSA-H3 把 L/R 合并音频段连续切块，可跨声道边界；原生网格、平滑性和单位 RMS 都不保证轴分离。候选首先在固定层入口下保留已经算出的原 Q/K/V 与原 position IDs，区分只用于选边的评分摘要和真正替代读出的近似核。不同路由仍会改变下游隐藏状态与 Q/K，即使骨干参数冻结。当前没有这些新候选的 H3 真实张量、GPU 或成片验证。

## 2026-12-15：完整机制到研究谱

[第八讲](08_FULL_STRUCTURE_RESEARCH_SPECTRUM.md)将整座模型展开为24个研究入口与12类张量寿命，接上原R01–R10和05C–05G。优先查看[H3因果推导](08A_H3_CAUSAL_LIFECYCLE.md)、[文献清查](08C_LITERATURE_AUDIT.md)与[当前研究优先级](08E_RESEARCH_PRIORITY_AND_DISCRIMINATING_TESTS.md)。新增内容覆盖控制投影预计算、末端依赖裁剪、动态条件中继、门控写回、双模态采样与decoder。原研究编号和历史结论保留。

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
| [H3 · 执行机制总复盘](05G_H3_EXECUTION_MECHANISM_REVIEW.md) | 固定原编码、行身份与 position IDs，沿 12 个阶段定位改动 | 区分请求准备与循环；区分可逆布局、路由摘要、实际核近似及后续传播 |
| [H3 · 输入](02B_H3_INPUT_AND_LOOP.md)及[联合读取](05B_H3_SINGLE_STREAM.md) | 加一句“过灯时鸣笛”，单独替换音频或视频 | 本层直接读取、下一层经文字中转、下一步经采样保留是三个观察点 |
| [H3 · 稀疏与 RoPE](05C_H3_SPARSE_ROPE_TRANSFER.md) | 同一层入口与候选名单固定，分别恢复各来源份额和组内读出 | 区分分母变化、内容损失及其交互，并核对位置等价操作 |
| [H3 · 功能稳定与响应诊断](05D_H3_FUNCTIONAL_SPARSE_METHOD.md) | 当前值与跨模态边固定，改变条件和 VV 块门 | 观察后续有向响应，区分选边误差与表示适配，六项合成验证已运行 |
| [H3 · 原生边界重构与残差精算](05E_H3_NATIVE_BORDER_COMPLETION.md) | 固定原始 Q/K/V，用真实模态行列重构 VV 基底 | 四角交互、小字典跨块共享、共同分母与误差界；五组数学验证及必要反例已运行 |
| [H3 · 原生坐标、布局与张量积候选](05F_H3_NATIVE_GEOMETRY_AND_LAYOUT.md) | 先固定原 Q/K/V、逻辑边与位置，再分开考察评分摘要与内容投影 | 独立 Q/K 置换、条件成立时的满矩阵秩/低分离秩与完整 Value 收缩；两个合成 oracle 和平滑 RMS 反例分别登记 |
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

当前先沿 [05G 的执行链](05G_H3_EXECUTION_MECHANISM_REVIEW.md)核对原输入、Norm、位置与共同分母，再用真实字段检验各类摘要或重构的额外假设。可逆布局、仅用于评分的 Key 摘要、原生行列补全和实际张量积读出分别建立证据，不能由合成结构直接决定真实 H3 的适用范围。Wan 的既有计算流程继续作为机制对照；这里的红车与喇叭场景用于推导与设计配对，实际声画响应需要生成实验。

- [阶段机制回顾与继续学习位置](MECHANISM_REVIEW.md)：本阶段统一笔记、公式、边界、主MAC重算、既有实验索引。
- [研究机会优先队列](RESEARCH_PRIORITY_QUEUE.md)：近期学术研究、确定性工程、长期战略储备分别排序；不是执行授权。
- [机制位点—文献—效果矩阵](MECHANISM_LITERATURE_MATRIX.md)：逐篇记录信息读取点、干预点、作用机制、实际缩减的计算域、作者效果和证据范围；补足G14高影响竞争边界。 [旧文献清查台账](LITERATURE_AUDIT_20261211.md)保留。

## H3 按执行位点阅读

| 所在范围 | 机制阶段 | 进入哪篇讲义 |
| --- | --- | --- |
| 请求准备 | 原信号与目标噪声、原 token、角色和坐标 | [02B 输入与循环](02B_H3_INPUT_AND_LOOP.md)，[05G §2](05G_H3_EXECUTION_MECHANISM_REVIEW.md#2-一个模态有自己的几何具体指什么) |
| 每次前向与每层 | 输入投影/refiner、AdaLN、QKV、每头 QK-Norm、原 RoPE | [05B 联合读取](05B_H3_SINGLE_STREAM.md)，[05G §3](05G_H3_EXECUTION_MECHANISM_REVIEW.md#3-进入一层后哪些信息在哪里相遇) |
| 可选执行插入 | 原 row 重排、逻辑分组、摘要评分与路由 | [05F 布局](05F_H3_NATIVE_GEOMETRY_AND_LAYOUT.md)，[05G §5–6](05G_H3_EXECUTION_MECHANISM_REVIEW.md#5-4文本-64左右-64原-token-与执行分块的核对) |
| 联合核与读出 | 共同分母、删边、背景核与精算替换 | [05C 误差与 RoPE](05C_H3_SPARSE_ROPE_TRANSFER.md)，[05E 边界重构](05E_H3_NATIVE_BORDER_COMPLETION.md)，[05G 候选位点表](05G_H3_EXECUTION_MECHANISM_REVIEW.md#8-将-05d05e05f-按作用位点重新组织) |
| 层间与步间传播 | WO、门控残差、SwiGLU、输出头、采样和解码 | [06B 逐行写回](06B_H3_FFN.md)，[05D 功能诊断](05D_H3_FUNCTIONAL_SPARSE_METHOD.md)，[05G §9](05G_H3_EXECUTION_MECHANISM_REVIEW.md#9-输出头采样闭环与解释性结论的适用范围) |

原输入几何回答“这些 row 从哪里来、各自位于何处”；近似方法还须回答“在当前层头中，这些 row 的内容交互是否具有可利用结构”。[05G 的证据登记](05G_H3_EXECUTION_MECHANISM_REVIEW.md#11-已经得到什么证据真实-h3-还缺什么)分开列出源码、严格推导、合成验证和待真实 H3 的问题。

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
| 07 | 全层栈、跨层/跨步变化与闭环生成 | [完整楼层图](07_WAN_H3_COMPLETE_TOWERS.md)、[Wan 续讲](07A_WAN_WHOLE_MODEL.md)、[H3 续讲](07B_H3_WHOLE_MODEL.md)已贯通结构；真实层功能与历史研究谱系继续按证据归位 | 把干预接到具体参数、残差版本与采样状态 |

[信息依赖分解](03_INFORMATION_DEPENDENCY.md) 是贯穿上述节点的分析方法，不取代学习顺序：对象与轴 → 真实执行 → 直接及传递依赖 → 数学交互与可利用性质 → 研究机会 → 文献与实际成本。固定信息、提前可知调度、在线动态状态和历史观测分别处理。学习与研究排序是两个独立入口。

## 从这里已经能够推导哪些研究机会？

[研究机会总索引 R01–R10](RESEARCH_OPPORTUNITIES.md) 保留历史编号和推导，[12月12日排序](RESEARCH_PRIORITY_QUEUE.md)保留原阶段判断；[12月15日整模型排序](08E_RESEARCH_PRIORITY_AND_DISCRIMINATING_TESTS.md)是本轮决策视图，原始推导仍可回溯。优先级首先按优化潜力、计算覆盖和研究拥挤度，之后考虑实施成本；12月12日曾将R05全域、R04/R03c/R10跨层推广列在前面；本轮加入H3直接近邻后按新表判断，不改变学习主线。

## 证据根

- [FFNDS 原计算图 G0–G6（固定版本）](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/docs/98_端到端计算图与证据注解_20261025.md)
- [研究导航](../RESEARCH_NAVIGATION.md)、[发现图谱](../EXPERIMENT_FINDINGS_ATLAS.md)
- [旧完整发现谱系](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/research/EXPERIMENT_FINDINGS_ATLAS.md)
- [算子与张量分析 skill](../../.agents/skills/operator-tensor-analysis/SKILL.md)

第四至六讲的实验采用合成张量，运动场景用来提出问题。部署配置和现有实验证据保持原样。文献查证范围与访问限制见清查台账。



