# 从注意力内部计算图连接研究谱系

**范围与证据。** 本文连接 2026-12-04 审计中的 25 篇主论文，以及 FlashAttention、SageAttention 两个已部分核读的支持节点。仓库依据固定为 `7e683d999e0f03328e310d1b02a70a02d0069b98`。论文机制、实验范围和版本来自原有原文审计；本文新增的是按计算依赖组织的关系、显式数学推导和对 FFNDS 实际接口的映射。它们分别标为“论文明确组成/扩展”“论文实验比较”“本次机制类比”“本次推导”，不将机制相似写成历史继承。

机器可连接数据见 [attention_lineage.json](attention_lineage.json)。每个方法都有 `properties → observable_features → decision_time → interventions → compensation → state/cost → error_target`，原有速度和质量通过 `literature_id/result_id/config_id` 连接 [结果行](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261204/RESULT_ROWS.csv)、[逐项指标](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261204/MEASUREMENTS_LONG.csv) 和 [配置](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261204/CONFIGURATIONS.json)。本次没有重新跑生成模型，也不把不同配置的速度极值与质量极值拼成同一结果。

## 1. 先确定被压缩的作用，再讨论“稀疏、低秩、缓存”

同一个词可能指向不同计算对象。Token2Tile 的低秩目标是 **Q/K 双线性 logit**；RoLA 用 **低秩非线性特征生成线性 attention 支路**；MonarchRT 用结构因子近似 **归一化 attention 矩阵**；SparsePR 的输出自然落在探针残差张成空间，默认并没有显式 SVD 截断。这四者在计算图上不是同一个低秩位置。[Token2Tile][L126] Sec3；[RoLA][L117] §4；[MonarchRT][L120] §2.1–2.2、§8；[SparsePR][L127] Sec4。

同样，DFSAttn/HEART 复用支持索引，DecoupAttn 复用质心结构并对当前 K 重分配、重算当前 K/V 统计；FFNDS J11 后段运输遗漏质量和标准化尾部，再用当前探针观测净残差。缓存对象改变了哪些量仍是当前的，也改变误差从哪里进入。不能把三者归成“复用旧 attention 输出”。[DFSAttn][L26] §5；[HEART][L122] §4.2；[DecoupAttn][L124] Sec4；[仓库实际计算图](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/docs/method/COMPUTATION_GRAPH.md)。

### 1.1 当前请求中的实际主路径

下图的 Q/K 是投影后、归一化后再施加 RoPE 的结果。`support` 是索引/决策支路；它可能让一部分项 exact、一部分近似，并不总意味着剩余项置零。`weight operator` 节点允许 Monarch 等算法用结构因子表示作用，而不物化完整 attention 矩阵。

```mermaid
flowchart TB
    X["当前块输入与时间调制"] --> QKV["Q/K/V 投影"]
    QKV --> Pos["Q/K norm → RoPE"]
    Pos --> L["QK logits"]
    Pos --> Router["特征、预算与支持决策"]
    History["离线参数或历史状态"] --> Router
    Router --> Z["分母 Z 与权重表示"]
    Router --> N["value 加权分子 N"]
    L --> Z
    L --> N
    QKV --> N
    Z --> O["head 输出与残差校正"]
    N --> O
    Probe["当前全键 probes"] --> O
    O --> WO["拼头与 Wo"]
    WO --> R["gate 与 self residual"]
    X --> R
    R --> C["cross-attn 与残差"]
    C --> U["FFN norm 与调制输入 U"]
```

这与 FFNDS `WanTransformerInfer` 的调用顺序一致：自注意力恢复器交回的是逐头响应，`self_attn_o` 由外层执行；随后有门控、第一次残差、交叉注意力，再形成 FFN 的真实输入。因而 attention 的“探针精确”只约束同一当前 Q/K/V 下该算子被观测行，不能直接推出 FFN 输入或块出口精确。[COMPUTATION_GRAPH.md](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/docs/method/COMPUTATION_GRAPH.md)，单层中有哪些计算被替换；[DERIVATION.md](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/docs/method/DERIVATION.md)，两种恢复怎样共同影响块出口。

旧图中的 `T10/G17` 是粗粒度研究入口，其中 `G17` 实为 cross-attn residual update；它只与本图 self-attn 的下游接口相邻，不能当作 QK、softmax 或 head 输出的等价节点。JSON 因此新增语义节点，保留旧锚点关系而不覆盖旧语义。

### 1.2 不同介入点改变的对象

| 介入点 | 可被改变的对象 | 对输出的主要通道 | 代表节点 |
|---|---|---|---|
| Q/K/V 与数值格式 | 投影权重、表示精度、量化尺度 | 既改 logit，也可改 value 内容 | SageAttention3；Turbo/Spark/Jet 的低比特线性层 |
| 位置与特征 | RoPE 顺序、非线性映射、时空布局 | 改可表示的相关性或近似器几何 | RoLA；MonarchRT；DFS/Veda |
| 支持决策 | query-key 对、块、簇、预算、刷新时机 | 改 exact 集合与剩余近似责任 | SVG2、HEART、ALLOT |
| 分母/分子近似 | 概率质量、加权 value 和 | 归一化尺度与输出方向耦合 | EAR、PISA、Decoup、Token2Tile、InstaGen |
| head 输出校正 | 稀疏结果到全键结果的残差 | 直接修复输出作用，未必显式恢复 attention map | SparsePR、J11；学习混合支路 |
| 模块帧边界 | 哪些视频帧执行模块、哪些插值 | 改整段 latent feature；可能覆盖 FFN | FIS-DiT，不能强行安放在 Wo 前 |
| 执行与通信 | tile 排列、分片、rank 负载、融合 | 数学不变或受数值次序影响；SASA 另改支持 | FlashAttention、FVAttn RLB/Overlap |
| 训练与轨迹 | 权重、噪声区段、NFE、教师目标 | 改整个被执行函数及误差传播 | Sparge2、CrossDistill、Turbo/Spark/Jet |

## 2. 方法—特性—观测—介入位置

下表刻意允许一篇论文跨多个节点。论文的具体训练状态、额外状态、成本和误差目标逐项保存在 JSON；“免训练”不表示没有离线校准，也不表示底座没有先前蒸馏。

| 方法与固定版本 | 利用的特性、当前可观测量 | 决策与介入 | 补偿/下游接口 |
|---|---|---|---|
| [SLA][L27] v2 | 块概率集中；均值池化 Q/K | 重要/边缘/极小块分流；适配权重 | sparse softmax＋学习线性支路；经 Wo 传播 |
| [SLA2][L111] v2 | 可学习块可分性；QAT 精度容忍 | 训练 SoftTop-k、推理 hard Top-k；逐 query alpha | 学习线性/稀疏融合；alpha 不自动等于尾部 mass |
| [TurboDiffusion][L112] v1 | 稀疏、低比特、少步可组合 | SLA＋SageAttention2++；INT8 线性；rCM | 多处训练和系统改变；不以 attention 核解释总加速 |
| [SpargeAttention2][L113] v2 | mass 覆盖与最少块数兼顾 | Top-k 下限＋Top-p；dense velocity 蒸馏 | 通过权重适配修复；velocity 蒸馏本身不减少 NFE |
| [SageAttention3][L114] v3 | 可控数值误差和 tensorcore 吞吐 | FP4 QK/PV、P 两级缩放；支持仍 dense | 量化数值误差；推理免训练与 SageBwd 分开 |
| [VSA][L115] v5 | 视频 cube 局部性；粗 Q/K 统计 | coarse attention 选细块；可训练适配 | coarse 输出也门控参与结果；v5 另有 Sparse-Distill |
| [SparkDiffusion][L116] v2 | 稀疏作用、轨迹、低比特可联合适配 | RoLA＋CrossDistill＋FP8/融合 | 局部损失与终端漂移可分离；按同 checkpoint 配性能 |
| [RoLA][L117] v3 | 低秩特征中的位置表达与全局混合 | 非线性映射后 RoPE；当前全局 KφᵀV | RMSNorm/gate 与稀疏支路融合；不是跨步冻结摘要 |
| [CrossDistill][L118] v2 | 高低噪区段承担不同训练目标 | 高噪 PCM、低噪 DMD、crosspoint | 轨迹/分布层干预，未直接操作 attention 支持 |
| [JetDiffusion][L119] v1 | cube 稀疏、NVFP4、阶段训练 | VSA 式选择＋低比特核＋少步 | 重建/ODE/DMD 联合适配；selector 相似不证明粗输出同构 |
| [MonarchRT][L120] v1 | attention 矩阵的时空对齐结构 | A=softmax(QKᵀ) 的 Monarch 因子及 tiled 细化 | 因子依次作用 V；并非 logit 投影或 hard block drop |
| [FVAttn][L121] v1 | 当前 mask 带来 rank 负载不均 | mask 后 RLB；SASA 填充；通信重叠 | RLB/Overlap 主要改执行；SASA 真正增加 exact 支持 |
| [DFSAttn][L26] v1 | 时空局部性与多步支持稳定 | Hilbert、分层池化评分、mask 复用；QK/RoPE 快核 | 当前 QKV 上选区计算；4 步配置禁用 mask reuse |
| [HEART][L122] v2 | head 异质性；相对刷新锚点的 Q/K 漂移 | TMR 刷新；频谱 velocity 校准 EBC/ILP | 改预算/支持时效；目标不是终端 latent 或 motion 角 |
| [Veda][L42] v1 | mean 丢峰；头级时空 tile 几何 | Avg⊕Max⊕Min→learned MLP；Top-k；离线 tiling | row-KL 与 backbone 微调；不是免训练统计路由 |
| [FIS-DiT][L35] v2 | 视频帧的特征连续性 | 交错 anchor 帧执行模块，其余插值；末步 dense | 模块输出层插值；可能改 attention 与 FFN 两处 |
| [ALLOT][L123] v1 | 局部误差传播增益、层步敏感度异质 | velocity probes＋pixel window 校准＋实测延迟预算 | 继承底层算法；density cutoff 会改变原阈值自适应 |
| [DecoupAttn][L124] v1 | exact 支持与语义补偿可分开设计 | 固定位置 exact 块；centroid 全键基底；重分配当前 K | 同一 N/Z 校正；Wo 误差乘终端 latent 敏感度 |
| [InstaGen][L125] v1 | heavy keys＋可采样 tail；执行共享性 | exact heavy＋组共享 PPSWOR | actual-key HT 分子/分母；比值无偏并不成立 |
| [Token2Tile][L126] v1 | logit 低维、簇同质性、tile 规则性 | 在线低秩；per-query 选择；query-cluster union | 每 query centroid tail 统一 N/Z；union 增加执行密度 |
| [SparsePR][L127] v2 | 当前残差可由有限 dense 行预测 | 当前 64 个全键 query probes；weighted affine ridge | head 输出残差；默认无独立输出 SVD 截断 |
| [SVG2][L128] v4 | 语义簇使重要关系集中到块 | Q/K 独立聚类；centroid Top-p；variable blocks | 无 discarded-tail 补偿；保持质量 mass 不等于保持输出 |
| [SVG-EAR][L129] v2 | 块近似残差收益可优于只按质量选块 | normalizer 近似稳定下 exp-logit 误差/成本排序 | centroid K/V 尾部进入共同 softmax |
| [PISA][L130] v5 | 块内 logit 变化可展开、全局一阶统计 | covariance-aware 选择 exact 块 | 零阶＋一阶 Taylor 覆盖尾部，未把全部近似块置零 |
| [Sparse Attention Survey][L131] v1 | 支持、辅助机制、系统是独立描述维度 | 分类与评估组织 | 无本论文自有速度/质量实测，不能作新方法基线 |

## 3. 支持误差、尾部质量与 value 方向是同一条因果链

以下固定视频、去噪步、层和头。令 $i,j$ 为 query/key 的时空 token，$a$ 为 value 通道。视频帧轴与去噪步轴分开；

$$
z_{ij}=\exp(q_i^\top k_j/\sqrt d),\quad
Z_i=\sum_jz_{ij},\quad N_{ia}=\sum_jz_{ij}v_{ja},\quad O_{ia}=N_{ia}/Z_i.
$$

这些是实数公式；稳定 kernel 可以减去每行最大值再计算。下面前两个关系是代数恒等式，不依赖任何论文的经验结论。

### 3.1 丢弃质量只给出误差的一个因子

令 $S$ 为 exact/保留支持，$R$ 为其补集，$m_R=Z_R/Z$，$O_S=N_S/Z_S$，$O_R=N_R/Z_R$。当两部分质量都非零时，

$$
O=(1-m_R)O_S+m_RO_R,
\qquad O_S-O=m_R(O_S-O_R).
$$

因此，同样的 retained mass 可以对应完全不同的输出误差。若尾部与选区的加权 value 均值相同，即使尾部 mass 大，截断后输出仍相同；若两者相差很大，小 mass 也会产生相对重要的作用。若已有所有 value 范数上界 $M$，才可进一步给出 $\|O_S-O\|\le2m_RM$ 这样的绝对界。它仍未经过 Wo/gate，不能直接变成最终运动方向保证。

这把 SVG2/Top-p 的质量覆盖、HEART 的时效控制、Veda/Token2Tile 的更精细选择与补偿方法连接起来：选择器实际要留下什么，取决于后面能补什么。把路由与补偿分别按单独的误差排行后直接组合，未必得到联合最优。

### 3.2 分母质量误差与分子方向误差不可拆开优化

若某方法形成 $\widehat Z=Z+\Delta Z$、$\widehat N=N+\Delta N$，且 $\widehat Z\ne0$，则

$$
\boxed{\widehat O-O=\frac{\Delta N-O\Delta Z}{Z+\Delta Z}.}
$$

决定输出的是中心化组合 $\Delta N-O\Delta Z$。仅让分母更准可能不改善输出；当分子和分母误差方向相配时，两者可以抵消。最简单的校验例子是所有 $v_j=c$：任何满足 $\widehat N=\widehat Zc$ 的一致估计都给出精确输出，即便 $\widehat Z$ 本身不准。

DecoupAttn、SVG-EAR、PISA、Token2Tile 的解析/矩估计，以及 InstaGen 的实际键采样，都可在各自合法条件下放入这个共同 N/Z 接口。SLA、SLA2、RoLA 的学习输出混合则应在输出层比较；不能凭“线性补偿”把 gate 或 alpha 硬解释成真实遗漏概率。[DecoupAttn][L124] Sec4；[SVG-EAR][L129] Sec4；[PISA][L130] Sec3；[Token2Tile][L126] Eq7；[InstaGen][L125] Sec4；[SLA2][L111] §4/6；[RoLA][L117] §4。

### 3.3 补偿存在时，exact 支持应消除近似残差

考虑一个逐键或逐块的廉价基底 $(\widetilde n_j,\widetilde z_j)$，然后在选择集合上改用 exact 项：

$$
\widehat N=\sum_j\widetilde n_j+\sum_{j\in S}(n_j-\widetilde n_j),\quad
\widehat Z=\sum_j\widetilde z_j+\sum_{j\in S}(z_j-\widetilde z_j).
$$

exact 预算买到的是对**基底误差**的消除。一个质量大的块若已被基底很好表达，继续 exact 化的边际收益可以很小；一个质量不最大的块若包含独特的 value 方向、簇内 logit 波动或几何失配，边际收益可能更大。这个推导解释了 mass routing 与 error-aware routing 的不同目标，也解释 DecoupAttn 将位置 exact 支持和语义补偿分开设计的动机。它不是所有情况下 error-aware 一定更优的实测结论。[SVG-EAR][L129] Sec4；[DecoupAttn][L124] Sec4；[PISA][L130] Sec3。

若进一步把一个簇内 $k_j=\bar k+\delta k_j$、$v_j=\bar v+\delta v_j$ 展开，零阶 centroid 项只保存均值和计数；一阶项出现 $q^\top\delta k_j$ 与 $\delta v_j$ 的相关作用。由此可把“质心均值”“PISA 的一阶统计”“直接实际键采样”理解为保留不同阶数或不同形式的尾部信息。具体近似是否有界仍要检查块内波动、归一化稳定性和统计替代条件，不能把这一机制图当作普适精度顺序。

### 3.4 采样无偏停在哪个节点

InstaGen 的 HT 分子和分母可以分别无偏，但一般有

$$
\mathbb E[\widehat N/\widehat Z]\ne\mathbb E[\widehat N]/\mathbb E[\widehat Z].
$$

当相对分母扰动小且所需矩存在时，二阶展开给出

$$
\mathbb E[\widehat O]-O
\approx\frac{O\,\operatorname{Var}(\Delta Z)-\operatorname{Cov}(\Delta N,\Delta Z)}{Z^2}.
$$

这不是论文报告的实测偏差量，只是解释“分别无偏为什么不够”的推导。组共享采样还会把不同 query 的误差关联起来；它提高 tile 可执行性，同时改变误差的空间相关结构。是否改善或损伤运动，需要在后续传播和具体视频指标上测量。[InstaGen][L125] Secs3–4、Algorithm1。

## 4. 几何保持、低秩与硬件 tile 怎样相互约束

### 4.1 排列可以数学等价，排列后的近似未必等价

对 query 和 key/value 做一致重排，并保留位置标识、输出逆置换，dense attention 在实数下不变。若输入已经过 RoPE，仅重排张量行无需把它们当成新的位置重新编码；若在 RoPE 之前重排，原位置必须随之携带。把重排后的数组下标当新时空坐标会改函数。

Hilbert 排列和语义排列的收益来自它们让有限块支持、块统计和 kernel 打包更合适。DFSAttn 的 Hilbert 更贴近视频空间邻域，SVG2 的 Q/K 聚类更贴近当前语义关系；Veda 额外按头选择三维 tiling。三者都通过“哪些真实相互作用被挤进同一块”影响路由分辨率，不能只说成布局优化。[DFSAttn][L26] §5；[SVG2][L128] Sec5；[Veda][L42] Eq5–7。

### 4.2 不同几何保留目标占据不同位置

| 方法对象 | 保留/拟合什么 | 尚未保证什么 | 与硬件的接口 |
|---|---|---|---|
| Token2Tile | 在线 $\|QK^\top-QP_qP_k^\top K^\top\|_F^2$ | 不直接最小化输出、Wo 后误差或视频质量 | per-query 选择先联合成 tile，实际 pair 密度会涨 |
| RoLA | 非线性低秩特征后施加 RoPE 的位置表达 | 不等价于在完整 logit 上做正交投影 | 全局 $K_\phi^TV$ 摘要跨 query 共享 |
| MonarchRT | softmax 权重算子的结构因子、三维轴对齐 | 不是把 $95\%$ attention 元素置零，也非普通全局低秩 | aligned/tiled factors 兼顾表示力与迭代/乘法成本 |
| SparsePR | 当前特征到 probe 残差的仿射回归 | probe 上拟合好不保证所有未观测位置或下游目标 | 加 dense probes、求解和全场读出成本 |

MonarchRT 这里补核了 §2.1–2.2 与 §8：被近似对象是 $A=\operatorname{softmax}(QK^\top)$，迭代优化结构因子后直接作用于 V。因而 JSON 新增 `attn.weight_operator`，避免把它误映射为 logit 低秩压缩。[原文相应章节][L120]。

### 4.3 名义稀疏率不等于可兑现成本

Token2Tile 的单 query budget 与 query-cluster union 后的执行密度不同；SparsePR 的执行密度要包括全键 probes；PISA 的被近似块仍支付矩统计与读出；Monarch 的因子参数比例不等于 pair 保留率。FVAttn 则表明，即使总工作量相同，rank 最慢路径也会改变总延迟；SASA 利用空闲量增加 exact 块，反过来改变质量。[Token2Tile][L126] Sec3、AppendixB；[SparsePR][L127] Sec4；[PISA][L130] Sec3；[MonarchRT][L120] §4；[FVAttn][L121] §3.2–3.4。

因此，图上需要同时保存理论作用规模、实际执行支持、额外统计/探针、数据搬运和设备关键路径。FlashAttention 的贡献是同一 exact 函数的 IO/tile 执行；Sage 的贡献是数值格式与硬件吞吐；把它们与支持删减都只标“attention 加速”会丢失可组合条件。[FlashAttention][L133] 正式摘要；[SageAttention][L132] 已核支持表；[SageAttention3][L114] §3。

## 5. “缓存”按生命周期与当前重算量拆开

| 工作/状态 | 缓存或共享的对象 | 当前仍重算什么 | 陈旧状态可能造成什么 | 证据与范围 |
|---|---|---|---|---|
| FlashAttention 流式统计 | 当前调用每 query 的最大值、分母、分子 | 新 key tile 的贡献 | 不是跨步旧函数近似；有限精度归并次序可能不同 | 支持文献摘要＋下文数学展开 |
| RoLA 全局摘要 | 同一次调用的 $K_\phi^TV$ | 当前特征与全 query 读出 | 不能不经验证延用到下一去噪步 | §4 |
| DFSAttn | mask/支持索引 | 当前 Q/K/V 与保留块 attention | 支持陈旧；4 步配置禁用该复用 | §5、AppendixC.2 |
| HEART TMR | 最近刷新 pooled Q/K 与 mask | 当前 pooled Q/K、漂移、选区 attention | 诊断只看到被池化的漂移；未直接观测全部遗漏 value 变化 | §4.2 |
| Decoup Reassign Cache | 质心结构/参考中心与离线计划 | 当前 keys 的归属、当前 K/V 簇统计 | 结构陈旧，不等于冻结历史输出 | Sec4；官方实现审计 |
| Token2Tile R4 | 原文登记一次 refresh＋三次 reuse | 现有审计未完整登记每个缓存字段 | 本文保留 NR，不能臆断复用对象 | AppendixB、TableA4；8 步实验 R1 |
| SparsePR | 当前调用特征与 probe residual | 当前 full-key probe、回归系数、输出 | 有限观测推广误差；没有据审计假设跨步 tail cache | Sec4–5 |
| J11 0→1 | 路由 | 当前选区响应、当前全键 P64、OUT-ABS 回归 | 旧路由的支持误差；无历史 tail 运输 | 仓库计算图/推导 |
| J11 2→3 | 路由、mass、中心化 tail、anchor 设计 | 当前 QKV、V 均值/尺度、全键 P64、设计差回归 | mass 漂移、tail 漂移、量化/读出误差 | 仓库计算图/推导 |

对不相交 key tiles A/B，在同一当前 Q/K/V 下定义各自最大值 $m_A,m_B$ 及按本地最大值缩放的 $Z_A,N_A,Z_B,N_B$。则

$$
m=\max(m_A,m_B),\quad
Z=e^{m_A-m}Z_A+e^{m_B-m}Z_B,\quad
N=e^{m_A-m}N_A+e^{m_B-m}N_B.
$$

这个恒等式说明为何 tile 统计能精确合并，也说明其适用边界：下一去噪步若 Q/K/V 改变，旧统计不再自动代表当前函数。跨步缓存都必须说明何种状态近似稳定、哪些量重新观测、在哪里修正漂移。

## 6. 误差目标沿 Wo、门控和轨迹向下游变化

### 6.1 head 输出 L2 与残差通道 L2 不同

将各头误差拼成行向量 $\varepsilon_i$，令当前门控为 $g_i$。在同一输入下，尚未进入交叉注意力时，

$$
\delta x_i=\varepsilon_i W_o\operatorname{diag}(g_i),\qquad
\|\delta x_i\|^2=\varepsilon_iG_i\varepsilon_i^\top,\quad
G_i=W_o\operatorname{diag}(g_i^2)W_o^\top.
$$

这是固定 gate 接口上的精确线性关系。$G_i$ 通常含跨头项与通道各向异性；单独压低每头欧氏误差，并不保证拼头、投影后同幅改善。DecoupAttn 的局部误差在 Wo 后测量，因而与纯 attention-map 或 head-output MSE 的排序可能不同；HEART 又走到单次 DiT 的频率加权 velocity 节点。[DecoupAttn][L124] Sec4.2 Eqs10–12；[HEART][L122] §4.3 Eq7。

### 6.2 多层多步预算的可分性是近似条件

对终端目标 $y$，一阶传播写作 $\delta y\approx\sum_uJ_u\varepsilon_u$。它的平方包含

$$
\sum_u\|J_u\varepsilon_u\|^2+
2\sum_{u<v}\langle J_u\varepsilon_u,J_v\varepsilon_v\rangle.
$$

ALLOT 用单 cell velocity 误差与 sparse-window 的最终 pixel MSE 建可分代理，并以实测 attention latency 为预算；Decoup 用 Wo 后局部误差乘终端 latent 敏感度。它们的实测节点、预算约束和消去交叉项的近似不同。不能将两者改写成直接求解完整轨迹终端 L2 的精确全局最优。[ALLOT][L123] Eqs1–5、Sec4.2–4.4；[DecoupAttn][L124] Eqs10–12、AppendixA.7/A.10。

对于运动相关指标，尚须说明其读出依赖哪些空间/时间方向。PSNR、LPIPS、VBench Motion Smoothness、人工 Motion Quality、逐片光流方向角都处在不同目标层；未报告某一项只记 NR，不能以另一个指标替代。既有审计已经登记不少论文的运动分项与失败样例，因此研究空缺需要限定到特定模型、四步专家调度、干预及方向验收协议。[指标与协议](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261204/METRICS_AND_PROTOCOLS.md)。

## 7. 与 FFNDS J11 的具体接口连接

这里是**机制对照，不是历史继承或同等效果结论**。J11 的实际路径提供了把上述研究落在同一个计算图上的明确支点。[DEFINITION.md](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/docs/method/DEFINITION.md)；[DERIVATION.md](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/docs/method/DERIVATION.md)。

### 7.1 前段是支持复用＋当前输出残差观测

0→1 段只保存路由；命中步使用当前 Q/K/V 重算选区归一化响应。当前 P64 queries 访问全部当前 keys/values；OUT-ABS 由当前选区响应生成设计矩阵，以 P64 的全键结果减基准拟合残差，再覆写探针。它与 HEART/DFS 在“复用支持”节点相邻，与 SparsePR 在“当前全键 query probes→输出残差回归”节点相邻。两组相似关系位于不同节点，不能把 J11 全部归入其中一个方法族。

### 7.2 后段明确分开 mass 漂移与中心尾部漂移

为避免与本文分母 $Z$ 混淆，记 J11 原文的选区输出 $Z_s$ 为 $S_s$。后段基准为

$$
B_3=(1-\rho_2)S_3+\rho_2\mu_3+\bar C_2\odot\sigma_3.
$$

在固定支持、有效尺度通道并忽略舍入时，仓库已有恒等式变为

$$
O_3-B_3=(\rho_3-\rho_2)(\mu_3-S_3)
 +(C_3-\bar C_2)\odot\sigma_3.
$$

它将历史稳定性拆成两个有不同预测的机制：遗漏概率质量是否变了，以及经过当前 value 平移/缩放后，遗漏作用的方向结构是否仍可运输。P64 观测的是两者相加后的净残差，不能仅凭回归后的某项变化判断唯一病因。J11 的 P64 也使用解码后的 attention 历史构造基准；FFN 为历史输入单留精确 probe 副本是另一个接口。[中心化历史与读出](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/docs/method/DERIVATION.md)。

这比把 Decoup 的“重算当前簇统计”与 J11 的“历史标准化尾部运输”都称为 centroid cache 更准确。前者以当前 K/V 为统计内容，后者主动采用历史作用近似；两者对 temporal drift 的敏感路径不同。

### 7.3 联合 FFN 时，attention 误差不独立

以相同块输入 $x$ 比较，令 $b(x,O)$ 为 attention 投影、门控、残差及 cross-attn 后的状态，$u(x,O)$ 为 FFN 的 norm/modulation 输入。仓库的精确加减分解是

$$
\widehat T(x)-T(x)=
[b(x,\widehat O)-b(x,O)]
+g_{\rm ffn}\odot[F(\widehat u)-F(u)]
+g_{\rm ffn}\odot[\widehat F(\widehat u)-F(\widehat u)].
$$

前一项是进入 FFN 之前的传播，中间项是原生 FFN 对输入改变的响应，最后一项才是恢复器在自己实际输入上的局部误差。这个关系要求联合审计保留真实输入轨迹，也要求输出方向、门控投影和 cross-terms 能追溯到节点；它不支持把两个单模块 L2 相加当作联合成片误差。[DERIVATION.md](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/docs/method/DERIVATION.md)，两种恢复怎样共同影响块出口。

## 8. 历史关系与机制类比分别登记

### 8.1 原文明示的组成、扩展或实验依托

| 关系 | 可写到的强度 | 来源 |
|---|---|---|
| SLA → SLA2 | 同一命名方法家族中的可学习路由/QAT 扩展，版本独立 | SLA2 §4/6 |
| SLA＋SageAttention2++ → Turbo | 明确组成 SageSLA；不是 SageAttention3/SLA2 | Turbo §1.1 |
| RoLA＋CrossDistill → Spark | 明确组成补偿与轨迹训练部分 | Spark 方法；CrossDistill §3.1 |
| VSA 式 cube selector → Jet | 已核其选择器家族；不推出完整粗输出融合相同 | Jet 机制审计；Table2/7/A.10 |
| SVG2 → HEART 实例 | 在该稀疏后端上加刷新/预算；另有 XAttention | HEART §4.2–4.3、协议 |
| SVG2 等 → ALLOT 实例 | 在既有排序/核上分配预算，接口语义可能改动 | ALLOT Sec4、Table2 |
| Sparse-VideoGen 快速 QK-Norm/RoPE 核 → DFS | 明确系统集成；不将全部加速归因于 Hilbert | DFS §5、实现设置 |
| SVG2/SVG-EAR ↔ InstaGen | 主表实验比较；比较对象不是自动的继承父节点 | InstaGen Table1 |

### 8.2 本次提出的机制连接

| 连接 | 共同依赖 | 必须保留的差异 |
|---|---|---|
| SVG2 ↔ EAR ↔ PISA ↔ Decoup | exact 支持和近似责任怎样分配 | 质量排序、误差排序、Taylor 统计、位置/语义解耦各不相同 |
| Decoup ↔ Token2Tile ↔ InstaGen | 分子/分母尾部信息 | all-key centroid correction、per-query centroid、actual-key 随机估计 |
| Veda ↔ Token2Tile | 高分辨率选择与规则 tile 之间的折中 | 离线学习特征/tiling 与当前 logit 低秩拟合 |
| DFS ↔ SVG2 ↔ Monarch | 三维/语义几何与可执行结构 | 空间排列、语义排列、归一化矩阵结构因子 |
| HEART ↔ ALLOT ↔ Decoup | 异质敏感度与预算 | 频谱 velocity、终端 pixel、终端 latent＋Wo 的测量节点 |
| FVAttn ↔ ALLOT | 算力分配受成本约束 | 在线 rank slack 与离线层步 latency budget |
| SparsePR ↔ J11 | 当前 full-key query probe 监督输出残差 | 当前仿射回归与分段历史运输、设计差、INT8 缓存 |
| SLA/RoLA/VSA ↔ analytic tail 方法 | 用低成本支路保留被粗化作用 | 训练后函数改变与固定权重 N/Z 估计不能混同 |

这些边是组织问题空间的分析关系，没有提出时间优先权、新颖性认定或互相引用证据。JSON 的 relation type 保存这个边界。

## 9. 从谱系导出的可辨识研究问题

以下是待检验问题，不是已验证的新算法。每一项都同时保留质量终点与实际成本，使“更好的近似”能连到用户关心的整片收益。

| 待区分机制 | 最有区分力的固定条件与干预 | 需要同步记录的质量信息 | 需要同步记录的加速信息 |
|---|---|---|---|
| 质量覆盖不够，还是 tail value 方向不同 | 固定当前 QKV 与实际支持；分别给 oracle mass、oracle tail 均值，观察各自误差变化 | $m_R$、$\|O_S-O_R\|$、head/Wo/gate 后误差、终端及运动指标 | 当前选区、统计、oracle/实际替代成本分开；oracle 只诊断 |
| 路由与补偿是否互相适配 | 固定预算与执行 pair 数，交换 selector×compensator，记录真正联合项 | compensated residual、normalizer error、value 方向与最坏片 | 路由、补偿、tile padding、总 attention/DiT/全请求时间 |
| 陈旧支持还是陈旧作用 | 固定后段当前 QKV，分别刷新 mask、mass、标准化 tail；不要只移除全部补偿 | mass drift、tail drift、probe 留出误差、方向性下游传播 | 每种刷新成本、缓存读写、峰值状态大小 |
| 局部 L2 还是下游度量更相关 | 同一误差样本分别在 head、Wo、gate、velocity、终端读出；保留 cross-head/cross-step 项 | 各目标排序一致性、方向夹角、终端 motion 失效案例 | offline probes/calibration 费用与在线预算收益 |
| 更细路由是否被硬件 union 吃掉 | 固定 nominal budget，比较实际支持、query union 与 tile 形状 | 同执行密度的质量；同质量的执行密度 | pair 数、tile 利用率、routing kernels、rank critical path |
| 抽样保护尾部是否减小方向偏差 | 固定 exact 支持与期望样本量，比较独立/组共享样本和 centroid/probe 基底 | N/Z 协方差、跨 query 误差相关、seed 方差、运动方向 | 共享采样带来的打包收益、gather/权重和核耗时 |

当前证据没有给出跨论文通用的 PSNR、运动角或 VBench 合格线。未来验收应将作者原判据、项目指定阈值和本次诊断分栏保存。任何新运行仍须用相同模型权重、采样/专家调度、几何、精度、硬件、decoder、timing scope 和质量样本配对；具体原结果与缺失项已经保留在原有结果账本中。

## 10. 来源索引与复查入口

下表链接固定版本，并保留本次映射所用的章节。完整作者、会议、实验表、计量标准及状态在 [PAPER_AUDIT_INDEX.json](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261204/PAPER_AUDIT_INDEX.json)、三个原审计分组文件和本目录 JSON 中；本文不重复复制实验数字。

| ID | 论文 | 固定版本 | 方法/证据定位 |
|---|---|---|---|
| L27 | [SLA][L27] | 2509.24006v2 | §4–6；§6 |
| L111 | [SLA2][L111] | 2602.12675v2 | 摘要/§9.3；§4/6 |
| L112 | [TurboDiffusion][L112] | 2512.16093v1 | §1.1–2.2；§1.1 |
| L113 | [SpargeAttention2][L113] | 2602.13515v2 | §4；§5 |
| L114 | [SageAttention3][L114] | 2505.11594v3 | 会议记录；§3/4 |
| L115 | [VSA][L115] | 2505.13389v5 | §2/3.3；版本历史 |
| L116 | [SparkDiffusion][L116] | 2609.23153v2 | Table2; §1 footnote1; §5.1；§3；官方README |
| L117 | [RoLA][L117] | 2609.06712v3 | §4；Table8 |
| L118 | [CrossDistill][L118] | 2609.14725v2 | §3.1 |
| L119 | [JetDiffusion][L119] | 2611.33268v1 | 摘要/Table8/A.13；Table2/7/A.10 |
| L120 | [MonarchRT][L120] | 2602.12271v1 | §5.1–5.2；§4; author project note；Table3/4；本次补核§2.1/2.2：A=softmax(QKᵀ)为被近似对象；§8 Algorithm1/2：L/R交替更新；Figure9 |
| L121 | [FVAttn][L121] | 2607.16190v1 | §4.1, Table1, Table4；§3.2–3.4；§4.1 |
| L26 | [DFSAttn][L26] | 2605.23445v1 | AppendixC.2 Table6；AppendixC.2；§5；Table2/Table6 |
| L122 | [HEART][L122] | 2605.14513v2 | §4.3 Eq7；§4.2/§8.2 |
| L42 | [Veda][L42] | 2605.30325v1 | §4.1 Eq7, §5 implementation；Figure5; Table2；Eq5–6；Table1, Figure7；§5.1 |
| L35 | [FIS-DiT][L35] | 2605.11869v2 | v2 Table1(a)/Table4；v1 §4.1; v2 Table1/5；v2 Tables1–3; §3.2; AppendixC；v2 Table5/AppendixA.2 |
| L123 | [ALLOT][L123] | 2610.29441v1 | Sec4–5; Tables1–4; AppendicesA,E–K |
| L124 | [DecoupAttn][L124] | 2611.05917v1 | Secs4–5; Tables1–2,4–5,7,27–35; code |
| L125 | [InstaGen][L125] | 2611.08610v1 | Secs3–5; Table1; Figures4,6 |
| L126 | [Token2Tile][L126] | 2611.17930v1 | Secs3–4; Tables1–3,A1,A4–A6; AppendixB |
| L127 | [SparsePR][L127] | 2608.18484v2 | Sec4–5; Tables1–4; AppendicesA–D |
| L128 | [SVG2][L128] | 2505.18875v4 | Sec5; Table1; AppendicesB–E |
| L129 | [SVG-EAR][L129] | 2603.08982v2 | Secs4–5; Table1; AppendixD |
| L130 | [PISA][L130] | 2602.01077v5 | Secs3–4; Tables1–2; AppendicesC–E |
| L131 | [Sparse Attention Survey][L131] | 2611.21029v1 | SecsIV,VI–VII; TablesV–VI |
| L132 | [SageAttention][L132] | 2410.02367v6 | 摘要/书目核验；SUPPORTING_BASELINES.md Tables7,8,11 |
| L133 | [FlashAttention][L133] | 2205.14135v2 | 摘要/书目核验；正式会议摘要；下文online-merge式为本次数学展开 |

原分组审计： [训练与低比特](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261204/TRAINABLE_AND_LOWBIT_PAPER_AUDIT.md) · [系统与时空](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261204/SYSTEMS_PAPER_AUDIT.md) · [补偿与路由](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261204/COMPENSATION_AND_ROUTING_PAPER_AUDIT.md) · [支持基线](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261204/SUPPORTING_BASELINES.md)。

[L27]: https://arxiv.org/html/2509.24006v2
[L111]: https://arxiv.org/html/2602.12675v2
[L112]: https://arxiv.org/html/2512.16093v1
[L113]: https://arxiv.org/html/2602.13515v2
[L114]: https://arxiv.org/html/2505.11594v3
[L115]: https://arxiv.org/html/2505.13389v5
[L116]: https://arxiv.org/html/2609.23153v2
[L117]: https://arxiv.org/html/2609.06712v3
[L118]: https://arxiv.org/html/2609.14725v2
[L119]: https://arxiv.org/html/2611.33268v1
[L120]: https://arxiv.org/html/2602.12271v1
[L121]: https://arxiv.org/html/2607.16190v1
[L26]: https://arxiv.org/html/2605.23445v1
[L122]: https://arxiv.org/html/2605.14513v2
[L42]: https://arxiv.org/html/2605.30325v1
[L35]: https://arxiv.org/html/2605.11869v2
[L123]: https://arxiv.org/html/2610.29441v1
[L124]: https://arxiv.cnoctave.top/pdf/2611.05917
[L125]: https://arxiv.cnoctave.top/pdf/2611.08610
[L126]: https://arxiv.cnoctave.top/pdf/2611.17930#page=2
[L127]: https://arxiv.org/html/2608.18484v2
[L128]: https://arxiv.org/html/2505.18875v4
[L129]: https://arxiv.org/html/2603.08982v2
[L130]: https://arxiv.org/html/2602.01077v5
[L131]: https://arxiv.org/html/2611.21029v1
[L132]: https://arxiv.org/abs/2410.02367v6
[L133]: https://arxiv.org/abs/2205.14135

**阅读范围限制。** FlashAttention 和 SageAttention 支持节点沿用既有部分核读状态，不声称重新完成全文实验审计；Token2Tile R4 的逐项缓存语义留待原实现核查。MonarchRT 额外核对了归一化矩阵和因子更新所处节点；未新增其性能数字。
