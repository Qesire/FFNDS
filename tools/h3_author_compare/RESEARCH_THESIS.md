# 从模态保护到跨层功能求解：单流多模态 DiT 稀疏注意力研究总纲

**V1.1 启动修订：** [风险审查](STRUCTURAL_V1_AUDIT.md) · [完整方法](STRUCTURAL_PIPELINE_V1.md)。参考剂量1/4、可编辑上限1/2；原子按 CSR 分块，显式 LP 对偶与零价格定价，带预算的漂移恢复/刷新；仍先实现和运行完整生成，再依据 N0–N10 定位。

**当前完整方法契约：** [STRUCTURAL_PIPELINE_V1.md](STRUCTURAL_PIPELINE_V1.md)。P1 以有向支持生成、跨层有限状态和对偶定价组成可执行闭环；先端到端生成，再以关键节点记录作机制定位。P2 保持第二优先级，实际 N4 瓶颈支持后再启用。

**当前方法探索（2026-12-19）**　[数学发现与稀疏支持构造](STRUCTURAL_METHODS.md)收束已经得到的结构和负结果，规定 P1 的新支持构造、跨层联合成本前沿及 P2 的条件启用。下文保留原研究定义、推导和历次增补；最新优先顺序以新文档为准。第二次恢复目标状态的读回实验保留为离线干预。

**2026-12-19 补充**　[保护查询的条件写入和跨层读回](CHAIN.md)将固定查询行与保护列分开处理。[八窗干预](../../evidence/H3_CHAIN.md)显示非目标行在更深层仍能改变终端输出。共同分母在当前剂量未改变首选，保留其诊断价值。下文保留原始研究定义。

日期：2026-12-18。研究对象：MiniMax-H3 Ref2VA；现有 M5 与 Functional-M5 路径。本文作为本分支后续研究的主入口。此前的 [执行说明](FULL_FUNCTIONAL.md)、[实验计划](EXPERIMENT_PLAN.md)、[内核基线](KERNEL_BASELINE.md) 和 [实现状态](../../research/h3_author_compare/IMPLEMENTATION_STATUS.json) 保留其版本意义。

## 1. 最初研究问题及其收束

**实验进展**　[前轮四窗证据](../../evidence/H3_OBSERVABILITY.md)指出局部目标与终端输出存在偏差。[终端响应六窗实测](../../evidence/H3_TERMINAL.md)进一步检验了相同标注量下精确联合读出的独立价值。向量读者核在冻结 M5 的修复任务中未选中任何音画双改善项，等量删块时对视频有损。后续优先检验保护查询能否预测分角色超限风险，并控制位移收缩造成的假象。P2 继续冻结。下文保留原版推导与预估。

单流多模态 DiT 将文本、参考视觉、参考音频、目标视频和目标音频放入同一个残差流。它们共享注意力的归一化分母，并在每个 Transformer block 中共同接受更新。参考输入在去噪调用之间可以保持固定，但参考 token 在一次调用内部的隐藏状态沿深度变化。因此，稀疏注意力除了改变当前读出的内容，还改变了下一层能够读取的来源状态。

最初的问题是：**联合多模态计算图提供了哪些可利用的结构，使我们能保留音画与条件之间必要的信息关系，同时更有效地分配稀疏注意力预算？**

朋友的方案给出原生几何分块、模态保护和测量后复用的路由；MSA2 给出学习型索引与硬件调度协同的长上下文范例。我们的主张沿原问题继续推进：保护约束不仅规定了必须保留的连接，还能制造真实的跨层查询不变量，借此把大量离散路由反事实转化成可组合的有限状态求解。

核心研究命题：

> **在共同层入口下，保护查询行使其下一层查询固定；其他行的合法路由动作经原模型形成有限可达状态。用这些状态在真实后继查询上的联合读出求解稀疏支持，并利用有限动作的投影结构降低求值成本。**

主线首先研究注意力连接的身份与预算。条件 FFN 跳过、整行 carry、Wan FFN 迁移属于动作接口的后续应用。它们的潜在算量收益单独核算。以下两项的优先级由研究问题决定：

| 优先级 | 研究对象 | 直接产出 |
|---|---|---|
| P1 | 保护查询不变量驱动的跨层有限动作求解 | 真实可达动作表、跨组联合求解、同预算质量与功能约束删块 |
| P2 | 有限动作的 RMS/FFN 投影摊销 | 共享变化 head 通路、基态径向复用、条件启用的低秩摊销 |
| 支撑 | 模态竞争分解、块质量区间、读者选择、跨步复用、稀疏 kernel | 合法菜单、诊断、求值及实际执行 |
| 应用／工程 | 条件 FFN 更新省略、末层目标行裁剪、AdaLN 表化、Wan 迁移 | 独立的成本—质量曲线与实现验证 |

## 2. 从实际计算图提取结构

固定一次去噪调用及 block 入口 \(X_\ell\in\mathbb R^{N\times D}\)。H3 的主干依次执行逐行 RMSNorm/Ada、Q/K/V 投影、Q/K norm 与原坐标 RoPE、联合 attention、输出投影与门控残差、逐行 RMSNorm/Ada、SwiGLU 和门控残差。固定源码的结构默认值为 \(D=5376\)、\(H=56\)、\(d=128\)、\(Hd=7168\)、FFN 内宽 \(F=14336\)、50 层。实际实验以加载的 config 和权重 shape 为准。[原模型源码][h3]

### 2.1 共同归一化下的来源竞争

对一个 query/head，将键按来源 \(m\) 分组，令 \(s_j=q^\top k_j/\sqrt d\)：

$$
Z_m=\sum_{j\in m}e^{s_j},\quad U_m=\sum_{j\in m}e^{s_j}v_j,\quad
o=\sum_m\pi_m\mu_m,\quad \pi_m=Z_m/\sum_nZ_n,\quad \mu_m=U_m/Z_m.
$$

删边后组内保留质量为原来的 \(r_m\) 时，\(\hat\pi_m=\pi_m r_m/\sum_n\pi_n r_n\)。共同 log-mass 偏移在 softmax 中抵消，来源间竞争仅有 \(M-1\) 个有效自由度（\(M\) 为非空来源组数）。输出变化还包含组内 value 均值的变化。保护全部音频边仍可能改变音频相对份额，因此硬保护、来源份额和方向保真的功能误差各承担不同职责。组标签表示载体身份，深层内容可以跨模态混合。

### 2.2 可写条件产生跨层返回路径

设条件为 \(C\)，目标为 \(T\)，并用 \(J^\ell_{A\leftarrow B}\) 表示完整第 \(\ell\) 层从 B 到 A 的局部 Jacobian。两层目标响应包括：

$$
J^{\ell+1}_{T\leftarrow T}J^\ell_{T\leftarrow T}
+J^{\ell+1}_{T\leftarrow C}J^\ell_{C\leftarrow T}.
$$

第二项描述目标信息写入条件再返回目标的路径。H3 的共同更新允许该路径；条件完全外生的 cross-attention 架构中相应写入项为零。实际重要性由干预、状态替换与生成结果判别，而不是仅凭 single-stream 名称。其他具有同样拓扑的 joint-attention 模型也可受益。

### 2.3 保护查询不变量

记硬保护块为 \(P\)，可修改 query 行为 \(A\)，观察 reader 为 \(R\)。硬保护仍沿用 M5 的音频、短段、对角连接合同。观测 reader 的必要条件比硬保护更弱：在窗口内 \(R\cap A=\varnothing\)（按完整 query block 排除），所有候选保持 reader 本层所有 head 的路由固定。共同入口产生同一套本层 Q/K/V，后续逐行处理于是给出

$$
Y_R(a)=Y_R(a_0),\qquad Q_{\ell+1,R}(a)=Q_{\ell+1,R}(a_0).
$$

这里 \(a\) 是合法候选组合，\(Y\) 是当前层完整输出。reader 可以是本来就受保护的音频，也可以是保持原稀疏支持的目标视频；后者增加观测而不增加主轨迹稠密行。固定实际分支的 Q 与全 Dense 教师 Q 是两个对象。等式成立于共同入口、权重、位置、调制、eval 状态与固定 reader 路由下。浮点实现的变化另行测量。

## 3. P1：构造并求解真实的跨层有限动作

### 3.1 动作单位与参考教师

令 \(A=\bigsqcup_{g=1}^G A_g\) 为互不重叠的 token 行组，每组菜单 \(\mathcal A_g\) 含基态 M5、等预算交换、嵌套支持或净删块候选。一个动作包括该组全部相关 heads 的完整配置。先合并所有 head 的结果，通过原 \(W_O\)、RMS/Ada、FFN 生成 \(Y_{A_g}(a_g)\)，再投影下一层 K/V。组内多 head 的 post-FFN 结果一般不能相加；组间独立来自共同本层入口的行局部性。

第一版冻结目标行的原 M5 路由，优先改变条件行的入边，直接检验可写条件的后继作用。后续可以轮换互不重叠的 actor/reader 集，覆盖目标侧动作。动作菜单保留有符号方向的多样性；单独变坏的动作可能在联合包中产生净改善。

教师在整个窗口固定。质量修复优先使用同入口、固定 actor 并集恢复 Dense 的条件教师：背景行保持当前基态，并使用下一层实际路由。已有共同入口的全 Dense 教师时用于独立审计。设 \(b=T^{cond}-T^{full}\)，\(\delta=F_R(a)-F_R(a_0)\)，同一固定二次度量下有

$$
\Delta E_{\rm full}-\Delta E_{\rm cond}=2\langle b,\delta\rangle_W .
$$

该式检验局部教师是否改变候选排序。历史 Dense 成片用于最终轨迹对照；当前窗口的教师从其真实入口计算。

### 3.2 固定查询下的有限状态表

设 \(s=(r,h)\) 为下一层固定 reader/head，\(N^+_{sj}\) 是冻结的实际部署 mask。定义每个动作的贡献：

$$
z_{sg}(a_g)=\sum_{j\in A_g}N^+_{sj}e^{q_s^\top k_j(a_g)/\sqrt d},\qquad
u_{sg}(a_g)=\sum_{j\in A_g}N^+_{sj}e^{q_s^\top k_j(a_g)/\sqrt d}v_j(a_g).
$$

背景贡献为 \(Z_s^f,U_s^f\)。对组合 \(a=(a_1,\ldots,a_G)\)：

$$
\boxed{o_s(a)=
\frac{U_s^f+\sum_g u_{sg}(a_g)}
{Z_s^f+\sum_g z_{sg}(a_g)}}.
$$

将各 head 的结果拼接，使用固定 reader 残差及下一层真实 \(W_O\)、RMS/Ada、FFN，得到完整读出 \(F_R(a)\)。原位置、角色与 mask 都参与状态构造。使用正项的 \((m,Z,U)\) 或一致 LSE 尺度合并。对于 sparse reader，只归约其实际可见来源。

这个分解把每组候选状态的昂贵构造，与跨组组合的评价分离。G 组各有 J 个状态时，构造 GJ 个条目即可表示 \(J^G\) 种配置。组合仍需离散搜索及 reader tail 求值。两个不同前缀即使归一化输出相同，其 Z 不同也可能导致未来组合不同；搜索状态保留完整分母与向量。分解在两层窗口内精确成立（实数算术）；更深层通常需要重新建窗或真实后缀。

### 3.3 联合功能目标与求解

按目标视频、目标音频分别定义
\(L_m(a)=\|F_{R_m}(a)-T_{R_m}\|_{W_m}^2/s_m\)，其中 \(W_m\) 为固定非负二次度量，\(s_m>0\) 为窗口固定尺度。必要时增加 actor 自身误差或固定参考下的来源竞争约束。阶段一解决同预算质量：

$$
\min_{a\in\prod_g\mathcal A_g}\sum_m\lambda_m L_m(a)
\quad\text{s.t. } C(a)\le C_0 .
$$

阶段二将其转化成真实稀疏率：

$$
\min_a C(a)\quad\text{s.t. }L_m(a)\le\tau_m\ \forall m,\quad a\in\mathcal M_{\rm legal}.
$$

预算相对固定窗口参考记账；视频和音频分别受限。对基态误差 \(e_0=F_R(a_0)-T_R\) 与响应 \(\delta\)，误差改变量为 \(2\langle e_0,\delta\rangle_W+\|\delta\|_W^2\)，所以搜索保留方向与既有误差交叉项。

现有 [calibrator.py][calibrator] 已进行有状态坐标贪心，先前接受动作进入后续联合背景。P1 的增量是**允许跨 actor 组共同改变、发现任何单步均不改善的有益动作包、给出小菜单最优性参照**。首轮采用同菜单下的逐坐标、双组枚举、完整穷举；更大规模采用有时间预算的联合搜索。先用真实完整功能目标建立搜索差距，再评估廉价排序代理。

### 3.4 头级限额提供可求解的精确子问题

以 one-hot 变量 \(x_{ga}\) 选择动作，\(\sum_a x_{ga}=1,\ x_{ga}\in\{0,1\}\)。\(Z_s(x),U_s(x)\) 都是仿射函数。若固定头级参考 \(o_s^*\)、度量 \(L_s\)、限额 \(\epsilon_s\) 且 \(Z_s(x)>0\)，则

$$
\|L_s(o_s(x)-o_s^*)\|_2\le\epsilon_s
\iff
\|L_s(U_s(x)-o_s^* Z_s(x))\|_2\le\epsilon_s Z_s(x).
$$

这给出混合整数二阶锥子问题，连续松弛给该受限菜单的成本下界。可用 MILP 外逼近：对违反锥的整数点，以归一化残差方向增加有效支持平面；对违反完整 tail 限额的整数配置，加入排除此配置的 no-good 割。首次取得已证优且满足全部声明约束的整数点，证书适用于该输入、菜单、reader、冻结 mask 和附加头级限额，受数值公差约束。完整 FFN 功能目标一般非凸；头级限额会改变可行域，可能排除跨 head 抵消良好的解。无附加头约束时以完整 tail oracle 或小菜单穷举评价，保留其独立参照。

真实规模中不默认枚举所有组合或铺开所有 head 坐标约束。8 组各 17 状态有 \(17^8=6,975,757,441\) 个组合；一次双组枚举只有 289 个组合。对 32 reader、56 heads、128 维 value，136 条状态的 FP32 (Z,U) 原始表约 119.93 MiB，不含额外缩放量、状态缓存及 workspace。按层、按组、按候选批次释放数据。完整 tail oracle 可能成为主成本；用头级代理选 finalist 的线上方案按近似搜索报告。

### 3.5 观测与实际执行闭环

reader 按任务角色与时空位置选择，并检查下一层 mask 对 actor 的实际可达性。探索 reader 用于选择；独立确认 reader 验收整包；审计 reader 只报告。以候选响应矩阵检验所选读者能否保留目标动作方向；现有 audio-only 抽样的不足由配对实验判别。下一层质量约束与原始输出 velocity、完整生成的联系由真实后缀检验。

沿正常前向复用已有状态，在当前和下一层共同驻留的边界构造有限候选；固定该窗口参考。最终以部署 Triton 后端复核整包，提交 mask 并保证后续实际状态一致。若立即提交，本层 actor hidden 与下一层 actor Q/K/V 及其残差都需要更新；滞后提交只影响未来调用。预热已经计算的工作计入成本。候选表跨步复用需要重新检查功能漂移；达到刷新门槛还须核算剩余调用能否回本。

## 4. P2：有限动作的 RMS/FFN 投影摊销

P2 负责降低 P1 中真实候选状态构造的费用，保持候选动作与功能目标一致。

设一个 token 的 FFN 输入残差为 \(z_a=z_0+Uc_a\)，RMS 分母 \(\sigma_a=\sqrt{\|z_a\|^2/D+\epsilon}\)，\(\Gamma=\operatorname{diag}(\gamma(1+\mathrm{scale}_{F}))\)，Ada shift 为 \(\beta\)。已捕获基态 up/gate preactivation \(p_0\)，记 \(p_\beta=W_{\rm ug}\beta+b\)，则

$$
p_a=p_\beta+\frac{\sigma_0(p_0-p_\beta)+(W_{\rm ug}\Gamma U)c_a}{\sigma_a}.
$$

RMS 分母由原残差或低维 Gram 二次式求出。径向项由基态恢复，避免重复投影基态。更直接地，当变化 head 总宽度为 \(I\)，\(z_a-z_0=\operatorname{diag}(g_A)W_{O,H}\delta o_{a,H}\)，可对同一层、实际时间／模态调制组构造

$$
\boxed{T_H=W_{\rm ug}\Gamma\operatorname{diag}(g_A)W_{O,H}},\quad
p_a=p_\beta+\frac{\sigma_0(p_0-p_\beta)+T_H\delta o_{a,H}}{\sigma_a}.
$$

共享 \(T_H\) 在多行、多候选之间摊销，无需预设低秩；逐行真实 RMS、SwiGLU 和 down 投影继续执行。若动作变化在 head 空间中有足够小的实测秩，再构造 \(T_H B_i\) 并使用低维系数。BF16 舍入与合成矩阵改变计算次序，原始部署数值复核保持独立。

H3 默认尺寸下的条件估算：512 actor 行、8 个变化 head（I=1024）、一个调制组、基态 preactivation 已捕获，计入共享矩阵构建，基线已经使用变化 head 的 \(W_O\) slice。

| 路径 | 候选数／行 | 秩 | 当前 WO+FFN 算量比 | 含完整 next K/V 算量比 |
|---|---:|---:|---:|---:|
| 共享 T，无低秩假设 | 16 | — | 1.804× | 1.506× |
| 共享 T，无低秩假设 | 32 | — | 1.947× | 1.580× |
| 共享 T+逐行基底 | 16 | 4 | 2.250× | 1.721× |
| 共享 T+逐行基底 | 32 | 4 | 2.595× | 1.865× |

以上为基于矩阵算量的情景值，基提取、reader tail、QK、同步、传输及最终数值复核另计。FP32 T 约 112 MiB/层/调制组，构建约 315.68 GFLOPs；共享 T 方案保留张量约 178.61 MiB，未含下一层 KV、Z/U bank 及库内部 workspace。按实际调制组、候选批次与 GPU 时间决定启用。直接融合 down 与 next KV 在此尺寸下增加名义矩阵算量；非线性激活也可能提高候选秩。P2 先验证无低秩路径，再比较现有逐行 SVD 和 hybrid。

## 5. 理论稀疏率与系统收益

有效 token-pair 成本为 \(C_{\rm valid}=\sum_{hij}M_{hij} n_i n_j\)，其中 \(n_i\) 为逻辑块有效 token 数。当前 CSR kernel 的 tile 工作代理为 \(B_Q B_K\sum_{hij}M_{hij}\)。二者与实测耗时分别记录。现有等 token-pair 交换的稀疏率等于 M5；新增算法通过减块才改变该量。

若 \(N_P\) 个 token 的完整行列保护与块对齐，则保留密度下界为

$$
d_{\min}=(2N_PN-N_P^2+\sum_{i\notin P}n_i^2)/N^2.
$$

当前调度 29 次模型调用、前 6 次和第 0 层稠密。若其余 49 层的平均有效 pair 稀疏率为 \(S\)，主轨迹全程 QK/PV 稀疏率为 \((23/29)(49/50)S=0.777241S\)。例如 S=75%,80%,85%,90% 对应全程 58.29%,62.18%,66.07%,69.95%。具体可行率由保护上界和质量预算决定。等预算修复与真实删块分别建立结果。

系统优化的目标为剩余复用调用累计节省时间超过构表、求解、确认、探测、刷新、计划重建和状态管理开销。A100 上还应测 ragged tile、CSR 行长分布和 offload 成本。当前 [专用内核](KERNEL_BASELINE.md) 已经实际跳过未选 tile；同 mask 比较原作者 packed 与本分支 CSR，跨 mask 比较同一后端的 M5 与本方法。将 attention 算量比、候选构建算量比与整次请求速度分开。

## 6. 文献位置与可主张的研究贡献

以前的机制级清查将相近工作按其决策任务区分。以下为本轮沿用的对照边界（历史清查截至 2026-12-18；正式稿需复核最新版本）。

| 近邻 | 已有核心机制 | 本研究的具体问题 |
|---|---|---|
| 朋友 M5/M6、[RAPID][rapid] | 精确测量、跨步冻结与复用；角色分区预算 | 同一合法动作域内由实际后继读者选择连接 |
| [StripeAttn][stripe]、[CubeSA][cubesa]、[Prism][prism]、[PQRS][pqrs] | H3/多模态稀疏、跨模态引导、几何/粒度与共享支持 | 固定 reader 如何精确解耦实际可达跨层候选 |
| [MM-EDiT][mmedit]、[TACA][taca]、[MACER][macer] | 联合归一化分解或模态竞争与预算分离 | 来源竞争作为约束和诊断；功能选择仍经过真实状态 |
| [Attention Matching][am]、[KV-Surgeon][kv] | 固定参考查询上的质量/值匹配、补偿感知删除与联合分式误差 | 固定 Q 由前层干预不变量取得；K/V 来自合法前层路由经原网络产生，而非自由拟合 |
| [LAQuant][laq]、[HEART][heart]、[DecoupAttn][decoup] | 下游误差监督、敏感性分配、补偿与计算预算 | 对真实有限菜单保持联合分母和向量，并评价完整 reader tail |
| [MSA2][msa2] | 学习型索引、共享 KV、细块、跨层索引与预取 | 冻结骨干 H3 的跨层动作求解；其 lookahead 服务部署调度 |
| [OminiControl2][omini]、[AVCache][avcache]、[ToCa][toca]、[MoD][mod] | 条件复用、选择性更新、token 深度/MLP 预算 | 属于候选动作应用；P1 的主贡献不依赖特定 FFN 跳过动作 |

Attention 状态合并、RMS、Gram、二阶锥和矩阵合成都属于通用数学工具。贡献候选在于：由联合模型的保护结构导出固定的真实后继查询，在合法有限动作上复用可达状态并求解联合路由。P2 的共享投影进一步为该求解提供可实现成本。此前所核近邻尚未覆盖这一完整决策机制；全球优先权需继续查证。文献性能数字属于各自模型与计时协议；MSA2 的因果固定 K 预算与 H3 的双向去噪有效 pair 比例仅作结构参照。

## 7. 已有证据与当前判断

**后续实测更新（2026-12-18）**　[独立配置与实现](PROTECTED_JOINT.md)已在真实 H3 上运行。四个冻结窗口中，双组搜索四次达到 Triton 穷举最优，收敛坐标搜索两次达到最优。在线表四次均未选中部署最优动作。共享投影缩短了候选尾部计算时间，决策一致性仍未通过。详见[实验摘要](../../evidence/H3_PROTECTED_JOINT.md)。下列条目保留研究定义提交时的证据状态。

- 已提交的 [完整 Functional 路径][full] 是等预算、有限窗口的有状态坐标搜索。现有 [kernel 验证回执](../../research/h3_author_compare/KERNEL_VALIDATION.json) 记录常规测试 96 通过/8 跳过、FP16 interpreter 11 通过/2 跳过、8 个 SM80 编译组合通过。历史回执保留其日期与范围。
- 12 月 18 日研究者汇报：两个单卡 A100 80GB 完整生成成功，未发生 OOM；校准和探测约占整次请求 8%–10%；18 窗口中 11 窗口修改路由，其中 7 个留出改善、4 个恶化。保护状态检查与 token-pair 预算保持。原始收据尚待导入授权实验环境核对；缺少同后端配对 M5，质量与加速优越性待判别。
- 新的 P1 CPU FP64 原型（2026-12-18 报告）：5 组、3 状态，共 243 个真实两层联合配置；分区读出与独立重算最大差约 \(6.66\times10^{-16}\)。完整 tail 最大差约 \(4.44\times10^{-16}\)。基态 actor pair 成本 280；仅头级限额最优成本 152；再加真实完整 tail 限额后为 260，与穷举一致，MILP 次数分别 2 与 47，后者完整 tail oracle 40 次。这是合成菜单与浮点求解公差下的结果。
- P2 CPU FP64 原型直接共享 T 的完整 SwiGLU 尾部最大差约 \(1.36\times10^{-12}\)，使用了满 head-space 秩的变化。上述两个原型的脚本、阈值、日志与逐项成本账本已在研究者 Library 的《H3_Protected_Query_Solver_Verification_2026-12-18.zip》中保存；本次文档提交只归档汇总，原型尚未移植到仓库生产 runner。
- 早期矩界、两端候选表及条件教师的合成验证用于检验数学条件。真实 H3 下的候选收益、读者覆盖、BF16 一致性、构表延迟与可达到的稀疏率仍是主要待测量。

这些证据共同支持继续研究，但把研究重点放在 **联合求解能否带来坐标搜索遗漏的有效动作包**。读者泛化与联合搜索差距是两个独立问题；扩大搜索空间本身可能进一步拟合少量 reader。

## 8. 最小研究闭环与推进条件

| 顺序 | 固定的对照与资产 | 判别的核心问题 | 结果如何改变下一步 |
|---|---|---|---|
| E0：数值与配对桥接 | 同输入、seed、权重、采样、offload、Triton 后端的 M5；保存真实窗口入口与两层 mask | 分离路由作用、后端舍入、历史 Dense 参照偏差 | 确定候选收益可测的数值尺度 |
| E1：联合求解机会（P1） | 复用一个留出恶化窗口与一个改善窗口；先 4 组×4 状态，同菜单、预算、固定教师与 reader；对比 mass、当前块误差、有状态坐标、双组、穷举完整 tail | 是否有单坐标遗漏的联合改进？实际最优差距多大？ | 若菜单内差距很小，改变菜单或观察目标；若联合差距明显，扩大求解 |
| E2：功能读者覆盖 | 用同一候选面板比较音频、目标视频、角色均衡、真实/代理后继读者；固定部署 next mask；独立确认与审计 | 联合求解的收益是否迁移至独立目标和真实后缀 velocity？ | 观察不充分时优先补覆盖；局部与后缀反转时重设深度目标 |
| E3：状态构建成本（P2） | 固定菜单与最终结果；直接原 tail、现有 RMS 基底、共享 T、条件启用 hybrid | 构表成本是否降低、实际秩与数值排序如何？ | 只接入同目标下真正回本的路径 |
| E4：预算下降与完整生成 | 同后端 M5/M6、当前 Functional、P1/P2；先固定预算再加入净删块；原始视频、音频、同步评价 | 能否改善质量—真实延迟曲线？ | 决定可复用期与刷新、是否需要轻路由器、是否扩大窗口 |

E1 是下一次最重要的机制实验。E0 的配对与快照提供 E1 的输入，无需先跑大规模生成。E1、E2 使用相同候选资产以节约 GPU。记录菜单的完整合法性、实际 tile、搜索范围、最佳可行解/下界、分角色误差、候选排序、数值重放、构表和求解分项；最终成片按独立 source/seed 配对。窗口、head 和 token 是嵌套观测。完整生成和 GPU 时间是最终质量/性能主张的依据。

### 实现与交接

保留当前运行路径作为冻结对照。新增方案应另立 recipe 与输出目录，优先实现 mask-aware 固定读者表与整组候选接口；小菜单精确参考、预算受限联合搜索、独立整包验收依次接入。共享 T 单独实现并以同候选验证，之后再接混合低秩与 kernel 优化。相邻层驻留、临时张量生命周期、shadow 不改变 tracker/scheduler/RNG 与路由缓存失效纳入执行契约。

研究定义提交 `3a69106` 保留了合成验证和原始实验计划。`95d3c5f` 首次实现联合求解和共享投影诊断。[同窗部署复核](../../evidence/H3_DEPLOYED_SEARCH.md)进一步表明，在实际 CSR 顺序中复用首个可见变化之前的 FP32 状态，并控制投影和损失的计算形状，可以复现这四张部署表。按需搜索减少了真实评分次数。加入同批量直接 FFN 后，共享投影在此规模没有额外速度优势。当前优先检验独立读者覆盖、真实后缀和剩余调用所能承担的校准成本。公开分支只保留方法与通用证据摘要，原作者私有源码、case 配置、逐次收据和媒体继续存放于授权实验环境。

---

## 固定源码与文献入口

- [H3 原模型][h3]；[生成 scheduler 消费关系][denoise]。
- [当前校准器][calibrator]、[数学原语][math]、[有限状态运行时][runtime]；[完整运行路径][full]。
- 作者 M5/M6 固定版本通过授权外部 checkout 使用，见 [环境对齐](AUTHOR_ENVIRONMENT_ALIGNMENT.md)。不复制其源码或实验资产。
- [FlashInfer attention state 合并][flashinfer]；[Convex Optimization][convex] §4.4.2；[SciPy MILP][milp]；[结构相关文献与对照见第 6 节](#6-文献位置与可主张的研究贡献)。

[h3]: https://github.com/huggingface/diffusers/blob/f53d552036a0d1bd5570782a39cd40cfabf112bc/src/diffusers/models/transformers/transformer_minimax_h3.py
[denoise]: https://github.com/huggingface/diffusers/blob/f53d552036a0d1bd5570782a39cd40cfabf112bc/src/diffusers/modular_pipelines/minimax_h3/denoise.py
[calibrator]: https://github.com/Qesire/FFNDS/blob/59af7246c9b94fb6d35ea3d29501d86d99476813/tools/h3_author_compare/calibrator.py
[math]: https://github.com/Qesire/FFNDS/blob/59af7246c9b94fb6d35ea3d29501d86d99476813/tools/h3_author_compare/math_ops.py
[runtime]: https://github.com/Qesire/FFNDS/blob/59af7246c9b94fb6d35ea3d29501d86d99476813/tools/h3_author_compare/functional_runtime.py
[full]: FULL_FUNCTIONAL.md
[rapid]: https://openaccess.thecvf.com/content/CVPR2026/papers/Lin_RAPID_Reusing_Attention_Sparsity_with_Inter-step_Adaptation_for_Efficient_Video_CVPR_2026_paper.pdf
[stripe]: https://arxiv.org/html/2612.12344v1
[cubesa]: https://arxiv.org/search/?query=Token-Level+Sparse+Attention+for+Multimodal+Diffusion+Transformers&searchtype=title
[prism]: https://arxiv.org/html/2610.05416v1
[pqrs]: https://arxiv.org/html/2611.24479v1
[mmedit]: https://arxiv.org/abs/2503.16726
[taca]: https://arxiv.org/abs/2506.07986
[macer]: https://arxiv.org/abs/2608.01665
[am]: https://arxiv.org/html/2602.16284v2
[kv]: https://arxiv.org/html/2610.25933v1
[laq]: https://arxiv.org/html/2605.08755v1
[heart]: https://arxiv.org/html/2605.14513v2
[decoup]: https://arxiv.org/abs/2611.05917
[msa2]: https://arxiv.org/html/2612.07395v1
[omini]: https://arxiv.org/abs/2503.08280
[avcache]: https://arxiv.org/html/2612.11383v1
[toca]: https://arxiv.org/html/2410.05317v3
[mod]: https://arxiv.org/html/2404.02258v1
[flashinfer]: https://docs.flashinfer.ai/tutorials/recursive_attention.html
[convex]: https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf
[milp]: https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html
