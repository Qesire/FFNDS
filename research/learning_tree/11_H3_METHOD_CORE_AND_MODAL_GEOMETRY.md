# 第十一讲：收束接收者方法，并重新判断模态分块

> 定位修订：[第十二讲](12_H3_REF2VA_STRUCTURE_EVIDENCE.md)。保留几何反例与固定query有限响应；接收者前视是分析工具和历史候选，单跳精确性不构成完整生成保真或净加速证据。

日期：2026-12-15。接续 [第十讲](10_H3_CAUSAL_RECEIVER_SPARSITY.md)与[训练目标](10A_RECEIVER_ENERGY_AND_BLOCK_TRAINING.md)。本讲区分数学推导、原实现事实、文献证据与尚待验证的 H3 效果。

## 1. 本轮的两个结论

**核心方法可以压缩为“利用受保护支路，按需取得下一次真实读取的局部教师来源”。** 完成受保护 query 行，提前得到原模型真实的下一层 queries；局部补齐少量当前视频 query，经过完整原 FFN 和下一层 K/V 映射，把它们变成可独立查询的教师原子；这些原子既能衡量实际跨层通信差异，也能提供全来源读出能量的随机监督。

**跨模态分块没有普遍有害性。** 纯布局可以精确等价；整块共同选边增加决策绑定；池化改变来源表示；丢失原坐标或逐行调制则改变原算子。这四种行为要分别判断。纯模态块同样可能产生相位抵消、路由冲突和功能损失。

本轮主源查重已明确覆盖正权回归、随机教师目标、log-gate 梯度、当前层缺块补算、少量 exact query probes 及代理式 lookahead。这些单项不能作为独立创新。仍值得验证的是上述教师来源的实际可得方式、监督位点与完整成本；目前未找到已读来源覆盖整条访问链，也没有足够依据声称首创。

## 2. 核心方法只需要三个结构

### 2.1 受保护行产生真实下一层查询

固定共同当前入口 X、模型参数、原位置与调制。S 为完整读取的 query 行，V 为允许 VV 稀疏的目标视频行。H3 的 attention 后处理 F 包含 WO、门控残差、norm/Ada 和 FFN，均逐行执行。因此

\[
x_S^{\ell+1}(M_{VV})=x_S^{\ell+1,*},\qquad
q_a^+=Q_a^{\ell+1}(x_a^{\ell+1,*}),\quad a\in S.
\]

q 是完整执行 S 后获得的原 query。它相对于当前 VV 支持变化固定，而不是相对于所有输入扰动固定。这里只保证共同当前入口下的一层前视。

固定代码：Diffusers [7e46c94](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py)，MiniMaxH3TransformerBlock 与 MiniMaxH3AttnProcessor。

### 2.2 当前一个 query 的精算成为下一层一个来源

当前层全部 K/V 都由旧入口生成。补齐当前视频 query i 的缺失边即可得到其 dense attention 输出，再执行 F_i 得到 x_i*；不必同时补齐其他视频 query。定义下一层来源原子

\[
\phi_{ai}(x_i)=z_{ai}(x_i)\begin{bmatrix}1\\v_i^+(x_i)\end{bmatrix},\quad
z_{ai}(x_i)=\exp\!\left((q_a^+)^\top k_i^+(x_i)/\sqrt d\right).
\]

原 norm、Ada、KNorm 与原坐标 RoPE 全包含在 k_i^+ 内。原 FFN 非线性已经真实求值。固定 q_a^+ 后，Z 与 U 是这些来源原子的和，所以替换来源集合 T 时

\[
Z_T=Z_0+\sum_{i\in T}\Delta z_i,\quad
U_T=U_0+\sum_{i\in T}\Delta u_i,\quad
o_T-o_0=\frac{\sum_{i\in T}(\Delta u_i-o_0\Delta z_i)}{Z_0+\sum_{i\in T}\Delta z_i}.
\]

“当前 query → 下一层 source”是这条计算链的关键身份转换。精确替换必须写回真实视频状态及 next-KV；学生训练时的 teacher probe 则保持独立，不写入学生前向。

### 2.3 用可查询原子监督完整未来读取

对固定接收者和 head，令 dense 来源为 z_i*>0、v_i*，则

\[
\mathcal E(o_\theta)=\frac12\sum_i z_i^*\|o_\theta-v_i^*\|^2
=\frac{Z^*}{2}\|o_\theta-o^*\|^2+C,\qquad o^*=U^*/Z^*.
\]

以正概率 π_G 抽当前视频 query tile G，取得其教师原子后，把块损失除以 π_G；S 来源直接精确求和。有限求和给出能量和梯度的条件无偏估计，不需要构造随机的 U_hat/Z_hat 标签。

条件是当前入口、目标参数、真实 next-Q、proposal 与数值尺度冻结，学生前向和教师抽样条件独立，完整稀疏学生图正常反传。联合训练历史入口或骨干时，需重新定义目标导数。这个局部目标也不等于完整 dense 轨迹损失，更不直接证明最终音画质量。

推理期可以采用“少量补算后真实修复”的版本；训练期可以只用 probes 获取监督，推理时只运行学到的稀疏选择器。二者的成本与结论分开记录。

## 3. 查重以后，哪些主张保留，哪些收窄？

下表按原文机制比较；详细阅读记录见 [调度核查](assets/receiver_lookahead/novelty-schedule-audit.md)与[目标核查](assets/receiver_lookahead/novelty-energy-audit.md)。

| 原先可疑的新意 | 已核主源与定位 | 查重结果 | 本方案仍有待验证的具体差别 |
| --- | --- | --- | --- |
| attention 输出是正权平方损失的极小点 | [Test-time regression, JMLR 2026](https://jmlr.org/papers/volume27/25-0903/25-0903.pdf)，Eq.50 | 能量形式精确重合，属于加权常数回归 | 昂贵教师原子如何从当前局部 query 跨 FFN 取得 |
| 抽样稀疏 teacher 保留梯度期望 | [Sparse Logit Sampling, ACL 2025](https://aclanthology.org/2025.acl-long.885.pdf)，§4、A.6–A.7 | 随机教师监督已有直接先例 | 其 full teacher 分布先完整产生；我们研究首次目标求值的局部访问 |
| log-gate 从下游功能接收梯度 | [SAS](https://arxiv.org/html/2609.13141v1)，§4、D.1 | 门控导数经 a=log g 换元与我们的公式相同 | 本方案的下游信号由实际 next-S 的局部目标定义，并由局部 teacher 取得 |
| 输出空间比 attention mass 更适合评价 | [Value-aware Approximate Attention, EMNLP 2021](https://aclanthology.org/2021.emnlp-main.753.pdf)，§3；[SSA](https://arxiv.org/html/2511.20102v2)，§5 | 输出感知及 full/sparse 输出对齐已有 | 比较监督位点与获取成本，不能把既有方法概括为只看 mass |
| 不用完整 dense teacher 训练 indexer | [MSA2](https://arxiv.org/html/2612.07395v1)，§3.2.2 | selected-set sparse KL 已有 | 本方案抽样目标对应固定 cut 上全来源教师能量；目标范围不同 |
| 提前取得下一层稀疏信号 | [EarlySelectKV](https://aclanthology.org/2026.emnlp-main.229.pdf) §3；[SparDA](https://arxiv.org/html/2606.04511v1) §4；MSA2 §3.3 | 代理 query、Forecast、早层 residual 驱动 indexer 已有 | 本方案先完成受保护行，获得实际 next-Q，再评价当前层改动 |
| 稀疏行只补缺边、合并 Z/U | [PRR](https://arxiv.org/pdf/2606.30389v1) §4.3；[FlashInfer](https://docs.flashinfer.ai/tutorials/recursive_attention.html) | 直接覆盖补算与合并原语 | 研究接口继续跨原 FFN/next-KV；加法本身不新 |
| 少数完整 query probes 校准稀疏 | [SparsePR 作者页](https://pardistaghavi.github.io/SparsePR-website/)，RCP/PFRR | 已有当前调用 exact probes、响应分组及仿射残差校准 | 我们把局部 query 变成下一次真实读取的来源，不只校准当前 attention 输出 |

PRR 保留误预测 P\\A，最终覆盖 A∪P；这不能解释成严格等于只在 A 上的 attention。我们的局部 dense 补齐以全集为目标，因此没有该集合差别。Sparse Logit Sampling 的目标概率和梯度无偏，完整随机 KL 值还有与学生无关的随机目标熵差异。SparsePR 本轮已读作者方法页，完整论文访问未成功，不能声称已排除其所有附录变体。

这次保留的窄命题是：**受保护子集使真实未来 query 提前可用；上游 query 的独立性使穿过非线性的完整未来教师原子可按需访问；这种访问能否以较低实际成本产生更有效的稀疏监督。** 程序依赖重排、正权回归、softmax 可加性和 IPW 都是已有数学。该命题也适用于其他满足同样依赖的 Transformer，不是 H3 独占性质。

## 4. 模态几何是怎样构造出来的？

“几何”在这里至少有四个对象，不能互换。

| 层次 | 构造来源 | H3 中的对象 | 对稀疏的作用 |
| --- | --- | --- | --- |
| 数据的采样域 | 媒体采样与离散序列 | 视频时空、音频时间×声道、文字顺序 | 提供邻接、同步和来源身份 |
| 模型的 token 域 | VAE/条件编码器、patchify、投影与角色包装 | 视频 latent 的 (1,2,2) patch；每声道音频 latent；文本/VLM prefix | 定义一行到底包含什么、输出应返回哪里 |
| 位置作用 | 原 position map 与 RoPE | 原 (t,h,w) 网格、媒体 origin、L/R 坐标、每头96旋转+32通过通道 | 定义原 query–key 的相对相位 |
| 读取所诱导的功能关系 | 当前层/步/head 的 Q/K/V、后续算子 | 哪些来源对一个实际接收者作用相近、相反或互补 | 决定可共享哪些路由、可近似哪些来源 |

原 token 索引更适合写成带角色与实例的多个集合的并：

\[
\mathcal I=\mathcal I_{\mathrm{context}}\sqcup\mathcal I_{\mathrm{reference}}
\sqcup\mathcal I_{V}\sqcup\mathcal I_{A},\quad
\mathcal I_V\cong[T]\times[H]\times[W],\quad
\mathcal I_A\cong\{L,R\}\times[U].
\]

这里 T/H/W 是 patchify 后的视频 token 网格尺寸，U 是每声道音频 latent 数；它们组成离散索引域，没有声称真实数据分布已经是一个已知低维流形。attention 在有序对域 I_Q×I_K 上执行，所以 query 分组和 K/V 分组可以不同。Q_video×K_audio 是本来需要的跨模态边矩形，并不等于“一个 query 块或 key 块把两种模态混在一起”。

固定 [before_denoise.py](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py) 中，video patchify 按 frame-major、row-major 产生行，原 latent patch_size=(1,2,2)。4³ 是随后选择的64行注意力组，不是原 token。音频按 channel-major 展平，audio 相邻 latent 的 rotary t 差1，L/R 的 w 被置于对应视频宽度网格的两端。这是模型的位置约定，不是声源必定位于画面左右两端的物理结论。context 的位置由原始 prefix 行号给定，重排后仍携带这一原位置；文字行号没有直接换算为秒的含义。

视频 rotary 时间间隔是 (1,4,4,4,4)×5/3，空间坐标经原画幅归一化；连续4个视频 latent 时间点跨度依起点可为15或20个 rotary 单位。注意力仍按原 token 计数求和。因为间隔不均匀而额外乘 Δt 会改变原 attention 的测度，不能当作无损纠正。

训练得到的 Q/K、调制及内容会进一步形成读取关系；这些关系随层、噪声步、head 与输入改变。原生轴为它们提供地址，不保证它们与欧氏邻接或模态类别完全一致。

## 5. 跨模态分块分别会改变什么？

### 5.1 只改变物理地址：可以精确

对任意 query 置换 P_Q 与 paired K/V 置换 P_K，若 Q/K 已带原 RoPE，且 mask 同步搬运，

\[
\operatorname{Attn}(P_QQ,P_KK,P_KV;P_QMP_K^\top)
=P_Q\operatorname{Attn}(Q,K,V;M).
\]

该式不含“同模态”条件。先搬运再加 RoPE 也可以，但原 position IDs 必须同行；逐行 AdaLN/role/time、K/V 配对与输出逆映射同样保留。把新行号当新 position ID 则不再是这个变换。不同归约顺序在有限精度下可以有微小差别。

H3 的 attention 调用本身只接收 Q/K/V、mask 等，不要求 kernel 按 modality 分界。modality 的作用已经通过逐行投影/调制等进入张量。因此跨模态物理 tile 并不是新的不合法算子。

### 5.2 整块共同开关：增加选择绑定

给定来源分区 Π，一个整块开关只能选择 Π 中各块的并集。若 Π_f 细化 Π_c，在相同 token-pair 成本下，粗分区可表达的支持属于细分区可表达的支持，故最优可达误差满足

\[
\min_{M\in\mathcal F(\Pi_f),\,C(M)\le B}E(M)
\le
\min_{M\in\mathcal F(\Pi_c),\,C(M)\le B}E(M).
\]

这里比较的是理论可行集合，不保证某个启发式 selector 找到最优解，也不意味着细块实际 GPU 时延一定更低。纯模态分区与混模态分区通常不互为细化，因而没有上述单调关系。

严格反例：一个 query、四个来源 A1/A2/B1/B2，所有 logits=0，每块2行，预算仅能保留1块。纯块为 {A1,A2}/{B1,B2}，混块为 {A1,B1}/{A2,B2}。

| values 按 A1,A2,B1,B2 排列 | dense 输出 | 纯模态块的最佳绝对误差 | 混模态块的最佳绝对误差 |
| --- | --- | --- | --- |
| (0,0,2,2) | 1 | 1 | 0 |
| (0,2,0,2) | 1 | 0 | 1 |

即使每种分区都使用最优选块，优劣仍可以反转。这里没有 position 误用、pooling 评分误差或预算差异。变化来自分组允许哪些来源一起保留。

### 5.3 受保护角色混排：可能首先损失效率

我们的证明依赖 S query 保持完整读取，不依赖物理 tile 的模态纯度。若一个 query tile 同时有 S 和 V，硬件只允许整 tile 共用支持，那么保持 S 精确需要该 tile 读取全部来源，其 V 行也随之多算。按行 mask、分开两个 query 执行域、或只把边界 tile dense 都可实现正确计算。

K tile 同理：若 V→S 来源必须保留，而一个 K tile 中只要含 S 就整体开启，令

\[
J(\Pi,S)=\#\{B\in\Pi:B\cap S\ne\varnothing\},
\]

若每块按 b 个槽执行、尾块 padding 也计入，单是保留这些块就需要 bJ 个 key 槽；若 kernel 按有效长度计费，应改为各活跃块有效长度之和。N=4096、b=64、|S|=64 时，S 集中在一块只强制64槽；每块分散一个 S 则强制4096槽。64倍描述的是强制 key 容量，不是整模型速度比。

这种混排可使稀疏效率坍塌，但不自动造成质量损失。若为了固定总预算再删除其他 VV 边，才引入新的近似；若直接对混合 query 块统一稀疏，删除了 S query 行原来可见的来源，则受保护状态和真实 next-Q 的独立性前提失效。保留 V query 对 S key 的计算，则只保证这些原 logit 与 Value 仍参与：VV 删边仍会改变 V 行的共同 softmax 分母。

因此，本方法更直接的逻辑边界是“本轮完整执行/允许近似”。参考视觉可在 S，目标视频在 V，二者属于同一视觉模态却有不同的执行承诺。

### 5.4 块内池化：检查被丢弃的读取统计

将任意来源块 B 的真实响应写为

\[
g_B(q)=\log\sum_{j\in B}e^{\ell_j(q)},\qquad
m_B(q)=\frac{\sum_{j\in B}e^{\ell_j(q)}v_j}{\sum_{j\in B}e^{\ell_j(q)}}.
\]

对一个固定 q，该块可以由 (g_B,m_B) 精确表示并和其他块合并；它通常是依赖 q 的函数，不是一个固定均值 key/value。这是一种精确接口描述，直接计算它仍需原工作，必须进一步利用可验证结构才会加速。

设所有 k_j 已完成原 KNorm/RoPE，bar k、bar v 为块均值，s_j=qᵀ(k_j−bar k)/√d，有 mean s=0。则

\[
g_B(q)=\log|B|+q^\top\bar k/\sqrt d+
\underbrace{\log\left\langle e^{s_j}\right\rangle_B}_{\psi_B(q)\ge0},
\]

\[
m_B(q)=\bar v+
\frac{\left\langle e^{s_j}(v_j-\bar v)\right\rangle_B}
{\left\langle e^{s_j}\right\rangle_B}.
\]

第一项缺失是 log-mass 的高阶统计，第二项是 value 与读取权重的关联。小 s 下，ψ 的首项是 Var(s)/2，m 的首阶修正是 mean[s(v−bar v)]。采用均值、再补 log|B|，只能恢复计数，不能恢复这两个非均匀项。高频相位抵消是造成它们变大的可能机制，模态标签本身不出现在公式中。

如果对全部目标 queries 都有 q_aᵀ(k_j−bar k)=0，则每个原子在块内的 logit 相同。使用 bar k、bar v 和 log|B| 的 multiplicity 可在这些查询上精确替代这个来源块，即使内部包含多个模态、values 不同。前提还包括相同可见性；不同 queries 看到不同块成员时，计数与均值需要按其可见集合定义。这是一个 attention 来源接口的等价性，不意味着把这些 token 融成一个 residual token 后继续过 FFN 仍等价。

## 6. 原生纯模态块也会发生强相位抵消

在一个二维 RoPE 平面，旋转前 key 恒定，位置 p_j=p_0+j，最高频率 ω=1。共同 origin p_0 只增加一个单位模的相位因子，因此连续64个纯音频 token 旋转后的均值相量幅值为

\[
\left|\frac1{64}\sum_{j=0}^{63}e^{ij}\right|
=\frac{|\sin32|}{64|\sin(1/2)|}\approx0.0179716.
\]

这是 H3 原音频时钟下可以构造的纯数学例子；没有使用 H3 真实激活，也不表示 attention mass 或质量损失98%。它说明即使完全遵守“单声道连续64行”，一个高频分量的均值也可能几乎消失。原生分块提供正确身份，不提供内容或相位同质性的保证。

另一个一般 RoPE 的两原子构造展示怎样恢复；这里不假定 H3 的实际离散网格恰有相差 π 的位置。同模态两个 key 的相位为0和π，旋转前内容相同，某 query 得到 logits (+a,−a)，values 为(+1,−1)。则

\[
Z=2\cosh a,\quad U=2\sinh a,\quad o=\tanh a.
\]

旋转后 key 和 value 分别均值都为0；去相位只保留均值、再把它放回块中心也不能恢复两者原来的对应关系。若保留这两个位置所产生的响应，则用 log-mass=log(2cosh a)、conditional value=tanh a，可精确表示原读取。一般块可保留原子、多个响应代表或上述必要矩；应由误差与成本选择，不能仅靠“恢复一个中心相位”保证近似正确。

## 7. 功能几何如何从原结构中得到？

固定同一层、同一个 head 和共同当前入口，使用这一次下一层读取的 queries 与 post-RoPE keys，可以定义

\[
G_Q=\frac1d\sum_a w_a q_a^+(q_a^+)^\top,\quad w_a\ge0.
\]

两个 key 在这组读者下的均方 logit 差为

\[
(k_i-k_j)^\top G_Q(k_i-k_j)
=\sum_a w_a\left((q_a^+)^\top(k_i-k_j)/\sqrt d\right)^2.
\]

给定查询集合与权重后，这是查询测量诱导的半正定二次型，其平方根给出可能退化的距离。它可用于审查 summary 是否将可区分的 keys 混在一起。它不包含 value，不能单独决定删边的重要性，也不保证低秩；若只采部分读者，未覆盖方向仍有不确定性。

若使用 KNorm 后、RoPE 前的内容 κ_i，正确的跨位置差为

\[
\big(R(p_i)\kappa_i-R(p_j)\kappa_j\big)^\top G_Q
\big(R(p_i)\kappa_i-R(p_j)\kappa_j\big).
\]

这里 R 包括 H3 未旋转的32通道上的恒等映射。也可把读者分别拉回 r_ai=R(p_i)ᵀq_a/√d；两个位置通常对应不同拉回。把原位置替换成新展平编号，或直接对 κ_i−κ_j 使用同一未运输度量，衡量的已是另一个问题。

对于局部行精修，应该使用完整差分

\[
D_{aG}=\sum_{i\in G}(\Delta u_{ai}-o_a^0\Delta z_{ai}).
\]

固定参考 query、并且分母变化受控时，组内强抵消可能使共同修复或共同保持对本次接收者读出更稳定；实际后果仍由第2.2节的完整比值给出。这与 summary 希望组内读取相似是不同要求。仅以“功能相近”给所有分组动作使用一个聚类指标仍然过粗：

| 要共享的东西 | 真正需要比较的关系 |
| --- | --- |
| GPU 搬运与归约块 | 地址连续性、执行密度、数据复用；保持原身份即可 |
| 多个 queries 的同一路由 | 它们所需 source 支持的兼容程度；支持并集会多大 |
| 一个近似 source 代表 | 原读者下 log-mass 与 conditional value 是否可共同近似 |
| 若干行的共同精修开关 | 有符号后果如何相加，是否保持了重要抵消 |

原生网格、同媒体时刻和模态角色都可以产生低成本候选分组；是否采用，取决于本次具体动作的误差与完整执行成本。Query 分组、KV 分组和物理搬运不必使用同一个划分。

## 8. 由此对方案作出的具体修订

1. 保留原 row ID、position ID、role、modality、timestep、instance 和 K/V 配对。逻辑稀疏矩阵在原身份域定义，物理 packing 是另外一层映射。
2. 对本轮受保护 S 行保持原读取；在只允许整块开关的 kernel 上优先按完整/近似角色分区，边界混块完整执行，或使用独立 query 执行域。S 内部混合模态无需自动拆开。
3. VV 的候选分区先包括原生立方体、空间条带、时间纤维，再比较原读者诱导的响应分组。此举不改原 RoPE，也不把4³设成不可违反的单位。
4. 对评分摘要，用原读者下的 log-mass、value关联及评分误差评价；对实际删边，用下一层读出后果评价。两者分别留有 oracle 对照。
5. 在同 router、候选集、硬块预算和 teacher 查询预算下，对比当前 attention 重建、当前 block 出口重建、真实 next-S 目标。仅训练 router 只能在既定支持家族中选择；它不能解除一个硬混合块中被绑定的开关。训练骨干则能改变表示、相位频段使用和信息路由，这属于另一个适配条件。

## 9. 文献能否证明“跨模态分块会坏”？

[StripeAttn](https://arxiv.org/html/2612.12344v1) D.4 比较切断 audio-query→video-key 或反方向读取。后者还移除 audio 对 router 的贡献，避免通过选边重开音频影响。它检验的是跨模态信息路径，不能被改写成“物理块跨模态导致退化”。

同文 D.2 比较64-token query 分组与严格按42-token视频空间行分组；在其配对重评中没有检出逐样本指标显著差异，延迟分别为122.57与123.44秒。此证据只为该设置下未见显著损害提供旁证，不能由“未显著”推成严格等效，更不能扩大为所有混模态块等效。排除普遍必坏命题的严格依据，是前面的精确置换关系和数学反例。

[SpargeAttention](https://arxiv.org/html/2502.18137v3) A.1 在位置编码后重排 Q/K/V，并逆置换输出；联合视觉语言模型只重排视觉 token。该组5个 prompts、固定已选超参数的结果中，随机布局的 L1 误差仍在同一量级，稀疏率则明显降低；这是“布局可能首先影响效率”的已有旁证，不是跨模态混合消融。

作者实现 [Occipital-Labs/h3-sparse-attn](https://github.com/Occipital-Labs/h3-sparse-attn/tree/4ad4541c54c4d68657ec0d2bafa12c09f6d8ff62) 在原 norm/RoPE 后把整序列按128连续切块，没有 modality 边界参数；当前所见 tests/bench 是随机张量的 kernel 验证，不能视为混块 H3 质量证明。本轮读到的 [Spark-H3 main README](https://huggingface.co/Aazeus/Spark-H3/blob/main/h3_sparse_attention/README.md) 则将边界 mixed tile 默认 dense，并另给 query-only padding 路径。页面标示最后修改为 [a506693c8410c3d3a1bb0693de2d774c0781a176](https://huggingface.co/Aazeus/Spark-H3/commit/a506693c8410c3d3a1bb0693de2d774c0781a176)；本轮成功读取的是 main 文件与该 commit 页面，固定 commit blob 未成功打开，未作 kernel 逐行核验。两者显示不同实现策略，均未构成控制预算、坐标与路由后的混模态因果比较。

因此，本轮可以严格排除“只因跨模态就必然变差”，并给出具体坏处的条件；H3 上哪些分区更优，仍需控制变量的真实观测。

## 10. 下一步只保留能区分原因的观察

| 对照 | 固定什么 | 改变什么 | 解决哪个判断 |
| --- | --- | --- | --- |
| 纯布局检验 | Q/K/V、原位置、逻辑边、逐行元数据 | 原布局/混排布局 | 是否发生了地址或 position bug |
| 分区检验 | token数、原身份、精确逐token读出、实际预算 | native/混模态/同步候选分区 | 块共同开关造成何种可行支持差别 |
| 摘要检验 | 同一分区、同一原 query/source | 均值评分/真实块响应评分 | 退化来自评分还是分区 |
| 教师位点检验 | router、训练样本、硬预算、局部 teacher 成本 | 本层输出/block出口/next-S 目标 | 真实未来读者是否提供额外有效监督 |

记录原逻辑pair、实际执行tile、额外FFN/next-KV、cache寿命与端到端时延；next-S 误差按音频L/R、文字和参考角色分开，同时看目标视频与完整音画输出。均匀采样、同时间跨模态配对等仅作为候选与对照，不预先宣称有质量优势。

数学反例与坐标/计数核查程序：`assets/receiver_lookahead/mixed_geometry_oracle.py`，结果：`mixed-geometry-results.json`。它们使用 Float64 合成张量，验证等价式和反例；不代表 H3 checkpoint、训练或 GPU 性能。
