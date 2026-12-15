# 从相位约束到可执行恢复：八类数学构造及其来源

日期：2026-12-15。对象：固定原 token 身份、原 RoPE、原模态/声道/媒体坐标的 H3 注意力。本文件提供文献构造与迁移推导；没有 H3 权重、GPU、速度或音画质量实验。文献的模型结果不移作 H3 结论。

## 1. 先把恢复对象写成两个函数

令原模型归一化与 RoPE 后的特征为

\[
x_i=d^{-1/4}R(p_i)q_i,\qquad y_j=d^{-1/4}R(p_j)k_j.
\]

若原模型有额外 attention scale，则吸收其原值；不得由新的摘要维数重新生成 scale。对原 token 集合组成的块 \(B\)，需要恢复的是

\[
Z_B(x)=\sum_{j\in B}e^{x^Ty_j},\qquad
U_B(x)=\sum_{j\in B}e^{x^Ty_j}v_j.
\]

\(Z_B\) 表示块对共同分母的贡献，\(U_B\) 表示其带内容的贡献。所有模态沿同一个 query 的归一化为

\[
o(x)=\frac{\sum_B U_B(x)}{\sum_B Z_B(x)}.
\]

压缩一个块，可以理解为压缩经验测度 \(\mu_B=\sum_{j\in B}\delta_{(y_j,v_j)}\) 对一族查询的积分响应。这一表示把位置保留在原 \(y_j\) 内，并显式保留 key 与 value 的关联。

**本轮重构得到的共用接口。** 取 query 锚点 \(a\) 和 key 中心 \(b\)，有精确恒等式

\[
e^{x^Ty}
=e^{x^Tb}\,e^{a^T(y-b)}\,e^{(x-a)^T(y-b)}.
\tag{A}
\]

于是只近似最后一个残差核，前两项保留。第一项可在单块的 \(U_B/Z_B\) 中消去，但在多个块、多个模态之间比较质量或组合读出时必须恢复。这里有效的近似尺度是 \(\|x-a\|\|y-b\|\)，不是视频 token 的物理距离。

若对整个分母、分子满足 \(|\widehat Z-Z|\le\epsilon Z\)、\(\|\widehat U-U\|\le\eta Z\)，且 \(\epsilon<1\)，则直接相减可得

\[
\|\widehat o-o\|
\le\frac{\eta+\epsilon\|o\|}{1-\epsilon}.
\tag{B}
\]

因此恢复计划应同时报告分子、分母、二者相关性和最终写回；单独恢复一个块的归一化输出不足以保持该块在联合注意力中的份额。

## 2. 解法谱总览

| 构造 | 文献提供的数学结构 | 实际保留/恢复什么 | 省算来源与适用位点 |
| --- | --- | --- | --- |
| P01 原位置上的内容复用 | RoPE 群作用；DyMU 的复制映射与虚拟展开 | 原位置的相位；共享内容在各位置的读取 | QKV/逐 token 算子复用；并不自动消除平方 attention |
| P02 与旋转交换的通道压缩 | RACE 的不变子空间/完整旋转对 | 保留通道上的原旋转作用 | 缩小 QK 维数；裁剪误差与 RoPE 实现等价分开 |
| P03 正特征核摘要 | Performer/FAVOR+ 的正随机特征 | 近似指数核及其分子、分母积分 | 全局或块级特征汇总；适合不需逐边输出的尾部 |
| P04 局部混合矩 | TaylorShift 的张量积重排；局部指数展开 | key 矩和 key–value 混合矩 | 在小查询/键残差域中，以低阶函数代替逐 token 读取 |
| P05 正权原子摘要 | Tchakaloff/Carathéodory 的有限观测匹配 | 选定查询与扰动的积分；原位置原子 | 用少量原 token 和正权重重现指定响应 |
| P06 查询族 coreset | 注意力 discrepancy/同时平衡理论 | 受限查询族上的整个注意力函数 | 为摘要尺寸和查询域选择提供结构性依据 |
| P07 近场精算与远场展开 | Fast Gauss Transform、FMM/层次低秩 | 难块精确、光滑块局部核响应 | 用可检验的核光滑性决定展开阶数与精算边界 |
| P08 原 query/key 的响应插值 | Nyström/CUR 的矩阵插值 | 从少数真实行列推断其余响应 | 少量真实相位探针覆盖 query–key 交互，减少全矩阵读取 |

下面把论文事实与本轮向 H3 的构造分开说明。

## P01：内容可以压缩，位置仍逐个存在

### 来源与已读范围

- [RoFormer v5](https://arxiv.org/html/2104.09864v5)，§3.2–3.3，式 11–19；原生旋转、相对相位与其线性注意力变体。
- [DyMU v2](https://arxiv.org/html/2504.17040v2)，§3.1–3.2，式 6–11、复杂度和近似边界。
- [作者实现，固定 3770d6a](https://github.com/MikeWangWZHL/dymu/tree/3770d6add8fd9b972ae611f3f3b16a552dea13cc)，默认与 exact-VTU 两条 attention 路径。

**论文的构造。** 用 one-hot 复制矩阵 \(M\in\{0,1\}^{N\times n_u}\) 表示全长内容 \(E=ME_u\)。逐行算子满足 \(f(ME_u)=Mf(E_u)\)。RoPE attention 则使用每个原位置的 cos/sin 与 \(M\) 恢复 logits，随后进行全长 softmax。注意力输出通常不再具有原重复关系，作者再对同组输出平均，这一步是近似。初始视觉 token 合并本身也近似；阈值采用前向图像校准，无额外微调。

### 具体恢复式及其用途

每个二维旋转对分别令 \(C=\operatorname{diag}(\cos\theta_i)\)、\(S=\operatorname{diag}(\sin\theta_i)\)，并令

\[
G=Q_{u,1}K_{u,1}^T+Q_{u,2}K_{u,2}^T,
\quad H=Q_{u,1}K_{u,2}^T-Q_{u,2}K_{u,1}^T.
\]

全位置的 logits 贡献为

\[
A=CMGM^TC+SMGM^TS+SMHM^TC-CMHM^TS.
\]

各频率对求和后按原 scale、原 mask 做 softmax。这个式子明确回答“压缩内容后如何恢复原位置”：保留复制映射和原相位，每个副本恢复自己的角度。若 \(E=ME_u\) 真正成立，这一层读取可保持；若 \(E\approx ME_u\)，只把内容近似误差与位置改动分离开。

### 源码成本核查

默认 [llava_llama.py](https://github.com/MikeWangWZHL/dymu/blob/3770d6add8fd9b972ae611f3f3b16a552dea13cc/LLaVA/llava/model/language_model/llava_llama.py) 的 `CustomLlamaAttention.forward`：先在 unique 状态上执行 QKV，再 `index_select` 展开到原长度，施加原 RoPE，调用完整 attention，最后平均回 unique 状态。因此明确省的是投影与逐 token 计算；attention 仍读取全长。

所谓严格分解路径 [llava_llama_w_exact_vtu_attn.py](https://github.com/MikeWangWZHL/dymu/blob/3770d6add8fd9b972ae611f3f3b16a552dea13cc/LLaVA/llava/model/language_model/llava_llama_w_exact_vtu_attn.py) 的 `vtu_atten_kernal` 实际展开 `QK_dot/QK_cross` 为 \((B,H,N,N,D/2)\)，再逐频率乘相位并归约；后续完整 softmax、AV。因此该实现仍有 \(O(N^2D)\) 运算及大中间量。论文简写的 \(O(n_uND)\) 不能用作这份实现的真实复杂度。作者 README 也说明全长 SDPA 更快，故作为默认。

**向 H3 迁移。** 共享内容时还必须共享调制条件：同一内容配不同模态、时间索引或 gate，不能直接共用逐行结果。可优先在固定入口、重复内容与末端逐行算子研究此方案。它是精确位置恢复的参考，真正减少 attention 交互还需要下面的响应摘要。

## P02：用与原旋转交换的投影，避免恢复完整通道

### 来源与已读范围

[RACE v1](https://arxiv.org/html/2610.28385v1)，§3.1–3.4，Theorem 1，Appendix A.3、§4 与 A.7。

**论文的构造。** 共享 Q/K 坐标选择与 RoPE 交换，当且仅当保留完整的非退化旋转对。选出的 pair 沿用原频率与顺序，并保留原 attention scale；按新的维数重新生成频率会改变预训练位置关系。作者依据 Q/K 联合能量选择 pair。正文全部报告结果包含约 1M tokens 的 KL 恢复训练，尽管选择统计本身只需前向校准。

### 具体实现与边界

按列向量约定，选取矩阵 \(P\) 应满足

\[
P^TR(p)=R_S(p)P^T.
\]

于是只保留某些完整旋转对，在缩小空间中应用对应的原旋转，等于在原空间旋转后选取这些坐标。被删除通道对 logits 的贡献仍是近似误差。

实现时记录 `(原 pair ID, 原频率, 所属位置轴, 物理两坐标)`，让 Q/K 使用同一映射。通道压缩减少 QK 的 feature 维，和原 token 集合上的分块相互独立。

**H3 必须补的条件。** 如果 Q/K 归一化统计跨越被裁维度，先缩小投影会改变该统计。严格的第一版应在原 norm 后选择 pair；若要将选择折入权重，必须保留原归一化标量/统计，或把改变后的 norm 纳入适配。RoPE 的交换关系只覆盖旋转，不覆盖整个前处理链。

## P03：对原旋转后的特征做核映射，然后聚合

### 来源与已读范围

[Performer v4](https://arxiv.org/html/2009.14794v4)，§2.2–2.4、式 3–8、Appendix B。正随机特征使指数内积核可被非负特征内积估计，使用关联律先汇总 K/V；正交采样降低估计方差。注意力比值的估计不是由核估计无偏直接推出的无偏量，预训练模型的替代效果也仍需验证。

### 原生 RoPE 的明确构造

定义

\[
\phi_r(x)=m^{-1/2}\exp(\omega_r^Tx-\|x\|^2/2),\qquad
\omega_r\sim\mathcal N(0,I),
\]

则 \(\mathbb E[\phi(x)^T\phi(y)]=e^{x^Ty}\)。块摘要为

\[
s_B=\sum_{j\in B}\phi(y_j),\qquad
T_B=\sum_{j\in B}\phi(y_j)v_j^T.
\]

查询时恢复

\[
\widehat Z_B(x)=\phi(x)^Ts_B,\qquad
\widehat U_B(x)=\phi(x)^TT_B.
\]

**操作顺序是原 norm → 原 RoPE → 特征映射 → 聚合。** 原相位在非线性特征内产生作用，然后才积分；不存在用一个中心角度代替全部原角度的步骤。摘要构建约 \(O(|B|m(d+d_v))\)，查询约 \(O(m(d+d_v))\)，每块 payload 为 \(m(1+d_v)\)。真实可用的 \(m\) 和数值稳定性决定收益。

式 (A) 还允许在较小的残差特征上做正映射：把 \(e^{a^T(y-b)}\) 作为构建权重，把 \(e^{x^Tb}\) 恢复到块贡献。这个局部化是本轮迁移构造。

**一个容易混淆的近邻。** RoFormer 式 19 是先映射非负特征，再旋转分子、保留未旋转分母；作者明确其权重不再严格是概率。它是不同注意力构造，不能直接称为冻结 H3 softmax 的恢复公式。

## P04：恢复局部混合矩，避免指数与池化的不交换

### 来源与已读范围

[TaylorShift v2](https://arxiv.org/html/2403.02920v2)，§3.1–3.3、式 1–3。它把二阶 Taylor-softmax 通过张量积重排为线性于序列长度的计算；这种重排对其多项式核精确，对原指数核仍是替代。完整 feature 维数为 \(O(d^2)\)，其代价包含 \(O(Nd^3)\)，所以线性于 N 不等于在短块上更快。

### 面向 H3 块的局部版本

取 \(u=x-a\)、\(t_j=y_j-b\)、\(w_j=e^{a^Tt_j}\)。对多重指标 \(\alpha\) 保存

\[
m_\alpha=\sum_{j\in B}w_jt_j^\alpha,
\qquad M_\alpha=\sum_{j\in B}w_jt_j^\alpha v_j.
\]

以阶数 \(p\) 恢复

\[
\widehat Z_B(x)=e^{x^Tb}\sum_{|\alpha|\le p}\frac{u^\alpha m_\alpha}{\alpha!},
\quad
\widehat U_B(x)=e^{x^Tb}\sum_{|\alpha|\le p}\frac{u^\alpha M_\alpha}{\alpha!}.
\]

若所有 \(|u^Tt_j|\le\rho\)，逐项余项不超过 \(e^\rho\rho^{p+1}/(p+1)!\)，乘相应 \(w_j\) 求和即可得到 Z 和 U 的绝对误差界。值项用 \(\|v_j\|\) 加权。这个界直接指导缩小 query 区域、细分块或提升阶数。

一阶混合矩中的 \(\sum w_jt_jv_j^T\) 保留“哪个方向的 key 对应哪个 value”。只保存 \(\sum w_jt_j\) 与 \(\sum w_jv_j\) 的乘积会遗漏这一关联。

完整 \(d=128\) 的二阶对称基已有 \(1+d+d(d+1)/2=8385\) 项；对 64-token 块逐块保存通常不合算。可在实测低维 query 方向中构造矩，但投影残差须另计，不能以数学降维代替误差检验。

## P05：用少量原 token 的正权组合，精确保留指定观测

### 来源与已读范围

[Bayer–Teichmann，Tchakaloff 定理证明 v2](https://arxiv.org/pdf/math/0502473)，Definition 1、Corollary 2、Theorem 2。Corollary 2 允许对有限维可积观测映射 \(\varphi\) 找到正权支持点，准确匹配其积分；多项式矩是特例。定理给的是有限观测的表示，并不自动给出小于原 token 数或廉价的算法。

### 一种可直接编码的恢复器

选择少量原 query 锚点 \(x_s\) 和需要保持的 value 读出 \(Lv_j\)，构造每个原 token 的观测列

\[
f_j=\left[1;\{e^{x_s^Ty_j},\ e^{x_s^Ty_j}Lv_j\}_{s=1}^{r_q}\right].
\]

原块目标为 \(b=\sum_j f_j\)。寻找非负权重 \(\lambda\)，使

\[
F\lambda=b,\qquad \lambda\ge0.
\]

存在支持数至多为有效观测维数的解。直接构造可从全 1 权重开始，反复找 \(Fz=0\)，按保持非负的最大步长更新 \(\lambda\leftarrow\lambda-\eta z\)，每次消去一个非零权重；也可使用数值线性规划/非负求解。构建成本与数值条件必须单列。

读取时仅使用支持上的**原旋转后 key、原 value 和原位置**，对 kernel 乘 \(\lambda_j\)，等价于向 logit 加 \(\log\lambda_j\)。这保留 anchor 上的 Z 与指定 U，不会将多个原位置伪装成一个新位置。

可以向 \(f_j\) 加入查询方向导数

\[
e^{x_s^Ty_j}(h^Ty_j)[1;Lv_j]
\]

或明确的局部模态扰动响应，进一步约束一阶功能。每增加一种观测都可能增加支持数；若观测维数超过块大小，就没有压缩保证。完整 U 与低维功能读出的保证范围应分别报告。

## P06：为整个查询族构造 coreset，并由查询域控制尺寸

### 来源与已读范围

[Nearly Optimal Attention Coresets v1](https://arxiv.org/html/2605.05602v1)，§1–3、§4 halving、§5 simultaneous balancing、§6 lower bounds。作者对有界 key/value 与有界 query 范数证明 attention coreset 尺寸界，使用 discrepancy 同时控制分子、分母与 key 中心。最坏情形尺度含 \(e^\rho\)，其中 \(\rho\) 是适当归一后的查询半径；它不是任意真实模型上都小的保证。

### 从理论得到的构造选择

把“全模型所有 query”缩成当前 head、阶段、模态方向和有限局部窗口中的 query 集合。在式 (A) 中，控制残差 query 与 key 半径，使有效 \(\rho\) 变小；各块仍恢复原前因子。分母与分子用**同一子集/权重**处理，使组合后的误差可以套用式 (B)。

该理论为查询依赖摘要提供动机，不提供 H3 的实际小摘要规模。实际优先构造 P05 的有限观测解与留出 query 检验，再衡量是否需要更强的全域保证。

[Query-Oblivious Coresets for Softmax Attention](https://arxiv.org/abs/2609.06327) 是已检得的后续线索。当前工具未取得 v3 主源全文，搜索摘要版本还存在模型名称/半径数字差异，本文件不使用其定量结论。

## P07：把难以概括的块精算，把可展开的块变成局部场

### 来源与已读范围

- [Greengard–Strain，The Fast Gauss Transform，Yale 原报告](https://engineering.yale.edu/application/files/8217/3713/8235/tr718.pdf)：已读扫描页上的 Hermite/Taylor 展开及 §4 算法；原方法按源与目标分布选择直接求和、展开及中心转换，常数依赖维数与精度。
- [FMMformer，NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/file/f621585df244e9596dc70a39b579efb1-Paper.pdf)：§2–3、式 2–3。它采用近场带状项加远场低秩项，原文明确机器学习特征不一定满足经典 FMM 的分离假设，实际使用可训练映射。其模型结果不是冻结 H3 的替换保证。

### 指数 attention 与 Gauss 核的精确联系

\[
e^{x^Ty}=e^{\|x\|^2/2}\,e^{-\|x-y\|^2/2}\,e^{\|y\|^2/2}.
\]

分母可视为带 key 权重的 Gaussian 势，分子的每个 value 分量是相同核下的另一组源强度。因此一个核展开可同时服务 \([1;v_j]\)。式 (A) 是适于局部 query/key cell 的另一种中心化形式。

**H3 的具体组织方式。** 原生视频/音频/文本坐标负责分组、映射与硬件装载；是否允许低阶展开，依据当前旋转后 Q/K 的残差尺度与核误差。跨模态 token 在原生媒体空间没有共同的欧氏距离，不能把“视频很远”直接解释成“低秩远场”。

可先用低阶摘要估计误差，对超预算块执行原 token attention；合并层次块时，更新中心和展开系数，保留前因子与质量。原 token 集合保持不变。完整 128 维 FGT 的维数常数很大，因此优先考察有限 query 方向或低阶局部基，而非直接移植物理三维求解器。

## P08：用真实相位的少量行列重建读取函数

### 来源与已读范围

[Nyströmformer v3](https://arxiv.org/html/2102.03902v3)，Algorithm 1、式 14–17、复杂度与训练设置。原方法用 query/key landmarks 和一个小矩阵伪逆构造三因子近似，训练与微调该模型。论文使用 segment-means landmarks；这种选择需要根据 H3 原相位另外评估，原模型的指标不能作为直接替换证据。

### 避免相位池化的适配方式

对一个实际块对的未归一化核矩阵

\[
E_{ij}=e^{x_i^Ty_j},
\]

选取原 query 行集合 \(I\)、原 key 列集合 \(J\)，计算

\[
C=E_{:,J},\quad W=E_{I,J},\quad R=E_{I,:}.
\]

以 \(\widehat E=CW^\dagger R\) 恢复响应。直接计算

\[
\widehat U=CW^\dagger(RV),\qquad
\widehat Z=CW^\dagger(R\mathbf1).
\]

这避免先构造中心 token；每次测量都使用原相位。低秩并且所选行列覆盖其秩时，矩阵插值可以精确；一般情况下取决于谱和选点。这里是针对未归一化核的 CUR/Nyström 迁移式，与原论文的三个分别 softmax 因子应区分。

代价包括探针与所有源 key 的读取、所有 query 与少量列的读取、小矩阵求解和最终乘法。Q 与 K 不同时矩阵一般非对称，不能直接套用 PSD Nyström 定理。伪逆也可能产生负系数；应监控 Z、近似残差与值读出，或使用另行定义的正基拟合。对估计失败的块增加行列或恢复精算，其代价计入总成本。

## 3. 与已有 DiT 路线怎样连接？

这些构造共享的对象是 \(Z,U\)，因而不能把“恢复分子和分母”本身称为新增机制。已有审计记录了 QUASAR 的 query 自适应尾补、ReSS 的写回误差/集合交换，以及 Frame Attention 的条件模板。这里扩充的是**尾部贡献如何表示、如何构造、如何从原位置求值**。

| 已有组成 | 本轮可增加的构造 | 最有区分力的比较 |
| --- | --- | --- |
| 几何分块与 Top-p | 双中心化残差半径、混合矩、原 query/key 行列探针 | 相同 tile 与评分预算下，哪些块因相位/内容相关性被重新判断？ |
| query 自适应尾补 | 正核特征、局部矩、正权观测匹配 | 保持相同精确集合，比较 Z、U、真实写回和声画响应，而不混入路由收益 |
| 写回度量 | 将 \(W_O\) 后的观测加入摘要匹配 | 同一摘要大小是否降低实际写回；低维观测遗漏方向怎样表现？ |
| 条件模板 | 随 head/层/步更新的局部响应摘要 | 固定模板与当前统计的差异，是否由查询半径或相位变化解释？ |
| 训练适配 | 保持原相位的受限基/正权选择器 | 参数学习是否减少所需摘要维数和误差，成本是否优于免骨干训练构造？ |

### 一个具体的混合执行器

1. 由原 metadata 建立逻辑块与物理 tile 映射。
2. 为每个源块建立当前 \(Z/U\) 摘要，按实际 query 域选择 P03/P04/P05/P08 之一。
3. 对已决定精算的集合 \(S\)，用原 token 贡献；摘要只覆盖 \(B\setminus S\)，避免重复计数。
4. 通过共同 log-sum-exp 尺度合并各模态的 \(Z,U\)。块前因子与 multiplicity 均恢复。
5. 对跨模态功能探针，将指定的 value 读出、方向导数或成对扰动添加到摘要目标；记录为有限观测保持，而非整个模型等价。
6. 保存每个摘要的权重版本、head、层、去噪调用、原 token 集合、原坐标与 query 域。超域时重新构建或精算。

真正要比较的是：摘要构建、探针、搬运、恢复、精确块、无效回退的总时间，是否低于被替代的原交互；以及被保留的响应是否与目标音画功能一致。不同表示对应不同的误差—成本曲线，这正是研究谱系可以提供的可执行知识。

## 4. 给实现阶段的四项明确检查

- **纯坐标换基检查**：对所有向量施加同一个正交变换应保持 logits；把每个 key 单独去相位后只保留均值则需要额外恢复信息。
- **相位–内容关联检查**：构造两组有相同内容均值和相同相位直方图、但内容与相位配对不同的块。独立平均应失败；联合矩/原位原子应区分它们。
- **key–value 关联检查**：保持 key 集合、value 均值相同而交换 value 的配对。只存 key 矩加 value 均值应失败；混合矩/原子摘要应恢复变化。
- **跨块质量检查**：保持每块归一化输出相同、改变其 \(Z_B\)。共同读出应改变；恢复器必须保留这种竞争，而不能把各模态单独归一化后拼接。

这些检查直接检验恢复表示保存的对象。通过它们之后，再进入 H3 的真实层/步观测、模型适配和 GPU 实现。
