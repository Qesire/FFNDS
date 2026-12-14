# H3：利用原生跨模态行列重构视频注意力，并稀疏精算剩余交互

更新：2026-12-14（北京时间）。本文接续用户已经提出的基线：按模态固有几何分块，以保留原 RoPE 的 Q/K 做块评分，选 Top-p，保护音频、立体声和条件连接，再执行原 token 注意力。新的研究问题是：受保护的跨模态计算本身，能否提供近似大量 VV 交互的表示，从而改变需要逐 token 精算的对象？

本文是算子推导与可执行合成验证。尚未运行 H3 权重、训练、GPU 内核或声画生成评测。[05D](05D_H3_FUNCTIONAL_SPARSE_METHOD.md) 中的跨模态响应探针继续用于诊断；本篇把当前方法主线推进到原生联合注意力的结构分解。代码对象仍绑定 Diffusers `7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9` 的 MiniMax-H3-Base-FL2VA 公开全注意力路径。

## 1. 联合注意力已经提供了哪些可复用计算

记视频 token 集合为 V，受保护的上下文、音频与参考条件集合为 S。S 表示角色集合，可能含有参考视觉 token；只有在其规模相对 V 较小时，下文的成本优势才可能充分体现。

固定一层一头，令 q、k 为实际完成 Q/K 归一化及 RoPE 后的向量，v 为原 Value：

$$
L_{ij}=q_i^\top k_j/\sqrt d,\qquad W_{ij}=e^{L_{ij}},\qquad
o_i=\frac{\sum_jW_{ij}v_j}{\sum_jW_{ij}}.
$$

整个未归一化核分成

$$
W=\begin{bmatrix}W_{SS}&W_{SV}\\W_{VS}&W_{VV}\end{bmatrix}.
$$

若原保护策略使 S 的 query 行读取全部 token，且 V query 保留全部 S keys，那么三个边界块已经计算，主要稀疏对象是 VV。可以选择少数真实 S query 行与 S key 列，研究它们对 VV 的重构能力。若保护策略只保留 V→S，则还需要为选定 S query 增加对全部 V 的扫描，其成本约为 O(r_qNd)，不能视为原有开销。

H3 的共享投影、统一 QK 归一化与共同位置表示使这些行列直接处于同一个核中。数学条件是双向联合注意力；采用不同模态投影、随后执行联合 attention 的双流模型也可能满足。Wan 式分开的 video self-attention 和 text cross-attention 不提供同一核里的 S→V query 行。[H3 模型说明](https://huggingface.co/MiniMaxAI/MiniMax-H3#h3-omni-transformer) · [固定 Transformer 源码](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py)

## 2. 四个位置的混合差分隔离出剩余交互

为视频 query i 选真实 S query 锚 a，为视频 key j 所在几何块选真实 S key 锚 b。双线性展开给出精确恒等式：

$$
\boxed{L_{ij}=L_{ib}+L_{aj}-L_{ab}+r_{ij}^{ab}},\qquad
\boxed{r_{ij}^{ab}=\frac{(q_i-q_a)^\top(k_j-k_b)}{\sqrt d}}.
$$

因此

$$
\boxed{W_{ij}=\underbrace{\frac{W_{ib}W_{aj}}{W_{ab}}}_{W^0_{ij}}e^{r_{ij}^{ab}}}.
$$

三个用于重构的项来自 V→S、S→V 和 S→S，均使用同层入口。r 是四角 logit 的混合差分：它度量两侧相对模态参照的差异相遇后，还产生多少额外交互。它也等于 log cross-ratio：

$$
r_{ij}^{ab}=\log\frac{W_{ij}W_{ab}}{W_{ib}W_{aj}}.
$$

在额外行偏置或列偏置下，四角差分保持不变；这些可分离偏置由边界项承担。q_i=q_a、k_j=k_b，或两个差向量正交，均足以令 r=0。向量各自相近是充分条件的一种，真正需要近似的是两侧差异的相互作用。

这份恒等式对任意合法 Q/K 成立。由此提出的近似是：在一部分块上令 e^r≈1，以正基底 W⁰ 表示它们；在剩余块上计算真实 W。残差可能密集，能否利用其结构由 H3 观测决定。

直接使用 P_VS P_SV 会建立另一次两阶段传播，原 H3 同层没有先更新 S 再读取 S 的顺序。[Agent Attention](https://arxiv.org/html/2312.08874v3) 已明确采用这类聚合和广播。这里复用的是同一次联合匹配的数值行列，所有状态仍来自同一层入口。

## 3. 小字典跨多个几何块共享，才会形成不同的计算结构

令几何 key 块为 B，共 G 块。选择 r_q 个真实 S query 锚和 r_k 个真实 S key 锚。视频 query i 分配到 a(i)，每个几何块分配到 b(B)。实际 GPU 执行可以让一个 query tile 共用 a，保留每条 query 的原始 q。

在选中锚 query 的原生 S→V 扫描中，记录来源受限的统计：

$$
Z_{aB}=\sum_{j\in B}W_{aj},\qquad
U_{aB}=\sum_{j\in B}W_{aj}v_j.
$$

普通 attention 输出 o_a 已混合所有来源，并丢掉绝对质量，不能直接代替这两个量。已有点积可以复用，块级分子与分母需要专门归约、导出。

把所有使用相同 key 锚 b 的几何块提前合并：

$$
Z^{\mathrm{group}}_{ab}=\sum_{B:b(B)=b}Z_{aB},\qquad
U^{\mathrm{group}}_{ab}=\sum_{B:b(B)=b}U_{aB}.
$$

对视频 query i 定义

$$
\alpha_{ib}=\exp(L_{ib}-L_{a(i)b}).
$$

全局 VV 基底便可计算为

$$
Z_i^0=\sum_b\alpha_{ib}Z^{\mathrm{group}}_{a(i)b},\qquad
U_i^0=\sum_b\alpha_{ib}U^{\mathrm{group}}_{a(i)b}.
$$

每条视频 query 只组合 r_k 份统计，而非遍历 G 个块的 Value 摘要。多个 query 锚负责不同的 query 区域；同一个 key 锚被多个异质几何块共享时，近似精度与复用程度之间存在直接取舍。

单锚版本更容易看清机制：

$$
o_i^0=\frac{U_{iS}+e^{L_{ib}-L_{ab}}U_{aV}}{Z_{iS}+e^{L_{ib}-L_{ab}}Z_{aV}}.
$$

它以原生 S query 对视频的读取为参照，并根据当前 video query 对 S key 的匹配调整视频份额。这是一个待修正基底，实际方法使用多个锚与精确块。

## 4. 精算块替换基底，整个序列仍用同一个分母

设 Ω_i 为需要精算的 VV 块。一个块的基底贡献是

$$
Z^0_{iB}=\alpha_{i,b(B)}Z_{a(i)B},\qquad
U^0_{iB}=\alpha_{i,b(B)}U_{a(i)B}.
$$

让选中块按原始 q/k/v 逐 token 精算，然后替换基底：

$$
\widehat Z_i=Z_{iS}+Z_i^0+\sum_{B\in\Omega_i}(Z_{iB}-Z^0_{iB}),
$$

$$
\widehat U_i=U_{iS}+U_i^0+\sum_{B\in\Omega_i}(U_{iB}-U^0_{iB}),\qquad
\boxed{\widehat o_i=\widehat U_i/\widehat Z_i}.
$$

这在数学上对应一个逐项为正的核：S 边界与精算 VV 位置使用原 W，其余 VV 位置使用 W⁰。替换时先扣掉同一块的基底贡献，避免重复计数。所有未精算 token 仍通过摘要提供质量与内容，因而这是全局近似加稀疏精确修正，不能把精算比例等同于其余连接全部消失。

实现应使用稳定尺度、FP32 累积及来源受限的 log-sum-exp。直接除两个很小的 W 或减去巨大基底可能数值不稳。可用 L_ib−L_ab 形成系数，或对未选集合做互斥归约。后一种方案的聚合成本也要计入。

这里精确保留的是跨模态 logits/未归一化权重。video query 对 S 的归一化概率仍取决于近似 VV 分母。若 S query 整行保持原计算，那么在相同层入口下，S 的本层输出精确；下一层入口可能已经受新视频状态影响。

## 5. 稀疏预算跟随补全误差，并控制模态竞争

对未精算块，若能给出

$$
|r_{ij}^{a(i)b(B)}|\le\epsilon_{iB},\quad j\in B,
$$

则

$$
\sum_{j\in B}|W_{ij}-W^0_{ij}|
\le Z^0_{iB}(e^{\epsilon_{iB}}-1).
$$

最便宜的确定性上界之一为

$$
\epsilon_{iB}\le
\frac{\|q_i-q_{a(i)}\|}{\sqrt d}
\max_{j\in B}\|k_j-k_{b(B)}\|,
$$

其中左侧可取实际最大残差；实际路由使用右侧作保守 ε。模态差异较大或差向量正交时，该界可能非常松。分方向投影、少量真实 key 代表和层头校准可以提供更紧估计，但采样估计应与确定性上界分别登记。

定义剩余质量误差上界

$$
R_i=\sum_{B\notin\Omega_i}Z^0_{iB}(e^{\epsilon_{iB}}-1).
$$

于是 |Z_i−Ẑ_i|≤R_i。对任何精确保留的跨模态 key，

$$
\boxed{\left|\frac{\widehat p_{ij}}{p_{ij}}-1\right|
=\frac{|Z_i-\widehat Z_i|}{\widehat Z_i}
\le\frac{R_i}{\widehat Z_i}}.
$$

同一关系适用于整组受保护模态的总份额。保护边的意义进一步落实到一个能控制的分母误差。

Value 保持原样时，有精确输出误差表达

$$
o_i-\widehat o_i
=\frac{\sum_{\mathrm{tail}}(W_{ij}-W^0_{ij})(v_j-\widehat o_i)}{Z_i}.
$$

若 R_i<Ẑ_i，可得

$$
\boxed{
\|o_i-\widehat o_i\|\le
\frac{\sum_{B\notin\Omega_i}Z^0_{iB}(e^{\epsilon_{iB}}-1)
\max_{j\in B}\|v_j-\widehat o_i\|}{\widehat Z_i-R_i}}.
$$

因此精算优先级可由质量、剩余交互和 Value 对比共同形成。高质量且被准确重构的块可以留在聚合分支；较低质量但重构失真显著的块可以得到精算预算。在线打分中的 Value 中心可先用基底输出，最终表达中的 Ẑ 与 ô 用于验收和必要的追加精算。

一个更简单的全行条件是 |r|≤ε：此时 |log Ẑ−log Z|≤ε，且

$$
\|p_i-\widehat p_i\|_1\le2\tanh(\epsilon/2).
$$

这些界描述当前 attention 输出。完整生成仍要测量速度预测、跨模态响应与声画结果。

## 6. 功能稳定对剩余交互提出更强条件

在某个 query 上 r=0，只说明当前点的核精确。如果固定 anchor 与 keys，query 改变 u，则

$$
r_{ij}(q_i+u)=r_{ij}(q_i)+\frac{u^\top(k_j-k_b)}{\sqrt d}.
$$

因此由正交造成的零残差，仍可能在下一次相关变化后变大。若关心扰动子空间 T，可以观察 key 差异在 T 上的投影；要保证一片邻域的输出稳定，就需在该邻域保持残差界。若 q_a、k_j、k_b 也变化，应对完整差向量乘积作有限差分。锚点分配切换的边界也要纳入观察。

这给 [05D](05D_H3_FUNCTIONAL_SPARSE_METHOD.md) 的功能诊断提供了具体作用位点：观察误差是否来自未精算交互对条件变化的响应，而非给所有稀疏方法附加同一套泛用导数分数。

## 7. H3 的 RoPE 几何决定哪些边界可能有效

本构造使用实际 post-RoPE q/k，因此原始位置关系进入四角 logits 和残差。它避免先把旋转后的 key 做普通均值，再误当完整块质量。近似阶段丢弃的 r 仍可能包含关键相位作用，post-RoPE 本身不构成误差保证。

在固定源码中，每头 128 维含 96 维旋转与 32 维直接通过；t/h/w 各有 16 对二维旋转。音频 h=0，左右声道使用不同 w 端点；视频具有空间网格与非均匀 latent 时间坐标。音频的时间覆盖与参考图像的空间覆盖不同。[固定输入坐标源码](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py)

可以按真实子空间分解 r=rᵗ+rʰ+rʷ+r⁰，判断误差来自哪个方向。rotate-half 实现中的通道实际为 t=[0:16]∪[48:64]、h=[16:32]∪[64:80]、w=[32:48]∪[80:96]、pass=[96:128]。直接通过的通道可能包含前层积累的位置相关内容，不能先验视为纯语义。

一个必要反例是同一旋转平面中 q_a=k_b=e₁，q_i=k_j=−e₁。忽略统一的 1/√d 缩放，真实 L_ij=1，边界重构得到 −3，剩余项为 4。未旋转内容可完全相同，差异仅来自相位。共同平移所有坐标保持这些点积与差向量范数，因此不能修复该差距。单独把锚点旋到视频位置会改变原边界，需要新的计算。

若完整原生锚点覆盖确有结构缺口，可研究按 t/h/w/pass 选不同实际来源切片组成复合锚点。其双线性恒等式仍成立，但复合向量已不是原 token，原生完整点积也不能直接提供所有分轴统计；应单独计入额外投影与归约。它是后续分支，首先检验原生边界的价值。

## 8. 连续时间与立体声怎样进入这个算子

全局统计覆盖全部视频块，因此未精算的远端帧仍有计算路径。不同时间的事件可能在统计中产生相同摘要，query 特有的时间区分由 r 承担。若事件时刻或运动连续性依赖这些剩余项，应把对应块加入精算支撑。已有连续条带可以作为初始最小支撑，再检验全局补全能否减少其成本。物理媒体时间、去噪步与层号继续分别记录。

立体声还有一个精确例子。对同一时间左右声道的 post-RoPE key/value 定义 k̄=(k_L+k_R)/2、Δk=(k_L−k_R)/2，v̄、Δv 同理。设 s=qᵀk̄/√d、δ=qᵀΔk/√d，则这对 token 对联合 softmax 的贡献为

$$
Z_{\mathrm{pair}}=2e^s\cosh\delta,\qquad
u_{\mathrm{pair}}=\bar v+\tanh\delta\,\Delta v.
$$

保护功能可以保存这个对称/反对称结构。直接平均丢失 δ 与 Δv 的耦合；δ=0 时当前反对称读出为零，其 query 导数仍含 ΔvΔkᵀ/√d。这是 latent 层的分解，左右 w 相位差也进入 Δk，即使波形近单声道仍可能非零。两个原点积变为两个 mid/side 点积，没有自然减少 QK FLOPs；该式用于明确保护对象，不作为加速证明。

## 9. 训练能够针对什么结构起作用

Training-free 版本保持模型参数，选择原生锚点、几何分组和精算块。锚点或路由的学习可以改善现有表示的使用，但不能直接改变固定输入上的 Q/K。

若局部观测支持本路线，再考虑 Q/K 适配。一个明确的结构目标为

$$
\mathcal L_{\mathrm{interaction}}=
\mathbb E_{(i,j)\in\mathrm{approx}}
w_{ij}\left[\frac{(q_i-q_{a(i)})^\top(k_j-k_{b(j)})}{\sqrt d}\right]^2.
$$

它应与原生成目标或 teacher 速度预测联合优化，并按需要加入相关扰动下的残差约束。训练希望让可聚合的远端交互在给定模态参照后更可分离，使必要的视频细节保留在精算块中。对所有 pair 强压残差为零会限制本来需要的交互，应把近似区、精算区和生成质量一起检查。

V/O 适配能够改变消息内容及写回，单独调整它们不保证上述 logit 残差减小。若改用独立学习的合成锚点，还应登记为额外模块；其收益与复用原生模态边界的收益分开报告。

## 10. 与最接近文献的关系

| 既有机制 | 已覆盖的内容 | 本提案需要单独证明的部分 |
| --- | --- | --- |
| [GlanceAttn](https://arxiv.org/abs/2612.08952) | 局部 group query 在每个块上产生 softmax 加权 K/V，log-partition 在锚点处取切线，精确块与虚拟块共同归一化 | 原生双向边界、跨多个几何块共享 key 字典能否用更低有效成本达到所需精度 |
| [Spark-H3](https://arxiv.org/abs/2611.24256)及[作者实现](https://github.com/zechengtang/Spark-H3/blob/main/h3_sparse_attention/README.md) | 当前公开配置每头以全局 video-mean query 生成逐物理块加权 K/V 和 log-mass，同时保留 context 精确路径 | 少量真实 S 行列能否提供更适合的共享分解；比较必须包含其现有 reweight 分支 |
| [PISA](https://arxiv.org/html/2602.01077v1) | 每块精算或近似、Taylor 修正、共同分子分母；作者代码有全局一阶 K–V 修正 | 由已知模态边界决定补全及混合交互残差，是否带来不同的压缩结构 |
| [Nyströmformer](https://arxiv.org/html/2102.03902v3) | 少量 landmarks、行列因子与小矩阵近似 attention | 原生边界复用的实际收益、正基底与局部精算成本；小矩阵重构本身已有先例 |
| [Agent Attention](https://arxiv.org/html/2312.08874v3) | 经过 agents 的两阶段聚合与广播 | 同层旧状态上的单次核近似，与额外两跳消息传播区分 |

尤其要比较 Glance 的单块切线：令 μ_aB 为 q_a 在 B 上的加权 mean key，则其 log Z 近似为 log Z_aB+(q_i−q_a)ᵀμ_aB/√d。我们的对应表达把 μ_aB 换成多个块共享的真实 k_b。Glance 的斜率在 q_a 处正确；共享 k_b 一般没有这个性质。换取的是多块提前聚合与原生计算复用。若 r_k 必须接近 G，或每块改回自己的 μ_aB，新的执行结构会退回已有逐块摘要族。

因此当前创新主张应落在“原生模态行列作为可复用边界＋双侧小字典跨块共享＋按交互剩余量分配精算”。恒等式、尾部补偿与共同 softmax 分别已有数学或方法基础。完整查新与 H3 证据仍决定最终贡献强度。

## 11. 解释性认识如何支撑并检验这条路线

[Learning to Read Contextual Tokens](https://arxiv.org/html/2610.06844v1) 在 SD3.5 与 FLUX.2 上用训练的 reader 读取随生成演化的 context 表征，得到图像特有的场景信息。它支持把内部条件 token 当作生成状态的一部分观察。可读语义并不证明它们的 Q/K 能重构视频核；本方案以具体的四角剩余量检验这一额外条件。

[The Attention Triangle](https://sagipolaczek.github.io/The-Attention-Triangle/) 的 LTX-2 分析显示，经过音频的视觉注意力 rollout 可以返回错误声源对象。它提示原生模态参照也可能携带绑定偏差。该结果属于 LTX-2，迁移到 H3 的是待检验问题。

对 H3，首先记录少数层、头、噪声阶段的实际 post-RoPE Q/K/V 与角色坐标。比较同样锚数、实际计算成本下的原生 S 锚、真实 video 锚、Glance/Spark 均值锚。核心观察为：原生边界解释后的质量加权剩余量，是否比原始 VV 交互更集中在少数可执行块？剩余项是否集中于空间细节、事件时刻或模态绑定错误？

接着在固定层入口和相同真实精算预算下比较用户基线、成熟的尾部补偿、本文共享字典。分别测量保护模态质量误差、输出误差、实际 tile 并集、摘要读写和完整 attention 延迟。有稳定的组件优势后，再进行声画生成和有向条件干预。仅靠稀疏率、低秩或 attention 热图不足以支持成片收益。

## 12. 成本和三类可证伪预测

令 N=|V|、M=|S|、G 为几何块数，ρ 为实际精算 VV pair 比例。主要成本项为

$$
O((2NM+M^2)(d+d_v))+O(r_qNd_v)+O(Nr_kd_v)
+O(\rho N^2(d+d_v))+T_{\mathrm{route}}.
$$

第一项已存在于完整保护策略；r_q 行的部分 Value 归约与导出可融合，但需实测。保留块级摘要用于局部替换的存储约为 O(r_qG(d_v+1))，另有 r_qr_k 的分组统计。没有理由把来源受限的统计、字典分配与候选精查当作免费操作。路由若遍历所有 query–block，则还存在其独立的规模项；分层候选只能在覆盖和耗时得到验证后纳入收益。

三条直接预测限定本方法的适用范围：

1. 如果不同模态 Q/K 在某些头或早期噪声下几乎无关，剩余项可能比原 logit 更分散。四个独立零均值同方差向量的简化模型中，Var(r)=4Var(L_ij)。这些位置应保留原计算或使用别的已验证近似。
2. 如果多个几何块无法共享少数 native key 锚，逐块 Glance 摘要可能明显更准。需要近似 G 个 key 锚才能恢复精度时，共享字典的成本主张不成立。
3. 如果部分统计导出、精算替换和路由占用过多带宽，精算密度下降仍可能增加实际延迟。有效收益以完整 attention 和整片时间判定。

## 13. 已执行的数学验证

运行 `python h3_border_completion_oracle.py`，依赖 NumPy。随机种子 20261214，Float64。16 维合成头使用三轴旋转和直接通过通道，布局并非 H3 的 128 维头。脚本的显式正核与按小字典汇总是两条独立数值路径。

| 验证 | 已得到的结果 |
| --- | --- |
| post-RoPE 四角恒等式 | 最大误差 1.33×10⁻¹⁵ |
| 按 key 锚汇总、共同归一化、精算替换 | 与显式混合正核的输出误差 4.44×10⁻¹⁶ |
| 全部 r=0，无精算块 | 与 dense 输出误差为 0 |
| 跨模态边保持原核、S query 行保持 dense | 固定层入口的边界和 S 输出误差均为 0 |
| 逐块 R 误差界 | 6 条 query 全部满足；最大 R/Ẑ=0.0156512，实际保护边最大相对概率误差 0.0122318 |
| 以 ô 为中心的 Value 输出界 | 最大实际误差 0.0281763，最大界 0.0514688；逐 query 最小余量 0.00511338 |
| 高质量可重构块与低质量残差块 | 两块大小相同，每次精算一块；前者占 94.43% 质量且 r=0，后者占 4.70% 且 r=1；精算前者输出 0.3565，精算后者恢复 dense 的 0.9403 |
| 已知边界相同的反例 | 跨模态边全部相同而 VV 核不同，证明边界本身不识别所有私有交互 |
| 直接及条件归一化的两跳 bridge | 均无法一般恢复原 VV 算子 |

完整数值见 [oracle 结果](h3_border_completion_oracle_results.json)，脚本见 [独立合成验证](h3_border_completion_oracle.py)。这些结果证明表达、聚合和误差界在所构造样本上的实现正确。当前尚无 H3 原生锚点覆盖率、GPU 速度或生成质量实测。
