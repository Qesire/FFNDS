# MiniMax H3：联合注意力的稀疏误差、RoPE 约束与解释性迁移

更新：2026-12-14（北京时间）。对象为 MiniMax-H3-Base-FL2VA 的公开全注意力路径；源码固定于 Diffusers `7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9`。本篇记录源码核查、数学推导和公开研究证据；H3 上的候选恢复实验尚待实测。

[联合读取与层间中转](05B_H3_SINGLE_STREAM.md) → 本篇 → [功能稳定与响应指导稀疏方法](05D_H3_FUNCTIONAL_SPARSE_METHOD.md) → [逐行 FFN 写回](06B_H3_FFN.md)。[SeetheTruth 的块稀疏说明](https://github.com/Qesire/SeetheTruth/blob/feat/research-portal-paper-detail/portal/src/notes/multimodal-block-attention.mdx)给出执行与阅读入口。

## 1. 比较的对象与信息路径

“视频 DiT”描述任务，“单流”描述主干结构。H3 本身也是视频 DiT。本篇将 Wan 的视频 self-attention 加独立文本 cross-attention，与 H3 的共享多模态主干比较。HunyuanVideo 和 FLUX 的双流层也有联合注意力，说明参数是否共享与模态之间能否互读需要分别判断。

| 关系 | Wan2.1/2.2 的此类主干 | H3 公开全注意力主干 |
| --- | --- | --- |
| 形成 Q/K/V 的行 | 视频 self-attention 与视频查询文本的 cross-attention 分开 | 编码器上下文、VAE 参考、目标音频与目标视频共同参加 |
| softmax 分母 | 视频读取和文本读取分别归一化 | 一个查询对全部可见来源共同归一化 |
| 条件状态 | 外部文本 context 在块间保持原表示 | 上下文行在每层接收音视频信息并更新 |
| 下一去噪步 | 更新视频 latent，再读原条件 | 更新目标音视频 latent，再由原编码器条件建立上下文 |
| 参数与调制 | 各模块按各自实现处理 | Attention、FFN 共享；I/O 和 AdaLN 有模态专用参数 |

依据：[H3 官方模型卡](https://huggingface.co/MiniMaxAI/MiniMax-H3#h3-omni-transformer)、[H3 固定 attention/block/forward](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py)、[采样器目标写回](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/denoise.py)、[Wan 源码](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/model.py)。

记 H3 层入口为 $H=[C;R;A;V]$，其中 $C$ 是编码器上下文，$R$ 是 VAE 参考，$A,V$ 是生成目标。$C$ 中可能含 Qwen3-VL 的视觉表征，因此“编码器前缀”“文本模态 tag”和“固定条件角色”应分别记录。[打包与标签](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py) · [编码器](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/encoders.py)

以下 $L_{mn}$ 的行属于查询组 $m$，列属于被读取组 $n$：

$$
L=\begin{bmatrix}
L_{CC}&L_{CR}&L_{CA}&L_{CV}\\
L_{RC}&L_{RR}&L_{RA}&L_{RV}\\
L_{AC}&L_{AR}&L_{AA}&L_{AV}\\
L_{VC}&L_{VR}&L_{VA}&L_{VV}
\end{bmatrix},
\qquad P=\operatorname{softmax}_{\text{全部可见列}}L.
$$

同层各行从同一层入口形成 Q/K/V。视频改变文字本层输出后，音频最快在下一层读取这份新文字。H3 的 FFN 在注意力残差之后逐行执行，能加工本行刚读回的信息；其他行要等待下一次联合读取。

## 2. 稀疏误差需要分成来源份额与组内内容

固定去噪步、层、头和查询 $i$。对候选组 $m$ 定义

$$
Z_{im}=\sum_{j\in m}e^{s_{ij}},\quad
u_{im}=\frac{\sum_{j\in m}e^{s_{ij}}v_j}{Z_{im}},\quad
p_{im}=\frac{Z_{im}}{\sum_n Z_{in}},
\quad o_i=\sum_m p_{im}u_{im}.
$$

各组非空且候选满足原可见关系，并假设稀疏后每组 $\widehat Z_{im}>0$。稀疏前后有精确分解

$$
\widehat o_i-o_i
=\sum_m(\widehat p_{im}-p_{im})u_{im}
+\sum_m\widehat p_{im}(\widehat u_{im}-u_{im}).
$$

第一项是各来源份额变化，第二项是各来源内部读到的内容变化。保留全部文字和音频边，只删视频候选，也会触发第一项。

设被删除的视频候选占原整行质量 $\delta_i$，其他 logits 与 values 保持原样，则对保留完整的组 $m$，

$$
\widehat p_{im}=\frac{p_{im}}{1-\delta_i}.
$$

例如原视频、音频、上下文份额为 $0.80,0.05,0.15$，删除占原整行 $0.40$ 的视频质量后，三者为 $0.667,0.083,0.250$。音频连接仍全部存在，音频贡献的比例已经变化。这个恒等式描述 attention 权重，声音音量、事件时刻与成片质量还取决于 value、输出投影、门控及后续生成。

进一步取 $0<\delta_i<1$，令被删集合的归一化 value 均值为 $\mu_D$，则

$$
\widehat o_i-o_i=\frac{\delta_i}{1-\delta_i}(o_i-\mu_D).
$$

当 $\delta_i=0$ 时，删边误差为零；$\delta_i=1$ 对应整行删空，需要另外定义输出。因而“保留多少 attention mass”需和被删信息的方向一起解释。相同质量的删边，可能产生不同的输出误差。

跨层后还要检查 $V^\ell\to C^{\ell+1}\to A^{\ell+2}$ 等通路。固定某层入口时，若只改视频 query 的候选集合，音频 query 的本层读出保持原样；下一层与下一去噪步则可能受到更新后的视频影响。这样的条件必须放在“跨模态精确”结论旁边。

## 3. 已有 H3 稀疏研究说明了什么

### 连续时间连接的收益已有 H3 证据

[StripeAttn](https://arxiv.org/html/2612.12344v1) 在作者的 H3 配置中保留文本/音频 query 的全量读取，对视频 query 保留全部文本/音频 keys，仅稀疏视频候选。其适配的 SVG、SVG2、Radial 对照也保护了跨模态连接（附录 B.3）。

| 条带消融 | Motion ↑ | DeSync ↓ |
| --- | ---: | ---: |
| 连续跨帧空间条带 | 0.774 | 0.639 |
| 远处只取均匀关键帧 | 0.779 | 0.698 |
| 去掉跨帧条带 | 0.547 | 0.800 |

这组结果在作者设置内分开了运动质量与同步质量。双向音画切边消融也支持同步依赖两侧信息交换。固定同一层入口时，文本/音频 query 的输出等于原 dense；论文 §3.4 的视频 query 则精确对应施加所选 mask 的 dense attention。它保留跨模态边与原始 logits，跨模态归一化份额遵循第二节的变化。

该预印本报告 1.767× 端到端加速；其 Dense DeSync 为 0.595，StripeAttn 为 0.639。研究价值在总体质量与成本取舍。完整时间覆盖的作用来自实验，RoPE 代数本身推不出这一要求。

### 块代理的损失可以用更细路由和尾部补偿改善

[Token2Tile](https://arxiv.org/html/2611.17930v1) 将逐 query 评分和残差近似与 tile 执行分开；多个查询的候选并集决定实际 GPU 工作。

H3 T2V、243 帧、1344×768、8×H200 的作者主表：

| 方法 | PSNR ↑ | SSIM ↑ | 相对 dense FA3 加速 |
| --- | ---: | ---: | ---: |
| SubBlock 0.75 | 21.55 | 0.741 | 1.471× |
| Token2Tile 1.5% 名义预算 | 27.83 | 0.875 | 1.493× |

PSNR/SSIM 衡量与 dense 的接近程度；该表的 VBench 四维差异较小。SubBlock 前 10 步 dense，Token2Tile 前 12 步 dense；作者另测将前者也改为 12 步可提高约 1.2 dB。实际执行密度还包含候选并集。同文 Wan 对照也受益于改进路由，因此架构名称并未被独立控制为退化原因。

[SGLang 的 SubBlock 部署测量](https://www.lmsys.org/blog/2026-08-27-minimax-h3-h200)提供另一组口径：5/10 秒 T2VA，SGLang dense 为 39.67/112.44 秒，SubBlock 0.75 为 30.90/77.12 秒，稀疏配置自身约 1.28×/1.46×，SSIM 为 0.8006/0.8301。博客表格的 2.41×/2.69×以 Diffusers 为分母，含运行时改进；每项只有三个 prompts。

这些证据支持重新设计块代表、连续性约束和尾部恢复。具体语义遗漏、错绑对象或同步故障的归因，应由同输入干预与成片验证完成。

## 4. RoPE 实际保留的关系

按列向量写，令 $q_i,k_j$ 已完成 QK-Norm，$p_i=(t_i,h_i,w_i)$ 是模型原有坐标：

$$
\widetilde q_i=R(p_i)q_i,\qquad
\widetilde k_j=R(p_j)k_j,\qquad
s_{ij}=\frac{q_i^\top R(p_i)^\top R(p_j)k_j}{\sqrt{d_h}}.
$$

对于固定频率的多轴 RoPE，

$$
R(p_i)^\top R(p_j)=R(p_j-p_i).
$$

若目标是逐边保留原始 logits，需要保持被保留边上的相对旋转作用，以及这条边使用的内容。若只要求 attention 权重相同，各行 logits 还可共同加一个常数。value 与可见关系进一步决定最后的读出。已经正确旋转的 Q/K 可直接参加重排和精确计算；无须为了计算原 logit 再恢复 token 的物理内存顺序。原始坐标仍对重新计算、位置路由和后续跟踪有用。[RoFormer §3](https://arxiv.org/html/2104.09864v5)

### H3 的具体限制

固定代码中每头 128 维，96 维旋转，32 维直接通过。t/h/w 各占 16 个二维频率对。实现用 rotate-half 配对，实际成对通道未必相邻。将通道重新排列到二维对形式后可写成

$$
s_{ij}\sqrt{d_h}
=\sum_{a\in\{t,h,w\}}(q_i^a)^\top R_a(p_j^a-p_i^a)k_j^a
+(q_i^0)^\top k_j^0.
$$

这使内容匹配与位置调制共同影响 logit。“未旋转”只描述当前位置算子，其特征仍可能编码先前层读入的位置与语义。

H3 的打包代码让音频与视频共享 rotary 时间尺度，同时保留上下文长度、参考素材偏移和视觉空间尺度。音频 latent 与视频 latent 的索引密度不同。采样保留第 0、4、8 帧时，沿用这些帧原有 position IDs；稀疏名单的第 0、1、2 行只是新的内存地址。

RoPE 的每个二维分量随位移呈正弦变化，具体 Q/K 可以产生较大的远距离分数。距远近、头功能和稀疏预算应通过实际 logits 与输出贡献判断。

### 池化需要同时面对相位与指数和

一般有

$$
\frac1{|B|}\sum_{j\in B}R(p_j)k_j
\ne R(c_B)\frac1{|B|}\sum_{j\in B}k_j.
$$

先在块中心系中保留每个相对相位再聚合，则有精确关系

$$
R(c_B)\sum_{j\in B}a_jR(p_j-c_B)k_j
=\sum_{j\in B}a_jR(p_j)k_j.
$$

这只保证线性聚合等价。块的真实 softmax 质量还取决于

$$
Z_i(B)=\sum_{j\in B}e^{s_{ij}},
$$

而非平均 logit。例：两个块的 logits 分别为 $[2,-2]$ 与 $[0.5,0.5]$，平均分数将第二块排前；真实指数和约为 $7.524$ 与 $3.297$，顺序相反。即使池化发生在 RoPE 后，这种误排仍可出现。

在固定查询上，块的两个充分统计量是

$$
Z_i(B)=\sum_{j\in B}e^{s_{ij}},\qquad
S_i(B)=\sum_{j\in B}e^{s_{ij}}v_j.
$$

块合并可直接累加二者；稳定实现携带最大值与对应缩放状态。对任意未来查询用一个固定均值 K/V 表示这些统计量，通常需要近似。特别地，若所有块内旋转后 key 完全相同，可用平均 value 和额外 $\log|B|$ logit 修正保留重复 token 的质量。

## 5. 数学操作的自由度

下表针对指定注意力算子在实数精确算术下的关系；有限精度误差与执行成本单独核对。

| 操作 | 保持原计算的条件 |
| --- | --- |
| 按模态、时间、语义聚类重排 token | Q/K/V 配对、position IDs、tags、时间调制索引、掩码、角色和输出逆映射同步变化 |
| 分块、分页、分批 online softmax | 每行保留同一可见集合，所有块共享正确的归一化统计量 |
| 全部相关 token 的坐标共同平移 | 保留边两端平移相同向量；原频率固定 |
| RoPE 后对 Q/K 共同施加任意正交变换 | 两侧使用同一变换，内积与缩放不变 |
| RoPE 前共同换基且沿用原 RoPE | 换基须与所有实际相对位置的旋转作用交换 |
| 低秩压缩、删频率、合并 token、中心位置替代 | 作为近似控制 logit、分母、value 读出和最终任务误差 |

### 旋转前后可以做的换基不同

对已旋转的列向量，任意可逆矩阵 $A$ 都给出

$$
(A\widetilde q_i)^\top(A^{-\top}\widetilde k_j)
=\widetilde q_i^\top\widetilde k_j.
$$

共同正交变换是其数值上更容易控制的特例。这个等价只覆盖当前 QK 内积，不自动改变 value、归一化或模型其余模块。

若将共同正交变换 $U$ 放在 QK-Norm 后、RoPE 前，同时保留原 $R$，则对任意内容保持 logits 需要

$$
U^\top R(\Delta p)U=R(\Delta p)
\quad\text{对全部所需 }\Delta p.
$$

在 H3 的一般三维坐标上，各二维频率平面内的旋转可满足它，32 维未旋转空间内也有任意正交换基自由度。t/h/w 的数值频率相同，作用的坐标却不同；跨轴混合需额外条件。若同时将位置算子共轭为 $R'(p)=UR(p)U^\top$，任意正交 $U$ 又成为完整的等价重表示，但其实现代价需要计算。

只移动视频坐标而固定上下文或声音，会改变跨模态相对旋转。每块独立归零同样会改变跨块边。若采用可逆坐标变化 $p'=Bp$，同步令频率列向量 $\omega'=B^{-\top}\omega$，则 $\omega'^\top(p'_j-p'_i)=\omega^\top(p_j-p_i)$，属于相位保持的坐标重表示。保留原频率的缩放是一项模型干预。

### 低秩压缩直接对准交互分数

用行向量矩阵 $\widetilde Q,\widetilde K$ 表示旋转后的全部查询与键，令 $B\in\mathbb R^{d_h\times r}$ 的列正交。共同投影后的 logit 误差为

$
L-\widehat L
=\frac{\widetilde Q(I-BB^\top)\widetilde K^\top}{\sqrt{d_h}}.
$

当右侧为零时，降维保持 logits；一般情况下它给出应控制的交互误差。单独的 Q 或 K 重建误差与这个目标有联系，但涉及不同方向的权重。由于投影位于 RoPE 后，可以按当前交互选择子空间；实际收益还需计入在线子空间构建和评分成本。

### 近似的位置误差可以定量表示

令第 $r$ 个二维频率对的相对相位误差为 $\delta\phi_r$，且 Q/K 内容保持原样，则

$$
|\widehat s_{ij}-s_{ij}|
\le \frac1{\sqrt{d_h}}
\sum_r \|q_{ir}\|\,\|k_{jr}\|\,
2\left|\sin\frac{\delta\phi_r}{2}\right|.
$$

这个界说明位置近似应同时考虑频率、跨度与各频率对的内容能量。选低频、多代表或相位矩摘要可以成为候选，但是否降低 H3 的实际读出误差要在同一预算下测量。后续 softmax 对所有列共同归一化，局部相位误差还可能改变组份额。

## 6. 解释性研究能迁移到哪里

### 已有直接 H3 机制干预

[Hedra mINT，2026-11-18](https://www.hedra.com/blog/mechanistic-interpretability-framework-world-models)在 H3 上通过块扫描、随机头子集和完整成片验证定位选择性运动的相关头。在冻结权重、经 64 个视频校准后，三头干预在 256 段未见机器类型视频上的成功数从 39 增至 199；随机头与最高原始 prompt-attention 头的对照支持具体干预对象的重要性。它说明 joint attention 仍可定位特定指令的因果贡献，范围是该任务与作者设置。

[12 月 11 日后续](https://www.hedra.com/blog/mint-guided-post-training-minimax-h3-selective-motion)将局部后训练限制到这些头。其最佳 run 的 98% 结果同时涉及测试集选 checkpoint、训练稳定性与未计入发现成本等边界，适合作为后续研究线索。

### 与 Wan 和 MM-DiT 的联系

| 来源 | 实际证据 | 迁移到 H3 时的问题 |
| --- | --- | --- |
| [Why Do Video Diffusion Models Violate Physics?](https://arxiv.org/html/2609.23658v1) | Wan 的轨迹可视化、头消融和 RoPE 干预 | 将轨迹可见性与因果作用分开；H3 的具体头与空间衰减机制重新测定 |
| [Exploring MM-DiT，ICCV 2025](https://arxiv.org/html/2508.07519v1) | 模态子块与 Q/K 替换；FLUX 单流段仍有词—区域对应 | 共享投影保留了可分析的模态关系；视频运动与音频需新观测量 |
| [FreeFlux，ICCV 2025](https://arxiv.org/html/2503.16153v1) | 保持 Q 坐标，移除/平移 K 的 RoPE，以生成变化选择编辑层 | 可迁移位置依赖探针；具体敏感层与轴需要在 H3 重测 |
| [TACA，ICCV 2025](https://arxiv.org/html/2506.07986v1) | 联合分母中的模态竞争与温度调整，方法含 LoRA | 模态质量值得独立观察；其方法属于训练适配 |
| [Prompt Reinjection](https://arxiv.org/html/2602.06886v2) | SD3/3.5、FLUX 的文本表征随层变化，浅层特征重注入 | 文本行是动态状态；语义可解码性与稀疏误差需分别核查 |
| [The Invisible Hand of Physics](https://arxiv.org/html/2606.05328v2) | Wan、CogVideoX、LTX 的物理可解码性与块干预 | 跨架构 probe 与因果定位可作为研究格式；尚非 Wan→H3 的迁移比例 |

本轮查到的工作支持迁移分析方法与若干功能认识。尚未找到以统一任务量化“Wan 的解释性结论有多少比例可迁移 H3”的研究。某头的编号、某层的职责、特定 RoPE 缩放超参和统一安全稀疏率都属于具体模型的实测对象。

## 7. 接回 FFNDS 的可区分研究问题

从固定同一层入口的 dense 与 sparse 对照开始，先建立可恢复的边界，再把最有信息量的干预放回完整生成。

| 比较 | 保留量 | 被替换量 | 回答的问题 |
| --- | --- | --- | --- |
| 存储重排等价 | 原 Q/K/V、坐标、可见边与元数据 | 内存顺序 | 实现是否改变模型的原问题 |
| 恢复来源份额 | sparse 的各组 $u_{im}$ | dense 的 $p_{im}$ | 来源之间的权重偏移贡献多少误差 |
| 恢复组内内容 | sparse 的 $p_{im}$ | dense 的 $u_{im}$ | 关键视频内容是否被选块遗漏 |
| 两者共同恢复 | dense 的 $p,u$ | attention 读出 | 核对该恢复边界确实覆盖所观察误差 |
| 恢复少量头/模态边 | 同一基础稀疏掩码与其余读出 | 经干预确认的相关头或边 | 语义绑定或同步是否集中于少量通路 |

用 $o_{00}=\sum p_m u_m$、$o_{11}=\sum\widehat p_m\widehat u_m$，以及两个单独恢复 $o_{01}=\sum p_m\widehat u_m$、$o_{10}=\sum\widehat p_m u_m$，可在当前 attention 边界计算交互项

$
J=o_{11}-o_{01}-o_{10}+o_{00}
=\sum_m(\widehat p_m-p_m)(\widehat u_m-u_m).
$

它可以检验两项误差是否相互抵消或放大。下游经过非线性后，仍做四种配对，但其成片交互需要重新观测。单独恢复的收益并不唯一确定原因。

Token2Tile 已同时近似遗漏项的分子与分母，并做离线误差注入预算校准；“尾部补偿”已有直接研究覆盖。本组诊断进一步关注不同来源份额、内容与任务因果贡献的联系，候选算法的新颖性需在该边界上核查。

分组和头恢复是依赖 dense 参照的诊断实验，额外恢复成本单独记录。在线算法再按相同总成本或实际执行密度比较。最终算法需要低成本估计这些量；它的在线构造、路由、重排、补偿和执行成本都计入端到端时间。恢复各组份额与内容时保证每组仍有定义；若删空某组，单独记录该离散结构变化。

沿用红车过灯时鸣笛的例子，同时记录车头—灯杆的相遇时刻和鸣笛起点。另一任务用相同机械臂中仅一只动作，检查对象—动作绑定。两类任务用不同观测量，完整保留视频和声音供人审。视频质量、音频质量、同步、dense 保真与端到端时间各自说明结果支持的范围。

优先级来自计算覆盖和已有文献：先把路由评分与 GPU tile 执行分开，在共享分母上诊断遗漏质量；再检验关键语义通路是否值得特殊预算。已有 Token2Tile 与 StripeAttn 覆盖的设计作为参考基线，新增贡献应由分解后的可区分预测与完整生成证据体现。


## 本轮核查范围

两项独立复核分别检查固定源码/数学条件与文献归因。另以 CPU Float64 合成张量核对了重排、共同坐标平移、RoPE 后正交换基、删边误差与分组误差恒等式，最大绝对误差低于 $3\times10^{-15}$；任意 RoPE 前换基和仅移动视频坐标的反例产生非零 logit 变化。该数值核对服务于代数说明，H3 成片与硬件速度采用第三节列明的作者证据。
