# H3/Wan 注意力文献机制审计

审计日期：2026-12-15（北京时间）。本文是整体结构解析的文献证据，所有数值均为作者报告，本轮未复现实验。主表保留 14 项；邻近工作用于限制新颖性，不将不同任务、不同速度口径拼成排名。详细设置、原源 URL、阅读范围和未核实项见[结构化注意力证据](assets/research_spectrum/attention-evidence.json)。

## 一、结论先行：需要把拟议方法推进到哪里

**原来的“保护模态边 + 几何分块 + 重要性 Top-p”已经有直接 H3 竞争者。把目标改成恢复分区质量、补齐尾部或匹配输出，也仍不足以支撑独立新意。**

StripeAttn 已直接研究 H3 的连续时间条纹及双向音视频边；VDN-H3 保留非视频精确路径、对远距视频关系作可训练替代；QUASAR、Token2Tile 和 Spark-H3 已把尾部统计与归一化用于 H3。Frame Attention 又把跨帧条件分布的重复性迁入 H3。它们之间最有价值的区别是**近似放在哪里、当前步骤产生哪些统计、保留何种依赖、下一层实际接到什么**，而非“是否有粗粒度分块”。

更强的近邻是 **ReSS**：其作者代码已经按输出投影后的残差评分，并在固定块预算中进行集合交换以利用误差抵消。因而，把 \(\|P-\widehat P\|\) 改成 \(\|W_O(z-\widehat z)\|\) 也不能直接作为新意。ALLOT 又已处理层 × 去噪步的下游传播和最终视频误差。剩余值得验证的方向是：

> 在 H3 的实际门控写回、共享残差流、跨模态依赖和求解器状态中，是否存在**可以低成本识别的、由真实块选择实现的功能等价误差集合**；并且它是否比已有输出残差、尾补和密度分配方法，以相同全流程成本保留更多可测的跨模态功能？

这是可检验的研究缺口假设，尚不是查新完成后的优先权结论。

## 二、主源比较：作用位点比方法标签更重要

| 工作与版本 | 实际改动及数据生命周期 | 训练边界 | 能支持的证据；不能扩大之处 |
|---|---|---|---|
| [FastH3 Preview v1](https://haoailab.com/blogs/fasth3-preview/) | 稀疏 student 的少步轨迹；文本/音频 dense；训练教师与 critic dense；指定 VSA 后端 | 蒸馏与稀疏适配 | 1 B200、15 秒 T2VA：678.7→47.2 秒，14.38×；完整暖机后流水线。该数同时含 NFE、稀疏与系统收益。四次 DiT 调用对基线 49 次，不能说是单一注意力收益。指定 checkpoint 不能任意换 dense 后端。 |
| [Frame Attention v1](https://arxiv.org/html/2612.16349v1) | 离线空间模板；本次调用用当前 V 汇总，跨 query frame 复用；学习 exact/approx 融合 | H3 LoRA 1K 步；Wan/LTX 4K/5K，比较 dense 也适配 | H3 VBench 83.54→84.55；PSNR16.89。5.3×注意力及1.74×流水线是 Wan 数字，不能移给 H3。未见音频/同步指标。 |
| [QUASAR v1](https://arxiv.org/html/2612.14231v1) | 将精确集合选择与尾补分离；可独立增加恢复的 query 粒度；补分子与归一化 | 免训练 | 附录 H3 96 prompts：79.79%稀疏、1.348×、AVG5 .835780→.829590。直接 H3 对手；较粗尾补曾比 exact-only 误差更大，恢复不是天然安全。 |
| [VDN-H3 v3](https://arxiv.org/html/2609.20744v3) | 保留局部 chunk/首末锚点与非视频 dense；远距 VV 用双向帧状态，排除重复写入，衰减桥接 | 层适配、整网适配、少步蒸馏 | 同 50 NFE、1 B200：799.6→307.9 秒，2.6× denoiser。后续8NFE与多卡不能归于注意力。稳定证明仅针对固定输入/门控下的继承状态。 |
| [StripeAttn v1](https://arxiv.org/html/2612.12344v1) | 连续时间条纹＋局部＋多模态路由；nonvideo query dense，video query 保留全部 nonvideo key；支持结构复用 | 免训练 | 216.60→122.57秒，1.767×。DeSync .595→.639；删条纹或删音视频方向边有显著退化。保留跨模态 logits 不等于保留原来的 softmax 质量。 |
| [SLA2 v1](https://arxiv.org/html/2602.12675v1) | pooled Q/K 路由、TopK 代理梯度、sparse/linear 混合质量 α、QAT | 路由/融合先训练，再固定路由适配骨干 | 18.6×是注意力口径；原 SLA 的2.2×端到端不能算给 SLA2。已明确研究保留质量偏差与可学习纠正。 |
| [Token2Tile v1](https://arxiv.org/html/2611.17930v1) | Q/K 联合二阶投影；token 选择并成可执行 tile；补集尾补；每4调用缓存结构但重算当前统计 | 免训练 | H3 109→73秒，1.493×，PSNR27.83。名义2.5%预算可执行16.5% pair 密度；“路由稀疏度”不能当实际计算量。 |
| [TASC](https://arxiv.org/abs/2612.09221) | 用户速度目标→校准成本→在线调密度；浓度统计分配 query 预算 | 免训练 | 原摘要1.48%目标速度平均偏差；74.4×计算减少、41×单迭代不等于全流水线。本轮只有原摘要，全文检索失败。 |
| [Hedra mINT](https://www.hedra.com/blog/mechanistic-interpretability-framework-world-models) | 干预定位 H3 头、早期 latent 代理、前2步改 prompt-clause logits；后续局部 LoRA | 第一篇干预免训练；第二篇训练 | 256 held-out：15.2%→77.7% selective-motion。第二篇最佳98%用同一256集合挑 checkpoint，不能当无偏泛化估计；不是稀疏加速结果。 |
| [ALLOT v1](https://arxiv.org/html/2610.29441v1) | 层×步 cell 探针、trajectory window、最终视频误差及延迟分配；多步求解需增广状态 | 校准型免训练 | 已有下游 Jacobian 传播与局部误差排名反转；与“按下游响应分配稀疏预算”直接相邻。尚非 H3 跨模态功能选择。 |
| [ReSS 作者代码](https://github.com/libary753/ReSS) | 缓存每头 \(W_O^\top W_O\)；以保留质量归一的写回漂移进行块恢复/交换；计入常驻 sink | 免骨干训练；HeSS 离线 Fisher 校准 | 已直接覆盖输出投影度量、集合抵消与分母纠正。对象是 VGGT/π³/DA3。arXiv 正文未取到，不能引用未经核实的质量/速度。跨头模式见下文证据落差。 |
| [STA v3](https://arxiv.org/html/2502.04507v3) | 离线每步/层/头窗口搜索；可追加中间输出与最终预测适配 | 有免训练和训练两版 | **同91%稀疏、同268秒**：免训练 VBench80.58，训练82.62，dense82.71；这是训练恢复功能的控制证据。 |
| [VSA v2](https://arxiv.org/html/2505.13389v2) | \(4^3\) pooling tile、粗路由＋选中细块、可微门控 | 训练型 | Wan1.3B：原始80.18，dense适配81.57，VSA80.95；正文 DiT31→18秒。\(4^3\) 是路由/执行粒度，不是 H3 codec 定义。 |
| [SVG2 v1](https://arxiv.org/html/2505.18875v1) | 在线 Q/K 聚类重排、动态 top-p、紧凑 packing | 免训练 | Wan14B I2V：regular1.58×/PSNR26.562；Turbo1.84×/24.510。不能将前者保真与后者速度组成一个点。 |

### 特别需要纠正的竞争者描述

StripeAttn 引言将 VDN 概括成对所有模态均匀近似，但 VDN-H3 v3 方法与其官方实现/部署说明保留文本、条件和音频的 dense 计算。研究比较应依据被比较方法本身。我们的“保护非视频边”不能以这一误述建立区别。

QUASAR 已经包含 H3 的独立重复实验，不应继续仅将它归入 Wan 方法。它还给出很有辨别力的反例：H3 step1/layer25、80%稀疏时，exact-only Rel-L2=.187319；粗恢复=.200627；per-query 恢复=.181331。机制含义是：**错误的尾部条件统计会把恢复项变成新误差源**，需要先测恢复分辨率、偏差和成本，再谈是否保留某一质量。

## 三、输出投影方向的强近邻：ReSS 已经做到什么

已读取作者仓库固定 commit：

- commit：19fafe1f5769a98fa06c8813a49f366e6822bbde。
- [projected.py](https://github.com/libary753/ReSS/blob/19fafe1f5769a98fa06c8813a49f366e6822bbde/src/ress/scoring/projected.py)：完整文件。
- [criterion.py](https://github.com/libary753/ReSS/blob/19fafe1f5769a98fa06c8813a49f366e6822bbde/src/ress/scoring/criterion.py)：完整文件。
- README：明确为 VGGT、π³、Depth-Anything-3 的 block-sparse global attention，预算来自 HeSS 的离线校准。

在单个 query/head 上令 dense 输出为 \(z=\sum_jp_jv_j\)，删去集合 \(D\)，保留概率质量为 \(K=1-\sum_{j\in D}p_j\)。对保留部分重新 softmax 的结果满足

\[
\widehat z-z
=\frac{\sum_{j\in D}p_j(z-v_j)}{K}
=\frac{d_D}{K}.
\]

因此输出投影后的漂移为

\[
J_D=\frac{d_D^\top M_hd_D}{K^2},
\qquad M_h=(W_O^h)^\top W_O^h.
\]

这里**给定 \(p,v\) 后的代数关系精确**。ReSS 路由实际用 pooled attention 和块均值估计这些量，因而不能把代理公式的代数精确性说成“精确预知 token attention 的实际误差”。

代码实现了单候选删块代价、整删集漂移、固定预算恢复/交换、常驻 sink 进入总归一化，以及每次模型载入缓存 Gram。它明确说明忽略 \(K\) 会导致分配器把几乎无保留质量的头错当成低误差。故下列陈述均不能作为新意：考虑 V、考虑 \(W_O\)、考虑删除后的归一化、考虑多个删块的抵消。

### 跨 head 的证据边界

该文件长 docstring 还讨论

\[
\left\|\sum_hW_O^h d_h\right\|^2
\]

及跨头交叉项、额外两次 einsum 的代价，声称有相关诊断。但**当前可见函数签名没有 cross_head 参数，执行体仍以逐头 Gram 作用于漂移**。因此本轮仅能确认作者已经公开讨论此方向，不能确认当前仓库中存在可调用实现，更不能归为论文主结果。

这仍足以要求我们谨慎：即使将逐头 Gram 改成完整跨头 Gram，也需要进一步证明它与 H3 模态、gate、残差生命周期或功能响应的联系，而不是宣布尚无人想到。

## 四、哪些认识可以迁移，哪些必须重测

### 1. 从几何局部性迁移到 H3：迁移的是假设与检测方法

STA/VSA 的局部性和跨层扩散可以成为 H3 的待检验先验。StripeAttn 的 H3 实验则已经提供直接证据：连续同空间时间条纹有助于运动和同步。然而不同 codec 的压缩格、latent frame 的实际时间跨度、tile边界和 RoPE 坐标不是同一个对象。\(4^3\)、左右各64、文本64只能首先视为执行分组，除非模型代码明确把它们定义为编码单元。

连续时间覆盖的价值主要是提供持续状态比较、相位/运动路径和音视频事件对齐的可用通路。它不意味着每条时间边都不可删，也不由 RoPE 单独推出。可检验的问题是删除某一段连接后，后续层是否还存在足够短、足够强且不被新的 softmax 竞争削弱的替代路径。

### 2. 从注意力地图迁移到因果机制：H3 已有干预证据

mINT 的直接 H3 头干预说明可以定位对特定任务有影响的路径；Frame Attention 说明视频内条件分布重复性可以在 H3 上用于训练后的替代。但两者没有建立“Wan 第某头的角色直接映射到 H3”的结论。合理迁移对象是干预程序、时间分段、功能探针和对照设计；头编号、重要性排序、模态响应与最佳稀疏率都需重测。

本轮补读 v2 的 DifFRACT 是 FLUX 的 timestep-conditioned transcoder/circuit 研究，应保留双流模型的边界，不能直接当作 H3 的结构结论。

### 3. 从训练型结果迁移到免训练方法：不能跳过适配机制

STA 的同稀疏率对照已经表明，保持相同稀疏支持与开销时，训练能显著恢复输出功能。训练可能改变 Q/K 的路由、V 的编码、输出投影和残差通路，也可能令后续层承担原由直接边传送的信息。router-only训练只能在已有表征中学习更好的选择；骨干适配才可能重新分配表征与通信。

Frame Attention、SLA2、VDN-H3、FastH3 的适配方式并不相同。少步蒸馏还改变了去噪动态，不能用“都训练了”消除其 NFE、轨迹与质量差异。训练要改变什么必须写成参数集合和目标：拟合密集当前输出、改变跨层通信，还是恢复最终跨模态功能。

## 五、研究目标应如何形成可反驳的数学对象

### 5.1 先分清三类等价

1. **表示等价**：一致置换 token 和对应的位置/掩码/模态元数据，并逆置换输出。它在满足实现前提时保留算子。改变物理坐标或单独重排 Q/K/V 则不同。
2. **当前写回等价**：\(\Delta z\) 落入实际写回线性算子的核，使本层残差更新不变；这不要求各头输出分别相同。
3. **后续功能稳定**：写回允许有偏差，但某一明确后续观测/功能对其不敏感。这依赖输入、层、去噪状态、非线性及评价对象。

若 H3 当前代码中的列向量写回矩阵确为 \(W_O\in\mathbb R^{5376\times7168}\)，秩零度定理给出至少1792维核空间。**不能由此推出25% token、25%块或25%注意力计算可免费删除。**删块生成的误差是受当前概率、V、分母和 tile集合共同约束的集合，它可能与这个核几乎不相交；寻找可实现交点也可能比省下的计算更贵。

### 5.2 将 actual writeback 和未来观测分开

设 \(A_{\ell,s,i}\) 是在固定当前输入下、按代码真实位置组合 gate 与 \(W_O\) 的写回算子。对块选择 \(B\) 产生的拼接 head 误差 \(\Delta z(B)\)，即时误差是

\[
e(B)=A_{\ell,s,i}\Delta z(B).
\]

对后续明确观测 \(y\)，局部功能误差近似为

\[
\Delta y(B)\approx J_{y\leftarrow r_{\ell,s,i}}\,e(B).
\]

矩阵方向和 gate 的实际位置必须由模型实现定稿，不能把 gate 随意穿过 \(W_O\)。ALLOT 已覆盖一般性的跨步传播、探针和分配；ReSS 已覆盖即时投影误差。因此可能的新增机制应回答：H3 哪些功能响应能由少量、随状态更新的探针识别；这些探针是否能决定**实际可执行块集合**，而非只事后解释误差。

对多步 solver，状态还包括历史速度/预测和缓存；仅观测当前 \(x_s\) 可能漏掉未来再次使用的误差。对边或输出跨层/跨step复用，也应区分缓存的是结构、统计、value汇总、写回向量还是整个函数结果。

### 5.3 最有区分力的实验

| 比较 | 固定条件 | 能否支持新的机制 |
|---|---|---|
| 概率分数、V分数、ReSS式投影漂移、完整跨头漂移、未来响应 | 同QKV、同实际执行块数、同恢复器 | 判断增加的目标是否改变选块且降低真实功能误差，而不靠更多预算 |
| 当前输出误差 versus 后续音视频/文本响应 | 单层/单步干预，再完整rollout | 查找排序反转；若高度同序，则复杂未来探针缺少收益 |
| 只有跨模态边全保留 versus 质量纠正 versus 功能约束 | 相同VV稀疏、同非视频路径、同总成本 | 分离“边存在”“分母影响”“后续语义”三种保护 |
| router-only、骨干LoRA、少步蒸馏 | 同实际稀疏率；分别报告NFE | 区分学会选择、重新编码通信与改变动态 |
| 结构每步更新、跨步复用、跨层复用 | 统一刷新预算、完整计时 | 识别状态寿命；测错误何时因复用累积 |
| 左右声道对称场景、独立声源、音视频短事件、长运动 | 固定codec/原始位置、可验证扰动 | 测试模态原生几何是否真影响选择，而非只是手工保留比例 |

必须记录路由、聚类、恢复、gather/scatter、kernel、跨卡通信、VAE和输出封装的成本，并同时报告 NFE、硬件、分辨率、暖机、seed、checkpoint 与 metric覆盖。TASC说明整体延迟控制已有研究，创新需要体现为新的功能约束产生更优的实际成本—质量曲线。

## 六、邻近工作与查新剩余范围

- [Value-aware Approximate Attention, EMNLP2021](https://aclanthology.org/2021.emnlp-main.753/) 已明确以 PV 而非 P 为近似对象。Carathéodory式支持存在性允许任意凸权重，不能直接变成原softmax删块后的重归一化算法。
- [Stem, ICML2026](https://arxiv.org/html/2603.06274v1) 结合值范数与因果LLM信息流。它依赖causal mask使早位置有更大传播范围；H3联合双向注意力不自动具有该不对称。
- [Spark-H3](https://arxiv.org/html/2611.24256v1)、[GlanceAttn](https://arxiv.org/html/2612.08952v2) 已覆盖softmax加权虚拟token、log-mass bias和一阶条件统计。不能把“参考query附近匹配分子分母”称为新方法。
- [DSV](https://arxiv.org/html/2502.07590v3) 说明学习路由、在线profiling与通信负载均衡需共同考虑；其训练吞吐收益不能当成H3推理收益。
- [TACA](https://arxiv.org/html/2506.07986v1) 已涉及joint softmax内的模态竞争；其FLUX/SD3.5结果不含H3声音。
- 已读原文的 [FlashOmni](https://arxiv.org/abs/2509.25401) 涉及Q计算跳过与O投影后汇总缓存；[Exceeding Structural Pruning](https://arxiv.org/abs/2611.40797) 涉及W_O-aware整头剪枝与LS重拟合。FlashOmni 已核原文；XSP 本轮正文仍待核，相关实现描述保留为检索线索，不能据此扩大已证实覆盖。

本轮没有找到已经把**H3实际门控写回＋跨模态因果响应＋多步状态寿命＋可执行块选择**四者联合成一个经过成本验证的方法的已读主源。但这只是上述检索范围内的未覆盖项；不能将“未检得”写成“首次”。尤其ReSS的作者注释与可调用路径存在落差，后续应查论文完整版本或其他commit，确认跨头功能的公开时间与实证范围。



## 七、完整生成系统的近邻与性能口径

| 文献 | 作用机制 | 作者数据与量纲 | 迁移边界 |
| --- | --- | --- | --- |
| [TeaCache](https://arxiv.org/html/2411.19108v1) | 输入变化与时间调制预测整栈 residual 更新 | Open-Sora-Plan 150步、A800：99.65→22.62s，4.41×；VBench80.39→80.32 | 多步校准，不能迁成D4相同收益 |
| [TaylorSeer](https://arxiv.org/html/2503.06923v2) | 历史高阶差分预测动态特征 | FLUX延迟3.53×、Hunyuan4.65×；4.99×/5.00×为FLOPs口径 | 预测历史与当前步距、模型状态绑定 |
| [FasterCache](https://arxiv.org/html/2410.19355v1) | 注意力外推与CFG差异缓存 | 具体模型/配置数表见结构化证据 | CFG差模恢复不等于Wan首CA前精确共享 |
| [PAB](https://arxiv.org/html/2408.12588v3) | 不同attention类型按间隔广播输出 | 单卡Open-Sora26.54→19.87s，1.34×；VBench79.22→78.51 | 10.5×还包含8卡对单卡扩展 |
| [SenCache](https://arxiv.org/html/2602.24208v2) | 当前latent/time与方向割线敏感度控制整网缓存 | Wan50步→21NFE；LPIPS.0540、PSNR29.14、SSIM.9219 | NFE比例不能改写成墙钟比；方向割线不是任意扰动谱界 |
| [SVDQuant](https://arxiv.org/html/2411.05007v3) | 低秩旁路吸收离群值、4bit主支路及融合 | 原始GPU和精度配置见结构化证据 | 量化误差与稀疏路由会交互，应做联合对照 |
| [UniPC](https://arxiv.org/html/2302.04867v4) | 使用历史预测的统一predictor/corrector | 本条支持完整采样状态，不借用其速度作为本方法收益 | 恢复latent之外也要恢复所需history |
| [GRACE](https://arxiv.org/html/2610.10524v1) | 固定base latent、学习residual latent并适配DiT | WanI2V单A100：863.2→77.7s；VBench87.92→87.90；50步/100NFE | 训练38.5 H200 GPU days，改变表示接口与生成器 |

完整设置、质量和阅读范围见 [系统文献结构化证据](assets/research_spectrum/system-evidence.json)。FlashAttention、DC-AE作为基础来源记录；未访问到的AlignCache保持待核。
