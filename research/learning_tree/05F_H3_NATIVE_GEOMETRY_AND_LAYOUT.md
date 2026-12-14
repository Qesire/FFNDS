# H3：从原生几何、展平与重排推导新的注意力执行和压缩方式

更新：2026-12-14（北京时间）。本篇将视频 4×4×4、单声道音频 64 行、文本 64 行作为逻辑分组例子，扩展 [05E 的模态边界补全候选](05E_H3_NATIVE_BORDER_COMPLETION.md)。它们不属于原 H3 的 token 化单位；原视频 patch 是 1×2×2 latent，固定 VSA 实现也未保证左右声道分别切块。

本轮总入口为 [05G：H3 执行机制复盘](05G_H3_EXECUTION_MECHANISM_REVIEW.md)。以下保留原有推导，并区分三种作用位点：保留原 Q/K/V 与逻辑边的可逆布局；只服务于选边的辅助评分摘要；通过内容投影改变实际核的张量积近似。原生坐标为分析提供正确的轴，不自动保证后两者所需的内容结构。数学关系绑定 Diffusers 7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9 的 H3 全注意力路径；执行分块事实另行绑定 SGLang 84c9e7677a947d368c0d3ffff5861c9c8c8d07b4。现有证据为推导与合成验证，尚无 H3 权重、真实张量、GPU 计时或成片证据。

## 1. 相同 token 数对应不同的原生对象

H3 的 patchify 与注意力分组需要分开。固定实现的视频 patch_size=(1,2,2)；4×4×4 指 64 个已经 patchify 的视频 token 的注意力块。目标视频最初在该 latent 网格上采样噪声，推理时并非先编码一段真实目标视频；参考视觉才来自输入媒体的 VAE 编码。编码器的感受野、token 的原地址和注意力中的内容依赖也分别处理。[原 token 与噪声构造](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py)

| 来源 | 原生索引与本文逻辑分组例子 | 几何关系 | 必须保留的身份 |
| --- | --- | --- | --- |
| 目标视频 | (t,h,w)，4×4×4=64 | 三维乘积网格，时间间隔可以不均匀 | 目标/参考角色、实例、原时空坐标 |
| 单声道音频 | (c,u)，固定 c 时 1×64=64 | 一个时间轴；L/R 保留两个声道身份，不表示内容独立 | 声道、原时间、所属媒体实例 |
| 本文主动配对的立体声组 | 同一时间范围的 L64 与 R64，共 128 | 时间轴与二元声道集合的乘积 | 左右对应时刻及各自位置编码 |
| 纯文本 | s，连续 64 行 | 序列顺序，没有可直接兑换为秒的物理时间 | 原序列位置、条件角色 |
| VLM context prefix | 序列中的视觉 hidden rows | 来源包含视觉信息，序列地址不等于目标视频网格 | prefix 角色、来源实例、原 position IDs |

固定输入实现把 context prefix 的位置写成 (s,0,0)，目标音视频的共同 rotary 时钟从 prefix 长度开始。prefix 可以包含 VLM 视觉行；其 video tag 不能单独用于把它们重排成目标视频立方体。文本的 t=s 是编码约定，媒体内的 t 才能结合该实例的时钟换算物理时间。[输入坐标源码](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py)

音频 latent 率为每声道 40 Hz。每声道 64 个采样间隔的名义长度为 1.6 s，首末单元起点相差 1.575 s；这不是 VAE 感受野的大小。先把 L/R 交错再切一个 64-token 块，只包含每声道 32 个时刻，名义长度为 0.8 s。要保存原 L64+R64 的集合，需要两个 64-token 执行块或一个 128-token 宏块。[固定音频 VAE](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3_audio.py)

**固定 VSA 实现的分块要另行核对。** SGLang 的 video_sparse_attn_h3.py 明确把 4×4×4 标为 FastH3 的训练 tile，把 4×4×8 标为 FastH3 Omni 的 128-token 逻辑 tile；底层 kernel block 为 64。普通 T2VA/FL2VA 的调用传入 prefix_segments=(text_len, cond_rows, audio_rows)，其中 audio_rows=2×audio_t。backend 对整段合并音频连续切块，没有在 L/R 边界新增 segment。每声道长度不是 64 的整数倍时，一个 tile 可以跨 L 尾部与 R 头部。Ref2VA 按参考/目标音频实例分 segment，实例内部也未另拆 L/R。因此本篇的“左右各 64”是明确的逻辑分组例子，不能当作原 H3 或该 backend 的既定结构。[backend](https://github.com/sgl-project/sglang/blob/84c9e7677a947d368c0d3ffff5861c9c8c8d07b4/python/sglang/multimodal_gen/runtime/layers/attention/backends/video_sparse_attn_h3.py) · [实际调用](https://github.com/sgl-project/sglang/blob/84c9e7677a947d368c0d3ffff5861c9c8c8d07b4/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/denoising.py) · [音频行与原坐标](https://github.com/sgl-project/sglang/blob/84c9e7677a947d368c0d3ffff5861c9c8c8d07b4/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_sequence.py)

视频 rotary 时间间隔遵循 (1,4,4,4,4)×5/3，4 个 latent 时间位置的覆盖需要查真实坐标。时间长度、几何形状和 GPU 块容量是三个不同量。原 attention 对原 token 计数求和；给非均匀网格补上 Δt 求积权重会改变原算子，应另行定义和训练。

## 2. 展平保留了数据，但连续切块选择了一种几何

对已经 patchify 的 T×H×W 视频，原 frame-major 地址为

$$
f_V(t,h,w)=(tH+h)W+w.
$$

一个起于 (4b_t,4b_h,4b_w) 的立方体，其成员为

$$
\{f_V(4b_t+i,4b_h+j,4b_w+k):i,j,k\in\{0,1,2,3\}\}.
$$

在通常 H,W>4 的网格中，这是 16 段长度为 4 的地址片段。直接对原序列 reshape 为 [N/64,64,d]，得到的不是这些立方体。

当各维可整除时，一种 cube-major 地址为

$$
g_V(t,h,w)=64\left[(b_tH_b+b_h)W_b+b_w\right]
+16(t\bmod4)+4(h\bmod4)+(w\bmod4),
$$

其中 b_t=⌊t/4⌋，b_h=⌊h/4⌋，b_w=⌊w/4⌋，H_b=H/4，W_b=W/4。尾部需要显式有效长度或 padding mask。

这是按立方体分组、组内按 t/h/w 排序的一种布局。Morton/Z-order 通过交错坐标 bit 排序，能够在适用的二幂区域形成相似的立方体分组，但其块内顺序不等于普通局部 raster。reshape 成 4×4×4 之前必须恢复真实局部坐标。

音频原地址为

$$
f_A(c,u)=cU+u.
$$

对应的左右声道相隔 U 行。交错地址 g_A(c,u)=2u+c 是可逆置换，但在新地址上重新切 64 个 token，会改变块内包含的时间范围。若 U=100，原 channel-major 的地址 [64,128) 还会混合 L 的 64…99 与 R 的 0…27，它们不是同步配对。

## 3. 哪些重排严格保持 attention

令 A(Q,K,V;M) 表示携带可见性 mask M 的 attention，Q/K 已使用原坐标完成 RoPE。对任意 query 与 key 置换 P_Q、P_K：

$$
\boxed{
A(P_QQ,P_KK,P_KV;P_QMP_K^\top)=P_QA(Q,K,V;M).
}
$$

所以 query 与 key 可以分别采用最适合各自关系的排列。输出通过 P_Q 的逆映射返回原 query 身份。实数等价不保证不同归约顺序逐 bit 一致。

若先排列再执行 RoPE，原 position IDs 必须同行排列：

$$
R(Pp)(PX)=P(R(p)X).
$$

新地址不能取代原 p。K 与 V 必须共享 key 映射，mask、有效长度、实例、声道、角色、逐行调制和量化分组等也要随各自轴正确映射。任意重复 gather 还会重复进入 softmax，除非用边所有权或明确权重消除重复。

因此需区分三种改动：置换地址；在新排列下重新分组；根据新分组重新选边。只有第一种在上述条件下自动等价。后两种分别改变路由表示和模型实际读取的支持集合。

## 4. 一个立方体布局仍可能无法紧凑表达多种关系

设一个合成视频网格为 64×8×8，共 4096 token。固定要保留的语义边为“同帧全部空间”与“同空间位置全部时间”的并集。该并集恰有

$$
4096\times64+4096\times64-4096=520192
$$

条边。按 64×64 执行 tile，只要 tile 内有保留边就执行整个 tile，并用内部 mask 保证原支持。

| 布局 | 活跃 tile 数 | 执行 pair 容量 | 相对有效边的膨胀 |
| --- | ---: | ---: | ---: |
| frame-major 单视图 | 4096 | 16777216 | 32.252× |
| time-fiber-major 单视图 | 4096 | 16777216 | 32.252× |
| 4×4×4 cube-major 单视图 | 1216 | 4980736 | 9.575× |
| 空间关系和时间关系各用自己的布局 | 128 | 524288 | 1.008× |

双视图中的时间分支屏蔽 4096 条已由空间分支计算的自边。相同边集合的 tile 容量相对 cube 布局减少 9.5 倍；这是静态精确计数，不是 GPU 加速实测，也没有证明所有可能的单一置换都无法改进。

这个例子说明，布局应根据需要执行的关系选择。对单流多模态，关系还包括 video query/audio key、audio query/video key、条件 query/媒体 key，以及每个模态内部不同的读取模式。相同 token 可以参加多个执行视图，而逻辑身份只保留一份。

## 5. 多视图通过同一个 softmax 合并

将每条 query 的 key 域划分为互斥集合 J_r(i)，不同集合可以用不同的 Q/K 布局执行。每个分支返回未归一化 Z_ir、U_ir，最后

$$
o_i=\frac{\sum_rU_{ir}}{\sum_rZ_{ir}}.
$$

如果接口返回局部输出 o_ir 与 LSE ℓ_ir=log Z_ir，则

$$
o_i=\sum_r e^{\ell_{ir}-\operatorname{LSE}_s\ell_{is}}o_{ir}.
$$

执行时各分支用原 query ID 对齐，并以稳定 max/LSE 状态合并。分支独立归一化后直接相加或平均，会改变源模态份额；重叠边未去重会改变计数测度。顺序执行空间 attention 和时间 attention 则一般构成另外一个算子。

这部分是可以复用的成熟执行自由度。[GNA](https://arxiv.org/html/2504.16922v1) 已讨论多维 token permutation、不同布局的 context KV 及 LSE 合并；[FlashInfer merge_state](https://docs.flashinfer.ai/generated/flashinfer.cascade.merge_state.html) 提供相关归约接口。新实现仍需验证 mask、边去重和实际格式代价。多视图本身不作为本项目的原创数学主张。

## 6. 候选：在额外内容投影条件下构造可满秩的张量积核

### 6.1 把注意力还原为六轴对象

VV attention 的原生对象为

$$
\mathcal W_{t,h,w;t',h',w'}.
$$

把前三轴合成 query 行、后三轴合成 key 列，得到通常的 N×N 矩阵。还可以按 (t,t')、(h,h')、(w,w') 分组，研究不同物理轴之间的分离结构。

普通置换不改变矩阵秩：rank(P_QWP_Kᵀ)=rank(W)。不同张量展开的分离秩则可能不同。若

$$
W=A_t\otimes A_h\otimes A_w,
$$

三个 4×4 因子均满秩时，W 的矩阵秩就是 64，而其三轴 Kronecker 表示只需要三个因子。这提供了区别于低矩阵秩的压缩资源。

更具体地，把六轴重新配对后展开为 R(W)[(t,t'),(h,h',w,w')]，得到一个 16×256 矩阵，其秩为 1。这个 realignment 不是 P_QWP_Kᵀ；它改变了哪些下标共同构成矩阵的一条轴。读出仍要按原 query/key 轴与 Value 收缩，不能把新的 16×256 矩阵直接乘原 64 行 Value。

#### 平滑且单位 RMS 的内容，仍未必按原轴分离

原生网格说明有哪些可追溯的下标；RoPE 的分轴结构说明哪些坐标驱动哪些旋转。两者都没有规定某通道的内容只能依赖同名轴。即便 Q=K、内容对时间恒定、对空间光滑并且每行 RMS=1，也不能推出时间与空间分离。

取 (t,x)∈{0,π/3}²，RoPE 前的四维字段为

$$
q(t,x)=k(t,x)=\sqrt2(\cos x,\sin x,1,0).
$$

其每行 RMS=√(4/4)=1。前两维按 R₂(t) 旋转，后两维按 R₂(x) 旋转。固定 query=(0,0)，按整个 head 的 √d=2 缩放，得到

$$
L(t,x)=\cos(t+x)+\cos x,\qquad
[L(t,x)]_{t,x\in\{0,\pi/3\}}
=\begin{bmatrix}2&1\\3/2&0\end{bmatrix}.
$$

若 exp L=a(t)b(x)>0，则 logit 的混合差分必须为零；实际 Δ=L₀₀+L₁₁−L₀₁−L₁₀=−1/2。因此这张固定 query 的 key 坐标表不能按 t/x 分离，交叉比为 e⁻¹ᐟ²。时间 RoPE 通道承载了空间变化，旋转后产生轴间耦合。

这里的 2×2 表只恢复了四个 key 的 t/x 下标；完整 query–key attention 是另一张 4×4 矩阵。反例没有混淆两者，也没有因重新做 RMSNorm 才制造耦合。它只排除“平滑、单位 RMS、Q=K 或分轴 RoPE 足够保证分离”的过强推论，不证明 H3 在任何范围都无法近似。完整执行上下文见 [05G §7](05G_H3_EXECUTION_MECHANISM_REVIEW.md#7-原生网格提供可检验的轴不提供轴分离的保证)。

### 6.2 保留原 RoPE，近似其前面的内容依赖

记 x^Q、x^K 为 Q/K-Norm 之后、本次 RoPE 之前的向量。按 H3 的 t/h/w/pass 通道子空间分开。对视频块 I 的 Q 做条件均值投影：

$$
\bar x^{Q,t}_I(t)=\mathbb E_{h,w}x^{Q,t}(t,h,w),\quad
\bar x^{Q,h}_I(h)=\mathbb E_{t,w}x^{Q,h}(t,h,w),
$$

$$
\bar x^{Q,w}_I(w)=\mathbb E_{t,h}x^{Q,w}(t,h,w),\qquad
\bar x^{Q,0}_I=\mathbb E_{t,h,w}x^{Q,0}.
$$

K 在源块 J 上同样处理。这是特定坐标依赖子空间上的 L2 正交投影；它是否适合 H3，需要观察投影残差。各子空间原始内容可以依赖所有轴，不能由 RoPE 的分轴方式推出该依赖天然成立。若这些投影字段参与下面的实际读出，就已经近似了原 Q/K 内容；保留原 position IDs 与 RoPE 只保留位置算子，不使这一步无损。若只用投影计算路由摘要，主 attention 仍可继续读取未经替换的原 Q/K/V，见 §6.5。

随后对投影字段使用每个原位置的 RoPE。这样得到的块对 logit 为

$$
\widetilde L_{thw,t'h'w'}
=b_{IJ}+\ell_t(t,t')+\ell_h(h,h')+\ell_w(w,w'),
$$

例如

$$
\ell_t(t,t')=
\frac{[R_t(p_t)\bar x^{Q,t}_I(t)]^\top
[R_t(p'_{t'})\bar x^{K,t}_J(t')]}{\sqrt d}.
$$

这里使用实际的非均匀坐标 p，而非新排列下的行号；统一缩放仍是整个 head 的 √d。

这种条件均值只平均该子空间中旋转相位相同的位置。例如固定 t 平均 h/w 时，E_hw[R_t(p_t)x^t]=R_t(p_t)E_hw[x^t]。因此内容压缩仍然有损，但不会先把不同时间的旋转相位混成一个均值。任意 64 行的整体均值不具有这个条件。

因此指数核严格分离为

$$
\boxed{\widetilde W_{IJ}=e^{b_{IJ}}A_t\otimes A_h\otimes A_w},\qquad
(A_a)_{uv}=e^{\ell_a(u,v)}>0.
$$

这份等式相对投影后的字段精确；与原 H3 的误差全部来自内容投影。H3 源码顺序为投影、每头 Q/K-Norm、RoPE、attention。[固定 attention processor](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py)

**投影后不再额外做普通全向量 QK-Norm。** 新的逐位置范数依赖所有坐标，会重新把各轴耦合，破坏上述分离。原 Norm 已在输入字段中执行，近似直接作用于该边界。

真实 H3 head=128 的 rotate-half 物理通道映射为 t=[0:16]∪[48:64]、h=[16:32]∪[64:80]、w=[32:48]∪[80:96]、pass=[96:128]。每个旋转平面的两半必须共同取出。下面的连续 32 维分组仅用于写公式与合成 oracle；直接把 H3 前 96 维切成三个连续 32 维片段会混淆旋转轴。

### 6.3 保留任意原始 Value，通过三个 mode product 读出

令原始 V_J 具有 [T_J,H_J,W_J,d_v] 形状，无需 Value 低秩或池化。分子为

$$
\widetilde U_{thw,c}=e^{b_{IJ}}
\sum_{t',h',w'} A_t[t,t']A_h[h,h']A_w[w,w']V_{t'h'w',c}.
$$

先沿 w' 收缩，再沿 h'、t' 收缩，即可得到同一结果。分母为

$$
\widetilde Z_{thw}=e^{b_{IJ}}
\left(\sum_{t'}A_t[t,t']\right)
\left(\sum_{h'}A_h[h,h']\right)
\left(\sum_{w'}A_w[w,w']\right).
$$

对 4³→4³ 块对，普通 AV 需要 4096d_v 次乘加；三个 mode product 需要 3×4⁴d_v=768d_v 次乘加，算术数减少约 5.33 倍。块核也从 4096 个指数元素变成三个 4×4 因子的 48 个指数元素。总成本还包括投影、因子生成、临时张量、精算区域和归约，不能将该算术比值写成 GPU 或整片速度。

这里的三个线性收缩只是计算同一个核的不同收缩顺序。它们没有插入新的 Q/K、FFN 或特征更新。归一化使用块的绝对质量，随后与其他块、其他模态共同合并。

### 6.4 按内容耦合合并坐标轴

三轴完全分离只是最便宜的一档表示。空间内容若有强 h-w 耦合，可以保留 t 通道仅依赖 t，同时允许 h/w/pass 通道依赖完整的 (h,w)。此时对双方共同的分区 {t}|{h,w}：

$$
\widetilde W=A_t\otimes A_{hw},\qquad
A_t\in\mathbb R_+^{4\times4},\quad
A_{hw}\in\mathbb R_+^{16\times16}.
$$

原 h/w 旋转继续在空间组内逐位置执行。两次 mode product 需要 (4²×16+4×16²)d_v=1280d_v 次乘加，仍小于原 4096d_v。这个内容子空间包含三轴完全分离子空间，因此在同一 token 计数测度下，对同一 Q/K 的最优条件均值投影，其总 L2 内容残差不增加；logit、输出和生成质量误差不随之自动单调。

同理可以比较 {t,h}|{w}、{t,w}|{h} 或完整三轴。每个旋转平面被分配到的组必须包含它的原位置轴；未旋转通道可以分配给某一组。每块对的 Q/K 要采用兼容分区：若 Q 使用 {t}|{h,w}，K 使用 {t,h}|{w}，一般需要共同粗化到完整 {t,h,w}，才能保持简单张量积。直接取分区交集属于新的更强投影，需要重新计量残差。可预存少数候选投影，由块对共同选择。

### 6.5 只压缩 Key，也能得到更弱假设的块质量路由

本节首先定义一个**辅助打分分支**：固定同一层入口及已经算出的 Q/K/V，保留这些原 buffer 和原坐标，摘要只估计块质量，选中块仍用原逐 token Q/K/V 精算。评分误差会影响支持集合，但不要求用投影 Key 覆盖主 attention 的原 Key。这个局部比较不保证稀疏轨迹后续各层的 Q/K/V 仍与 dense 一致。若进一步用近似质量或 Value 摘要代替实际读出，则进入另一项算子近似，须单独检验共同分子与分母。

当 Query 内容难以分离，可以先保留任意原始、已旋转的 q_i，只对 Key 块 B 使用上述原生轴投影。逐 Query 的近似块质量仍能精确写成

$$
\widehat Z_{iB}
=\exp\left(\frac{(q_i^0)^\top\bar k_B^0}{\sqrt d}\right)
\prod_{a\in\{t,h,w\}}
\left[\sum_{u\in B_a}
\exp\left(\frac{(q_i^a)^\top R_a(p_u)\bar k_B^a(u)}{\sqrt d}\right)\right].
$$

它不需要 Query 轴分离，也没有使用 Value 近似。若原 Q/K Norm 后的 Key 投影残差满足 ρ_B=max_j||k_j−k̃_j||，则 ε_iB=||q_i||ρ_B/√d 给出

$$
e^{-\epsilon_{iB}}\widehat Z_{iB}
\le Z_{iB}\le
e^{\epsilon_{iB}}\widehat Z_{iB}.
$$

原生几何树可以用这些区间决定哪些节点继续细分、哪些块进入原逐 token attention。这里的路由量是逐项指数后的绝对质量，包含原相位和 token 计数；它比先平均整块 Q/K 后计算一个 logit 保留更多信息。界过宽就细分或精算。当前只验证质量恒等式与区间，尚未实现树路由、证明实际省略率或测量速度。该分支为双侧结构读出不适用时提供较弱结构假设的候选。

## 7. 不同模态对产生不同形状的因子

| query 域 | key 域 | 候选因子形状 | 可执行收缩 |
| --- | --- | --- | --- |
| video 4×4×4 | video 4×4×4 | A_t:4×4，A_h:4×4，A_w:4×4 | 三轴 mode product，原 Value 全保留 |
| video 4×4×4 | 单声道 audio 64×1×1 | A_t:4×64，A_h:4×1，A_w:4×1 | 先音频时间归约，再按视频空间权重展开 |
| 单声道 audio 64×1×1 | video 4×4×4 | A_t:64×4，A_h:1×4，A_w:1×4 | 先压缩视频空间读取，再计算时间间的匹配 |
| L/R 两支音频 | 任意合适的源块 | 两支分别计算，保留各自 w 坐标 | 两支 Z/U 共同进入原联合归一化 |
| text 1×64 | 任意源 | 依原角色与实际坐标决定 | 不能凭 64 的因数分解人为创建三维几何 |

表中的因子需要相应的内容投影成立。例如单声道音频的 h/w 坐标虽恒定，其 h/w RoPE 通道的内容仍可随音频时间变化；将它们压成常量会产生误差。如果为该候选主动选择声道纯时间块，就分别建模并保留原时间与 w 相位；这不是固定 VSA backend 已经采用的 segment 规则。任意声画 pair 的表达不要求时间采样点一一对应，矩形 A_t 使用双方真实坐标。

任意 64 个一维 token 都能可逆 reshape 成 4³ 存储视图；这不赋予它们视频的三条原生轴。将人工下标用于重新生成 RoPE 或强加视频的分离假设，才会改变模型与近似。对一个 64 点单声道时间片，原生分解仅余 64×64 的时间核，本身没有三维 mode product 的算术收益。

立体声两支也可以在精确线性层面换到共同/差分基。这个可逆换基不消除 softmax 对差分方向的依赖。初始免训练版本继续对敏感跨模态边精算，按实测误差决定哪些块对可以使用上述矩形因子。

## 8. 高频相位、非线性和投影误差

这条路线保留每个轴位置的真实旋转，随后直接计算小轴核的指数，避免把反向相位先平均成零。

RoPE 的 logit 是有限个三角频率的和，指数核一般含有更高谐波。只保留原有 RoPE 频率的少数 Fourier moments，不能一般恢复 exp(L)。小轴矩阵直接计算 exp，保留了这层非线性，无需截断高阶谐波。

写 x_i^Q= x̃_i^Q+e_i^Q，x_j^K=x̃_j^K+e_j^K。由旋转的正交性，原 logit 与近似 logit 的差满足

$$
|L_{ij}-\widetilde L_{ij}|
\le\frac{\|e_i^Q\|\|\widetilde x_j^K\|
+\|\widetilde x_i^Q\|\|e_j^K\|
+\|e_i^Q\|\|e_j^K\|}{\sqrt d}.
$$

该界不需要块内相位变化很小。有效压缩所要求的是内容投影残差小，或者其实际读出影响可控。按各子空间分别计量可得到更紧的方向界。

若某些块对由原 q/k/v 精算，其余块对由张量积核承担，则同一行所有部分都可用 Z/U 合并。块级误差界接入 [05E §5 的共同分母与输出误差关系](05E_H3_NATIVE_BORDER_COMPLETION.md#5-稀疏预算跟随补全误差并控制模态竞争)。

跨模态边即使逐项精算，其归一化份额仍依赖近似区域的质量。若某个受保护来源的 Z_im 完全不变，则 log(π̃_im/π_im)=log(Z_i/Z̃_i)。因此这条新路线应同步观察内容投影误差、整行 log-mass 误差和受保护来源的实际读出；仅保留跨模态边集合不能固定它的功能份额。

相位得以保留不等于模型功能自动稳定。应观察真实条件扰动后投影残差是否增加，以及动作边界、声源绑定和立体声差分是否被近似区承担。Q/K 参数适配可以直接改变同一层入口产生的内容字段，并以降低指定近似区的跨轴耦合为训练目标。若固定同一层入口、相同已算 Q/K，以及相同分组与投影规则，仅训练路由器不会改写这份字段或它的投影残差。但实际前向中的不同路由会改变 attention 输出，继而改变下游 hidden 与 Q/K；即使骨干参数冻结，后续字段结构和残差也可能变化，须在对应轨迹上重新观测。

## 9. 展平与重排怎样决定张量积方法能否成立

1. **块成员必须有真实的乘积坐标。** 4×4×4 网格块可以恢复 [t,h,w]。64 个语义聚类 token 未必构成乘积集合；按地址强行 reshape 会产生虚构邻接。
2. **数据重排和轴重组保持可追溯映射。** 任意存储置换都可以在恢复原坐标后使用因子收缩；省略逆映射则改变 Value 与轴权重的配对。
3. **mask 也可能耦合各轴。** Cartesian 尾块可由各轴有效范围处理。任意打洞、实例混合或跨关系 mask 会破坏单 Kronecker 表达，需要拆成可分离片段或精算。只清零 padding Value 不能移除其分母贡献。
4. **按方向细分可以降低内容耦合。** 当高度方向的变化使时间通道的投影误差大，可以拆高度块。条件均值空间随合法细分扩大，总 L2 投影误差不增加；最终 attention 质量和真实成本另测。
5. **几何块与物理执行 tile 分开。** 2×4×4、单声道时间片或 L/R 配对宏块都可先作为逻辑块，再按内核粒度装配。拼装后保留边所有权与有效 mask，不能把同 tile 的所有 pair 自动当作允许边。

因此可以分阶段检验这个组合候选：先在原 Q/K/V、原位置和同一逻辑边上验证可逆视图；再测辅助摘要能否改善选边；只有真实内容耦合与读出误差允许时，才把轴投影用到实际正核收缩中。高误差块的细分或精算是误差控制的一部分，不能用几何分组本身代替适用性证据。

需要分别记账精算稀疏度与结构近似成本。对所有固定大小块对都执行廉价轴核，仍遍历 B_Q×B_K 个块对，总复杂度仍为 Θ(N²)。当前构造支持“结构背景加稀疏精算替换”，尚未提供子二次复杂度。要进一步减少背景块对，必须验证更大原生区域可共享的结构，或测量可安全省略的整块质量；层次划分本身不保证这种收益。

## 10. 超出前几篇方法的文献联系与边界

| 路线与 primary 来源 | 可迁移的结构 | 本项目需要另行证明的部分 |
| --- | --- | --- |
| [Axial Attention](https://arxiv.org/abs/1912.12180) | 沿高维输入的轴组织计算 | 当前原生联合核的近似误差及单一分母；一般的顺序轴向网络不等于本来的联合 attention |
| [FactFormer / Scalable Transformer for PDE Surrogate Modeling](https://proceedings.neurips.cc/paper_files/paper/2023/hash/590daf74f99ee85df3d8c007df9c8187-Abstract-Conference.html) | 学习一维子函数、轴向核积分、RoPE 与多维 mode product | 由现有 H3 的归一化后内容投影导出正指数核、保留原相位及混合模态归一化；FactFormer 原对象为 softmax-free PDE 模型 |
| [Attention Tensorization](https://aclanthology.org/2024.findings-emnlp.858/) | 将长序列张量化，利用多个维度与 Kronecker 分解 | 原生物理轴与人为序列因数轴的区别；直接近似原核与训练多跳结构的区别 |
| [FMMformer](https://proceedings.neurips.cc/paper/2021/file/f621585df244e9596dc70a39b579efb1-Paper.pdf)、[H-Transformer-1D](https://aclanthology.org/2021.acl-long.294/)、[Fast Multipole Attention](https://arxiv.org/html/2310.11960v4) | 层级细分、不同尺度表示、近远场组织 | 任意内容 attention 并无仅由几何距离保证的远场低秩；分层分支归一化不能直接替代 H3 的共同 softmax |
| [Multipole Attention](https://papers.neurips.cc/paper_files/paper/2025/file/359f442022ef31bcd9e41959576107ef-Paper-Conference.pdf) | 语义 key 聚类、重要簇精算、其余近似；用 Windowed RoPE 处理聚类 | 原始多轴相位解析保留、native Cartesian 分解及多模态几何的收益 |
| [STA](https://arxiv.org/abs/2502.04507)、[GNA](https://arxiv.org/html/2504.16922v1) | 原生多维窗口、stride、token permutation、物理 tile 效率 | 多种关系下的实际支持覆盖，以及新增近似算子的有效性 |
| [KPage](https://arxiv.org/abs/2610.28096)、[SparseTIR](https://arxiv.org/abs/2207.04606)、[FlashSparse](https://arxiv.org/html/2412.11007v1) | 独立 Q/K 分组、跨块页装配、可组合稀疏格式与更细硬件粒度 | 当前混合模态关系和张量积读出的集成成本；已有矩阵 kernel 结果不能直接作为完整 H3 加速 |

本轮待检验的构造集中在：将 H3 原生坐标恢复为正确的算子轴；测量而非预设内容的轴间耦合；在适合的区域保留原 RoPE、近似坐标依赖的内容字段；利用可满秩 Kronecker 结构计算完整 Value；按误差决定细分与精算。轴分解、层级方法和布局变换各有先例，完整查新与真实 H3 证据仍决定贡献强度。

## 11. 首先应取得的 H3 证据

固定少数层、头和噪声阶段，保留角色、实例、原位置、QK-Norm 后且 RoPE 前的 Q/K，以及原 V。分别在原生 cube、时间 fiber、声道时间片和真实 context 段上测量：

- 实际语义边被多少物理 tile 覆盖，重排后有多少 pair 只是为了填充 tile 而执行；
- 按原轴条件均值投影后，Q/K 的跨轴剩余量及其对 logit、质量、Value 读出的影响；
- 比较三轴独立、时间与空间两组、含运动轴的两组，以及完整字段，记录兼容分区后的误差与实际成本；
- 正确坐标展开下的 Kronecker 分离结构，与普通矩阵奇异值谱的区别；
- 在等实际精算成本下，保留相位的轴核与普通块均值、既有补偿、05E 边界重构的差异。

如果 native tensor 结构显著，但普通矩阵仍高秩，则本路线直接利用了之前低秩视角未表示的资源。如果结构只在少数头/阶段出现，就限定应用范围；如果全向量内容的跨轴耦合普遍很强，应保留观测结果并更换表示，避免只靠增加字典或训练损失掩盖结构缺口。

## 12. 可复算的合成证据

两个独立 NumPy Float64 oracle 位于本目录：

- [布局与共同归一化验证](h3_geometry_layout_oracle.py)及[结果](h3_geometry_layout_oracle_results.json)：固定图 tile 覆盖、独立 Q/K 置换、原 RoPE IDs、立体声分组、多视图去重与 LSE 合并；包含错误重排、错误归一化、顺序轴向和丢失内部 mask 的反例。
- [张量积核验证](h3_geometry_tensor_product_oracle.py)及[结果](h3_geometry_tensor_product_oracle_results.json)：原生轴因子与显式正核、完整 Value、满秩例、混合归一化、内容扰动及轴错配。

已运行的关键数值为：

| 合成验证 | 结果与解释 |
| --- | --- |
| 普通 kernel 矩阵 / paired-axis realignment | 秩 64 / 秩 1；两者是不同展开 |
| 三轴核与完整 Value 分子 | 最大误差分别 1.69×10⁻¹⁴ / 3.73×10⁻¹⁴ |
| 与任意受保护 context 合并 | 共同 softmax 输出误差 3.33×10⁻¹⁶ |
| 空间耦合构造，改用 {t}|{h,w} | 核/质量/完整 Value 最大误差 1.57×10⁻¹³；强制三轴独立的输出误差约 0.641 |
| 单侧 Key 投影、任意原 Query | 解析质量误差 8.53×10⁻¹⁴；扰动后 11 条 Query 的真实质量全部落入理论区间 |
| 固定图的关系分布局 | 128 tiles，对比 cube-major 的 1216 tiles；只计静态执行容量 |

数值误差使用 NumPy Float64，合成 head 使用连续 t/h/w/pass 通道布局，而非 H3 rotate-half 的物理通道顺序。实际接入需要对应到源码的真实子空间。

运行方式为 `python h3_geometry_layout_oracle.py` 和 `python h3_geometry_tensor_product_oracle.py`。结果仅支持所构造的几何和代数结论；原生 H3 的投影误差分布及 GPU 效率需要实际张量和实现测量。

本轮 §6.1 另给出了平滑、单位 RMS、Q=K 的解析反例，固定 query 的 2×2 key 坐标表具有混合差分 −1/2。它不在上述旧 oracle 的既有结果中；不要把补入正文的反例改标为旧脚本已经覆盖的测试，也不要据此断言真实 H3 的可压缩程度。

