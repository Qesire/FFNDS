# H3 执行机制复盘：从原信号、原 token 到联合注意力与声画输出

> 更新：[Ref2VA证据支路](12_H3_REF2VA_STRUCTURE_EVIDENCE.md)按本篇12节点连接真实行为与成本；本篇原FL2VA及合成范围保持。

更新：2026-12-14（北京时间）。本篇收束 [02B](02B_H3_INPUT_AND_LOOP.md)、[05B](05B_H3_SINGLE_STREAM.md)、[05C](05C_H3_SPARSE_ROPE_TRANSFER.md)、[05D](05D_H3_FUNCTIONAL_SPARSE_METHOD.md)、[05E](05E_H3_NATIVE_BORDER_COMPLETION.md)、[05F](05F_H3_NATIVE_GEOMETRY_AND_LAYOUT.md) 和 [06B](06B_H3_FFN.md)，作为本轮 H3 机制与候选方法的总入口。文档整理基线为 FFNDS 6a88fd1ea1be580c94306fe471def03a174e086c。

**H3 的每一行先有来源、角色和原位置，再进入共享主干。共享 QKV 和 FFN 不会抹去这些身份；一次联合 softmax 则让所有可见来源共同竞争权重。** 稀疏方法在哪个边界改变了什么，必须沿这条执行链定位。原始 token、用于分析的几何块、GPU 执行 tile 和被保留的注意力边是四个不同对象。

本文主计算流固定为 Diffusers 7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9 的 H3-Base-FL2VA 单首帧、单请求、公开全注意力路径；Ref2VA 只在参考打包差异处说明。VSA 分块事实单独固定到 SGLang 84c9e7677a947d368c0d3ffff5861c9c8c8d07b4，不能反过来当作原 H3 编码器的规则。

证据标签在本篇分别表示：

- **源码事实**：固定版本实际计算的对象与顺序，不等于已运行该模型。
- **代数推导**：在写明的输入、mask、数值域和近似条件下成立。
- **合成验证**：已有 NumPy Float64 oracle 的构造与结果；不是 H3 张量或成片。
- **待测假设**：真实 H3 中的内容结构、头功能、可省预算和质量／速度收益。

## 1. 沿真实执行链定位每一处变化

下表的阶段 ID 与可视化中的机制索引对应。inputs、patch、positions 属于请求准备：输入条件编码、初始噪声的 patchify 和原位置表不会在每个去噪步重新生成。project 进入每次模型前向，包含 context 投影/refiner；modulate 到 residual_ffn 在每个主干块重复；writeback 的输出头与采样器每步执行，解码在采样结束后执行。逐步时间计划可以提前准备，本层按当前时间取值。执行重排和稀疏路由是可选实现或研究插入点，原 Diffusers 全注意力路径不要求先构造某种 64-token tile。

| 阶段 | 输入 → 输出 | 直接依赖与原有不变量 | 可观察／干预点与相关候选 | 依据 |
| --- | --- | --- | --- | --- |
| inputs：信号与初始状态 | 图文、首帧、可选参考媒体 → conditioner/VAE 条件；独立抽样 → 目标音视频噪声 | 目标内容尚未生成，目标网格已确定；条件图像有 VLM 和 VAE 两条来源路径 | 固定 prompt、seed、参考预处理和时长，只改一条来源，避免把重新编码与主干干预混为一谈 | 源码 [D1]、[D2]、[D3]、[D4] |
| patch：形成原 token | 视频 latent 的 1×2×2 邻域 → 96 维一行；每声道音频 latent → 32 维一行；context 已有 5120 维行 | 视频按原时空网格形成 token；音频保留声道和时间；patchify 是 reshape/permute，VAE 本身并非如此 | 记录原 row ID 与 latent 索引。4³ 是在此之后再选 64 个视频 token，不改原 patch | 源码 [D0]、[D1]、[D2] |
| positions：角色与坐标 | 原 token、参考次序、画幅 → position IDs、tags、目标/条件索引 | prefix 视觉行仍用 prefix 坐标；同一 tag 不保证相同角色；参考与目标可同坐标、不同身份 | 保存原位置、实例、声道、可见关系与写回对象；比较时间偏移时明确改的是内容还是坐标 | 源码 [D1] |
| project：进入共享宽度 | 三类输入投影 → 5376 维；context 再经两层 refiner → packed hidden rows | refiner 只读取 context；没有 AdaLN 和本主干 RoPE；主干入口各模态仍用不同投影 | 同一请求的编码/refiner 输出可与主干中的动态 context 区分；不能把 prefix 图像行改送视频 patch 投影 | 源码 [D0] |
| modulate：逐行调制 | 层入口、该行噪声时间、modality tag → attention 分支输入及两组门控参数 | RMSNorm 按行；AdaLN 表按时间与模态取值；层入口内容仍会影响调制后特征 | 固定内容只换调制、或固定调制只换内容；分别解释来源和噪声阶段 | 源码 [D0]、[D1]；[06B](06B_H3_FFN.md) |
| qkv：共享投影 | 每行调制后特征 → 各头原 Q/K/V | 同一层各行使用同一套投影；Q/K/V 都来自该层同一版本的入口 | 只替换指定角色/行/头的 Q、K 或 V；“共享权重”不表示各模态的数值分布相同 | 源码 [D0]；[05B](05B_H3_SINGLE_STREAM.md) |
| qknorm：每头归一化 | 拆头后的 Q/K → 每头 RMSNorm 后的内容向量 | 不混 token；每头内部通道共享范数，训练增益仍作用于通道；V 不经这一 QK-Norm | QK-Norm 后、RoPE 前是 05F 内容投影的定义边界；单位 RMS 或平滑性都不推出轴分离 | 源码 [D0]；本文 §7 |
| rope：原位置旋转 | 归一化后的 Q/K、原 position IDs → 实际用于匹配的 Q/K | 每头 96 维旋转、32 维直接通过；t/h/w 各 16 个二维平面；每个 row 的原相位须仍对应其内容 | 可在之后做可逆执行重排；05E 使用原 post-RoPE 向量；05F 摘要与实际投影分支须区分 | 源码 [D0]；[05C](05C_H3_SPARSE_ROPE_TRANSFER.md) |
| scores：匹配与可选路由 | 原旋转后 Q/K → 原 logits；可选摘要 → 候选边列表 | 原 logit 是逐 token 内积；逻辑边与承载它的 tile 分开；重排本身不生成新的位置 | 05D 改路由目标；05F 单侧 Key 摘要只估块质量；被选边仍可用原 Q/K/V 精算 | 代数；可选 VSA 实现 [S0]、[S1] |
| joint_softmax：共同归一化与读出 | 全部可见来源的 logits、原 V → 每头 attention 输出 | 各分支共同分母；保留 token 的计数、K/V 配对、mask 和边去重 | 05C 分开份额与组内内容；05E 在此替换核；05F 双侧投影也在此改变实际读出 | 源码 [D0]；推导 [05C](05C_H3_SPARSE_ROPE_TRANSFER.md)、[05E](05E_H3_NATIVE_BORDER_COMPLETION.md)、[05F](05F_H3_NATIVE_GEOMETRY_AND_LAYOUT.md) |
| residual_ffn：写回与本行加工 | 各头输出 → WO、attention 门、残差 → 第二次调制、SwiGLU、FFN 门、残差 | FFN 读取本行刚收到的状态；本层新消息向别行传递要等下一层 attention | 05D 的下游响应包含这些环节；attention MSE 不能自动代表最终作用 | 源码 [D0]；[06B](06B_H3_FFN.md) |
| writeback：预测、采样与解码 | 末层行 → 两个输出头 → 目标速度；采样器更新目标 latent，最后解码 | 条件行不作为目标写回；context 末层状态不跨去噪步保留；下一步重新读原条件与新音视频状态 | 区分末层、末步和解码后的影响；仅一处目标状态误差可能在下一步进入另一模态 | 源码 [D5]、[D6]、[D7]；[02B](02B_H3_INPUT_AND_LOOP.md) |

## 2. “一个模态有自己的几何”具体指什么

### 2.1 原信号、token 地址和内容支撑是不同的量

视频首先有帧与像素坐标，音频首先有样本时间与声道，文本有序列顺序。这些关系经各自编码器进入不同的 latent 或 hidden rows。H3 在此基础上规定 token 的排列与位置编码，再通过训练学会使用这些位置。它没有要求“时间 RoPE 通道只装时间信息”或“空间通道只装局部像素”。[VAE 与输入编码][D2]、[视频 VAE][D3]、[音频 VAE][D4]

| 行的来源 | 原 token 怎样产生 | 原地址／坐标表达什么 | 不能直接据此推出什么 |
| --- | --- | --- | --- |
| VAE 首帧或参考视频 | 视觉 VAE 得到 24 通道 latent，再以 1×2×2 patch 打成 96 维行 | 该 latent 网格上的采样与写入位置 | 该行只依赖对应的一个像素方块；相邻行在深层必然相似 |
| 目标视频 | 先在目标 latent 网格上采样噪声，再以相同 patchify 形成行 | 将来由解码器解释的时空地址 | 推理开始时已经编码了一段真实目标视频 |
| 参考音频 | 每个声道通过同一 mono 音频 VAE，再按 L 全序列、R 全序列打包 | 声道身份和该声道的时间索引 | L/R 在语义或统计上独立；每行只有 25 ms 的信号支撑 |
| 目标音频 | 每声道目标 latent 噪声，后续随去噪更新 | 音轨输出的声道和时间地址 | 它一开始就保存提示词中事件的真实起音时间 |
| 纯文本 context | tokenizer 与 Qwen3-VL 形成 hidden rows，再投影/refine | 原 context 序列身份 | 每 64 行构成一个固定语义单位；序列位置可直接换算成秒 |
| VLM 视觉 context | 图像/视频进入 Qwen3-VL，形成 prefix 中的视觉 hidden rows | 视觉来源及 prefix 角色；H3 主干坐标为该 prefix 行的位置 | 可以凭 video tag 把它们重排成目标视频的 3D 网格 |

视觉 VAE 的卷积、逐帧 GroupNorm，以及启用时的 tile/重叠处理会让一个 latent 依赖多个输入位置。空间压缩率 16 与 DiT 的 2×2 latent patch 给出名义空间步幅 32 像素，**这个步幅不是精确感受野大小**。音频 VAE 的总下采样率 800，在 32 kHz 下给出每声道 40 latent/s；它的卷积与 latent 注意力也不能被解释成互不重叠的 25 ms 切片。[D3]、[D4]

可以给一行同时保留三个不同对象：原坐标 $p_i$；当前特征 $h_i^\ell$；它对原信号的依赖集合 $\mathcal S_i^\ell$。示意地，

$$
\mathcal S_i^\ell=\{\xi:\partial h_i^\ell/\partial x_\xi\ne0\}.
$$

这个集合描述指定输入点附近的依赖，不自动等于显著贡献的有效支撑。编码器和后续 attention 可扩大依赖范围，row 的输出地址仍然不变。QK-Norm 不混行，RoPE 是逐行旋转；两者没有替每个向量附上一份完整感受野，也不把它恢复成局部信号。

### 2.2 哪些坐标必须沿用原约定

固定 FL2VA 路径中，context 第 $s$ 行采用 $p_s=(s,0,0)$，包括其中的视觉行。目标音频与视频从 prefix 长度给出的共同 rotary 原点开始。音频时间每个 latent 增加 1；视频时间累计 $(1,4,4,4,4)\times5/3$ 的间隔，使默认 24 fps 的帧尺度与每声道 40 Hz 的音频 latent 尺度对齐。空间坐标按 latent 画幅面积平方根归一化并缩放 32。左右音频的高度为 0，宽度取相应网格的首末位置。[D1]

Ref2VA 的参考实例按打包次序推进 rotary 原点：独立图像、独立音频、参考视频/声轨分别有自己的跨度规则，之后才是目标音视频。因此“某时刻相同”必须说明是在同一媒体实例、同一原点下比较。原点和尺度不能从稀疏后的新行号重建。[D1]

这些位置是模型定义的坐标，不是注意力重要性的证明。特别是 prefix 的 $p_t=s$ 是序列编码约定，不是视频的物理时刻。一个 reference row 与 target row 可以坐标相同而内容、噪声时间、角色和输出去向不同。

## 3. 进入一层后，哪些信息在哪里相遇

以下按列向量写单行特征；层号为 $\ell$，去噪步为 $k$，媒体时间与 rotary 坐标另记。默认配置的 hidden 宽度为 5376，注意力有 56 个 128 维头，故 Q/K/V 的投影总宽度为 7168；SwiGLU 乘积宽度为 14336。共享 hidden 宽度不能误写成 heads×head_dim。[D0]

### 3.1 条件投影与 context refiner

视频 patch、音频 latent、context hidden rows 各有自己的输入投影。context 从 5120 维映射到 5376 维后，先经过两层无 AdaLN、无本主干 RoPE 的 refiner，最后才与 VAE 条件和目标音视频行一起进入共享块。refiner 内有 attention 和 FFN，因此 prefix 的一行此时已可能包含其他 context 行的信息。[D0]

同一请求中，原编码与 refiner 输入固定，和主干某层的 context 状态是两回事。主干里的 context 随层读取音视频；第一层的 Q/K 也还要经过当前去噪时间对应的 AdaLN。因而“context 编码可复用”不能直接推出“所有层的 context K/V 跨步可复用”。

### 3.2 AdaLN、共享 QKV 与每头归一化

设层入口为 $h_i$。本层 attention 分支的输入可写为

$$
a_i=(1+s_i^{\mathrm{attn}})\odot\operatorname{RMSNorm}_1(h_i)
+b_i^{\mathrm{attn}}.
$$

调制来自本层对时间嵌入的投影，按该行的时间索引与 modality tag 取表；代码的索引为 $3\,\text{timestep\_index}+\text{tag}$。context 默认跟随目标视频的噪声时间，音频与参考条件按各自约定取时间。因此固定媒体坐标不等于固定调制。[D0]、[D1]

共享的 $W_Q,W_K,W_V$ 对所有行投影，再拆成头。对每头，

$$
q_i=\operatorname{RMSNorm}_Q(W_Qa_i),\qquad
k_i=\operatorname{RMSNorm}_K(W_Ka_i),\qquad
v_i=W_Va_i,
$$

其中投影与切片已按该头理解。QK-Norm 不混其他 row，也不在 H3 中跨头归一化；它会让同一头内各通道经共同范数相互依赖。实际 learned gain 与 epsilon 也要保留，不能把输出无条件当成单位长度向量。[D0]

### 3.3 原 RoPE 与联合读取

完成归一化后才施加原位置旋转：

$$
\widetilde q_i=R(p_i)q_i,\quad
\widetilde k_j=R(p_j)k_j,\quad
L_{ij}=\frac{\widetilde q_i^\top\widetilde k_j}{\sqrt{128}}.
$$

对 query $i$，context、VAE 条件、目标音频和目标视频中的可见行共同进入一个分母。原单请求路径是非因果全注意力；引入稀疏后则必须明确新的支持集合 $\mathcal J_i$：

$$
Z_i=\sum_{j\in\mathcal J_i}e^{L_{ij}},\qquad
U_i=\sum_{j\in\mathcal J_i}e^{L_{ij}}v_j,\qquad
o_i=U_i/Z_i.
$$

这些公式指定的是计算的数值，不要求把完整 $L$ 或概率矩阵物化到显存。精确 FlashAttention、分页和 online softmax 可以采用不同执行次序，但仍需得到同一个行归约。

### 3.4 WO、两次残差与逐行 FFN

将各头读出拼接，得到注意力写回，再加工本行：

$$
g_i=h_i+d_i\odot W_O\operatorname{concat}_a(o_i^a),
$$

$$
u_i=(1+s_i^{\mathrm{ffn}})\odot\operatorname{RMSNorm}_2(g_i)
+b_i^{\mathrm{ffn}},
$$

$$
h_i^{\ell+1}
=g_i+e_i\odot W_2\big[(W_vu_i)\odot\operatorname{SiLU}(W_cu_i)\big].
$$

$W_v,W_c$ 是 FFN 的两路投影，不是 attention 的 Value；$d_i,e_i$ 是两次残差门，没有被限定在 $[0,1]$。这些权重在同层跨模态共享，但各行的输入、调制与门不同。[D0]

同层 Q/K/V 都来自旧的 $h^\ell$。如果本层视频把一条消息写进 context，音频读取这份新 context 最早在下一层；本层 FFN 只能加工自己已经读到的消息。只改本层视频 attention 输出，不能追溯改变同层音频已经算出的读出。修改共享 FFN 权重则可同时影响所有模态，不能把同时变化误认成行间传递。[05B](05B_H3_SINGLE_STREAM.md)、[06B](06B_H3_FFN.md)

## 4. 保持原编码与原位置关系，具体允许什么操作

### 4.1 需要随 row 一起保留的内容

以“复现同一个 attention 算子”为目标时，需要保留该边使用的 Q/K 内容、相对旋转、V、可见集合及计数。实现还要能还原 row 的 role、实例、声道、tag、时间索引和输出位置。**内存地址是执行坐标，原 position ID 是模型坐标。** 两者可以不同。

H3 的 partial RoPE 在 rotate-half 物理布局中为：

| 子空间 | 128 维 head 中的实际通道 | 原位置的作用 |
| --- | --- | --- |
| t | [0:16] 与 [48:64] 成对 | 时间坐标的 16 个频率平面 |
| h | [16:32] 与 [64:80] 成对 | 高度坐标的 16 个频率平面 |
| w | [32:48] 与 [80:96] 成对 | 宽度坐标的 16 个频率平面 |
| pass | [96:128] | 本次 RoPE 直接通过 |

因此不能把前三个连续 32 维片段直接当成 t/h/w。pass 也可能包含先前层积累的位置与跨模态信息。“直接通过”只描述本次位置算子。[D0]

### 4.2 已有严格依据的执行自由

令 $A(Q,K,V;M)$ 表示使用 mask $M$ 的 attention，且 Q/K 已正确完成 RoPE。独立的 query/key 置换满足

$$
A(P_QQ,P_KK,P_KV;P_QMP_K^\top)
=P_QA(Q,K,V;M).
$$

输出按 query 逆映射恢复；K 和 V 共用 key 映射。若在 RoPE 前重排，原 position IDs 必须同行排列。不同来源可分批执行并携带各自的 $(Z,U)$ 或 LSE 状态，最后按同一 query 合并。重叠 gather 必须去重或保持原计数，padding 既不能贡献分子，也不能进入分母。

| 变换 | 精确保留的对象与条件 | 不自动覆盖的内容 |
| --- | --- | --- |
| 原 row 的可逆布局变换 | Q/K/V、mask 和各自映射一致时，恢复同一读出 | 在新顺序上重新分组、选边会产生新的近似 |
| 互斥 key 分区的 online softmax 合并 | $o_i=(\sum_rU_{ir})/(\sum_rZ_{ir})$ | 分支各自归一化后直接平均通常不同 |
| 所有关联位置共同平移 | 固定频率、固定可见边时，相对旋转 $R(p_j-p_i)$ 不变 | 只移视频、逐块归零、改物理路由边界不满足同一条件 |
| post-RoPE 对偶换基 | $\widetilde q'=B\widetilde q,\ \widetilde k'=B^{-\top}\widetilde k$ 保 QK 内积 | 有限精度、量化分组、Value、其余网络不自动随之等价 |
| pre-RoPE 共同正交换基，沿用原 $R$ | 必须对全部相关相对位置满足 $U^\top R(\Delta p)U=R(\Delta p)$ | 任意跨频率、跨 t/h/w 混合不一般满足 |
| 任意正交换基并同步共轭位置算子 | 令 $R'(p)=UR(p)U^\top$，整个表示可等价 | 共轭后的实现成本与原高效 RoPE 不一定相同 |

通用三维坐标下，各二维频率平面内的旋转、相同位置表示的重频子空间内合法混合，以及 32 维 pass 中的任意正交变换可满足相应条件。t/h/w 即使有相同数值频率，也由不同坐标驱动，不能据此任意混合。这些自由度讨论位于 QK-Norm 之后；把变换前移过带 learned gain 的 Norm 需要重新核对。[05C](05C_H3_SPARSE_ROPE_TRANSFER.md)

这里只要求当前内积时，保留相位作用比保留原内存顺序更根本；要继续按原几何路由、重算 RoPE 或解码，还须保留原坐标映射。精确实数等价也不代表更改归约顺序后逐 bit 相同。

## 5. 4³、文本 64、左右 64：原 token 与执行分块的核对

### 5.1 三层对象分别来自哪里

原 H3 的视频 token 来自 1×2×2 latent patch。假设 token 网格为 $T\times H\times W$，4×4×4 指在这张**已经 token 化的网格**上取 64 个 token。音频或 context 的“64 行”同样是后加的分组粒度，不是 VAE 或 tokenizer 提供的 64-token 基本单元。[D0]、[D1]

固定 SGLang 的 VSA-H3 源码明确写明：FastH3 训练使用 4×4×4 逻辑 tile；FastH3 Omni 使用 4×4×8 的 128-token 逻辑 tile，执行时分为两个连续 64-token kernel blocks。这里是该版本实现对稀疏学生及 kernel 的约定。base H3 与带 trained compression gate 的学生还具有不同分支配置，不能把该声明改写为原 H3 的编码器结构。[S0]

| 层次 | 此处的具体对象 | 可改变什么 |
| --- | --- | --- |
| 原 token 化 | 视频 1×2×2 latent patch；每声道音频一条 32 维 latent 行；context hidden 行 | 改它会改变模型入口的含义或维度 |
| 逻辑分组 | 视频 4³、单声道时间片、配对 L/R、prefix 段等 | 可以在保留原 row/坐标的前提下定义；须另外验证摘要与路由 |
| 物理执行 tile | kernel 的 64-token blocks，或多个 blocks 承载一个逻辑 tile | 可以选择布局与有效 mask；不应把同 tile 内所有 pair 自动当作允许边 |

### 5.2 固定实现没有保证“左右声道各自切 64”

普通 T2VA/FL2VA 的 VSA 调用实际传入：

~~~python
audio_rows = int(packed["audio_pos"].numel())
prefix_segments = (text_len, cond_rows, audio_rows)
~~~

其中 $audio\_rows=2\,audio\_t$，是整个 L 序列接整个 R 序列的长度。backend 对每个传入 segment 按逻辑 tile 大小连续切块，未把 L/R 再拆成两个 segments。每声道长度不是 64 的整数倍时，一个 64-token tile 可以同时含左声道末尾和右声道开头。[S0]、[S1]、[S2]

例如每声道有 $U=100$ 行，音频局部地址 $[64,128)$ 包含 L 的时刻 64…99 与 R 的时刻 0…27。这不是同步 L/R 配对。它仍可作为合法内存块保存原 row，但“块内相邻”“同一时间窗”和“同一声道”已经不是同一件事。

Ref2VA 按参考音频实例与目标音频实例形成各自 segments，实例内部同样未按左右声道拆分。源码注释说 prefix tiles 不跨 segment 边界，保证的是调用方实际定义的 segment，不是隐含的声道边界。[S1]、[S2]

若分析中主动规定 L64 与 R64 两个声道纯块，它们合计 128 rows；这是一种明确的新逻辑分组。每声道 40 Hz 下，64 个采样间隔名义为 1.6 s，首末位置相距 1.575 s；它不等于 encoder 感受野。改成 LR 交错后连续取 64 rows，仅有每声道 32 个时刻；若要保持原 L64+R64 集合，需保留全部 128 rows。[D4]

### 5.3 分块与 RoPE 在这个实现中的先后

该 VSA backend 明确接收 post-norm、post-RoPE 的 Q/K/V，之后用 pack_index 组织执行 tile，结束后用 unpack_index 恢复输出。这样做没有把原 position ID 改成 tile 内编号。块均值摘要和实际选边仍可改变近似误差，但不能把所有误差统称为“重排破坏了 RoPE”。[S0]

## 6. 将打分摘要与实际读出近似放在两个边界

一个摘要可以只决定“哪些原边值得精算”，也可以直接替代某些边的质量和 Value 读出。两者必须分别命名、计时和验证。

### 6.1 只用于路由：原 Q/K/V 保留，误差进入支持集合

在固定同一层入口、相同已算 Q/K/V 的比较中，以 05F 的单侧 Key 投影为例，辅助字段给出估计的 $\widehat Z_{iB}$ 或质量区间，路由器据此选块。选中块仍用原始 $\widetilde q,\widetilde k,v$ 计算。这里的误差是路由是否漏掉必要内容；本层原 buffer、原位置及选中边 logits 可以保持原样。

这不保证完整稀疏轨迹中每层的 Q/K/V 都与 dense 一致。固定上述入口与相同分组、投影规则时，router-only 不改写已经算出的字段及其投影残差；实际路由改变当前 attention 输出后，会进一步改变下游 hidden 与重新计算的 Q/K，即使骨干参数仍被冻结。

这个构造不要求 Query 也按轴分离，比双侧张量积读出少一个结构条件；但 Key 的内容投影、界的宽度、摘要生成与评分成本仍要测量。没有必要为了得到辅助评分而把主 attention 的原 Key 覆盖掉。[05F §6.5](05F_H3_NATIVE_GEOMETRY_AND_LAYOUT.md#65-只压缩-key也能得到更弱假设的块质量路由)

### 6.2 实际改写读出：需要同时解释分子与分母

05E 用真实原生行列构造 VV 基底，在未精算区域使用近似核，精算块替换该区域的基底。05F 的双侧内容投影则构造可作 mode product 的正核。这两种方法即使保留原 V，也已经改变实际 attention 权重；“Value 没有池化”不等于输出无损。

对完整 query，按来源组 $m$ 写

$$
Z_{im}=\sum_{j\in m}e^{L_{ij}},\quad
u_{im}=Z_{im}^{-1}\sum_{j\in m}e^{L_{ij}}v_j,\quad
p_{im}=Z_{im}/\sum_nZ_{in}.
$$

原输出是 $o_i=\sum_mp_{im}u_{im}$，候选输出满足精确误差分解

$$
\widehat o_i-o_i
=\sum_m(\widehat p_{im}-p_{im})u_{im}
+\sum_m\widehat p_{im}(\widehat u_{im}-u_{im}),
$$

前提是相应组的质量非零。第一项是来源份额变化，第二项是组内内容变化。某组被删空时需单独定义与记录，不能继续代入不存在的组内均值。[05C §2](05C_H3_SPARSE_ROPE_TRANSFER.md#2-稀疏误差需要分成来源份额与组内内容)

只删除 VV 边、保持其余 logits/values 时，若删去原整行质量 $\delta_i$，完整保留的音频或 context 份额变为 $p_{im}/(1-\delta_i)$。令被删部分的 Value 均值为 $\mu_D$，则

$$
\widehat o_i-o_i=\frac{\delta_i}{1-\delta_i}(o_i-\mu_D),
\qquad 0<\delta_i<1.
$$

所以保留全部跨模态边只保住原边的存在与未归一化分数，不固定 video query 的跨模态份额。若整个音频 query 行仍精算，而且两边本层入口相同，其本层输出才与 dense 一致；下一层可能已经读到改变的视频。

### 6.3 一次均值不能代表任意 query 的读取

对两个 post-RoPE key/value $\pm a,\pm b$，将缩放吸入 $a$，query 坐标为 $x$，有

$$
Z(x)=2\cosh(ax),\qquad u(x)=b\tanh(ax).
$$

均值 K/V 均为零。补上 token 数也只有 $\widehat Z=2,\widehat u=0$。在 $x=0$，质量与输出恰好相同，但 $u'(0)=ab$，池化分支导数为零。这是 05D 已验证的合成反例：当前点的低误差、原相位编码、某个块的几何紧凑性，均不能单独证明条件响应被保留。[05D §2](05D_H3_FUNCTIONAL_SPARSE_METHOD.md#2-均值池化的风险来自相位分布与非线性读取)

## 7. 原生网格提供可检验的轴，不提供轴分离的保证

### 7.1 哪一步引入了新的内容假设

H3 的 t/h/w RoPE 分解了旋转算子，但旋转前的每个通道块都可以依赖整张输入。视频 VAE 的内容、Qwen3-VL 的条件、共享投影、逐行 Norm，以及之前所有层的联合读取都可能形成跨轴依赖。

05F 的张量积核成立，需要先把 Norm 后、RoPE 前的内容投影到特定坐标依赖子空间。例如让时间通道只依赖 t、高度通道只依赖 h、宽度通道只依赖 w、pass 在块内为常量。之后才有

$$
\widetilde L_{thw,t'h'w'}
=b+\ell_t(t,t')+\ell_h(h,h')+\ell_w(w,w'),
$$

$$
\exp\widetilde L=e^bA_t\otimes A_h\otimes A_w.
$$

这是**对投影后的字段精确**的等式。原 H3 是否接近这个子空间，由内容残差及其对 logits、共同分母、Value 读出与功能的影响决定。没有实施该投影、也未观测到相关结构时，不能从 native grid、平滑性或单位 RMS 直接走到张量积执行。

### 7.2 平滑、单位 RMS、Q=K 仍可不可分：本轮必要反例

取二维网格 $(t,x)\in\{0,\pi/3\}^2$，令四维 RoPE 前内容为

$$
q(t,x)=k(t,x)=\kappa(t,x)
=\sqrt2(\cos x,\sin x,1,0).
$$

它对时间恒定、对空间光滑，且每行

$$
\operatorname{RMS}(\kappa)
=\sqrt{\|\kappa\|^2/4}=1.
$$

前两维按 $R_2(t)$ 旋转，后两维按 $R_2(x)$ 旋转。固定 query 在 $(0,0)$，用整个 head 的 $\sqrt d=2$ 缩放，原 scaled logit 为

$$
L(t,x)=\cos(t+x)+\cos x,\qquad
[L(t,x)]_{t,x\in\{0,\pi/3\}}
=\begin{bmatrix}2&1\\3/2&0\end{bmatrix}.
$$

若这个固定 query 对 key 网格的指数核能写成 $a(t)b(x)>0$，则 logit 必须可写成 $\log a(t)+\log b(x)$，其混合差分应为零。实际

$$
\Delta=L(0,0)+L(\pi/3,\pi/3)-L(0,\pi/3)-L(\pi/3,0)
=2+0-1-3/2=-1/2\ne0.
$$

等价地，$W_{00}W_{11}/(W_{01}W_{10})=e^\Delta\ne1$。时间 RoPE 通道承载了随 x 变化的内容，旋转后出现 t-x 耦合。这一反例不依赖额外归一化制造误差。

这里的 2×2 对象是**固定一条 query 后，将四个 key 按 t/x 恢复的坐标表**，不是把完整的 4×4 query–key attention 矩阵偷换成 2×2。它只需一个 query 就能反驳“上述约束足以保证每条读取按 key 的两轴分离”。这是一项解析及合成数值核对，不是 H3 实测。

### 7.3 已证明的资源与尚未证明的收益

若确实具备张量积结构，普通 $N\times N$ 核仍可满矩阵秩，按配对轴展开却低分离秩；05F 的合成例正验证了这一点。它说明可利用的结构不只有矩阵低秩。它没有证明真实 H3 具有这种结构。

放宽为 $\{t\}\mid\{h,w\}$ 等分组可以降低内容投影残差；对应分离核仍需要双方兼容的轴分区。L2 内容误差下降不保证输出或成片误差单调。投影后再做一般全向量 RMSNorm，也可能经逐位置分母重新耦合各轴。原 Norm 应先执行，新增投影究竟只服务摘要还是改写实际核，继续按第六节分别登记。

## 8. 将 05D、05E、05F 按作用位点重新组织

原推导继续保留，阅读顺序改由执行边界决定。当前的优先实施约束是保留原 Q/K/V 和原位置，先验证可逆布局与辅助打分；需要改变实际核的分支，单独建立误差与成本证据。

| 机制位点 | 相关内容 | 改变的对象 | 首先要证明或测到什么 |
| --- | --- | --- | --- |
| RoPE 后的物理布局 | 05F §2–5：cube、fiber、独立 Q/K 排列、多视图归约 | 地址与执行格式；逻辑边固定时没有模型近似 | 逆映射、mask、去重、共同 LSE 正确；真实 GPU 的 gather/pack/归约成本 |
| scores 前的辅助摘要 | 05F §6.5：单侧 Key 内容投影、块质量区间 | 评分摘要与候选名单；精算仍读取原 Q/K/V | Key 残差、界宽、保留质量与 Value 方向；候选并集后的实际执行量 |
| scores 的选择目标 | 05D：门导数、跨层有向响应标签 | 训练/校准路由器的目标与预算 | 同一 router 容量、补偿和真实预算下，是否优于 mass/当前输出目标 |
| joint_softmax 的背景核 | 05E：原生 S 行列、四角交互、小字典跨块共享 | 未精算 VV 的正核与摘要读出 | $r_{ij}=(q_i-q_a)^\top(k_j-k_b)/\sqrt d$ 的分布；小字典是否跨块有效；统计导出是否便宜 |
| joint_softmax 的结构收缩 | 05F §6.2–6.4：双侧内容投影与完整 Value 的 mode product | 实际近似 Q/K 内容及其指数核 | 真实内容的轴耦合、相位保留后的质量/输出误差；因子构造、临时张量和收缩总成本 |
| residual_ffn 与后续层/步 | 05D 响应诊断、05B/06B 的中转分析 | 观测位置，或另行训练的骨干参数 | attention 误差是否穿过 WO、门和 FFN；局部诊断是否预测速度、同步与视觉结果 |

05D 的导数是在指定点、指定扰动方向上的诊断；高稀疏度的有限删边仍需实际前向。05E 的四角恒等式对原 Q/K 精确，令剩余项接近零才是近似假设。05F 的原位置重排是等价操作，内容投影是另一项有损操作。这三种证据强度不能相互替代。

路线之间可以组合，但每增加一个组件都要说明它需要哪些在线量。原生小模态行已经做 dense attention，不表示标准 backend 已免费导出逐视频块的绝对 $Z/U$。遍历所有固定大小块对的轴核，也仍可能有二次复杂度；减少单块算术数不等于获得子二次算法或端到端提速。

## 9. 输出头、采样闭环与解释性结论的适用范围

固定 Diffusers 版本在末层后先对所有行做最终归一化与按时间调制，再让视频头和音频头都投影整条序列，最后各自选择相应行。视频选择结果仍含 VAE 条件行；采样器只对生成目标写回。实现究竟先选行还是先投影，与哪些行会改变最终输出需要分别判断。[D0]、[D5]

两路速度来自同一次旧音视频状态的联合前向，随后各自按噪声日程更新：

$$
(v_k^V,v_k^A)=F_\theta(V_k,A_k,C,R,\tau_k^V,\tau_k^A),
\qquad
X_{k+1}^m=X_k^m+(\tau_{k+1}^m-\tau_k^m)v_k^m
$$

为默认确定性 Euler 写法。模型中的 $\tau$ 越接近 1 越靠近数据端；它不是媒体时间。代码先写视频再写音频，也不会让已经算好的音频速度读取新视频。下次前向才再次协调。[D5]、[D7]

循环末尾去除条件行，还原目标视频 latent 网格与每声道音频序列，再分别解码。最终第 1 帧是否逐像素复现首帧、某声源是否正确绑定、事件是否同步，都需要解码后的观测。[D6]

这条依赖链给出几项可区分的解释性判断：

- 固定本层入口，只删 video query 的 VV 候选，audio query 的本层输出可保持精确；其下一层读出和下一步轨迹不能据此宣称精确。
- 改最后一层视频 FFN，当前音频预测可不变，但画面事件时间变化仍会改变相对同步；若尚有下一步，音频也可能再受影响。
- 最后一层新生成的纯 context 状态没有下一次主干读取；下一步重新送入原条件。将这一点提前到中间层就会漏掉中转路径。
- 热图、可解码特征和干预后的功能变化是不同证据。05C 已归档 H3 与其他架构的解释性研究；它们支持迁移探针、恢复实验与因果问题，不能自动迁移头编号、层职责或安全稀疏率。

## 10. 同阶段看 Wan：哪些差异实际改变了推论

这里仅对照既有讲义的 Wan2.2 I2V A14B 路径，不把“视频 DiT”与“单流”当成互斥类别。H3 本身也是视频生成 DiT。[W0]、[05B](05B_H3_SINGLE_STREAM.md)

| 阶段 | Wan 既有机制 | H3 固定路径 | 对当前研究的影响 |
| --- | --- | --- | --- |
| 输入与条件 | 首帧 VAE/掩码进入视频入口；文本由外部编码器准备 | 首帧同时形成 VLM context 与独立 VAE 条件行；还生成音频 latent | 不能把全部 visual tag 都当成一张目标网格，也不能把条件都压进短文本集合 |
| QKV 与 QK-Norm | 视频 self-attention 与文本 cross-attention 分开；既有 Wan self-attention 对投影总宽度做 QK-Norm 后拆头 | 主干各模态共享 QKV；拆头后分别做 QK-Norm | 跨头归一化影响和联合模态状态都要按实际实现定位 |
| 注意力归一化 | 视频 self-attention 与后续文本 cross-attention 各有分母 | 全部可见来源共用一个分母 | VV 近似可以改变视频读取音频/context 的份额 |
| 条件更新与中转 | 主干不把视频读出的新信息写回外部文本表 | context 本层读媒体，下一层可提供新 K/V | 静态文本 KV 缓存与“保护小模态”结论需要重新核对 |
| 残差与 FFN | attention 后继续处理视频行，既有 FFN 使用 GELU | attention 后各类行经共享 SwiGLU，调制和门依角色选取 | 通信误差会被本行加工，下一层再扩散；FFN 本身仍不做跨行读取 |
| 采样与输出 | 更新视频轨迹 | 两路速度、两套日程、共同读取旧状态后分别写回 | 声画同步需要同时观测事件时间，不能由单侧输出误差推出 |

## 11. 已经得到什么证据，真实 H3 还缺什么

### 11.1 可回溯的结论登记

| 证据层次 | 当前可用的内容 | 不能升级成的结论 |
| --- | --- | --- |
| 固定源码 | 编码与 token 来源；tag/role/position 区别；每头 Norm；96rot/32pass；联合读取；写回顺序；VSA 的 tile 和音频 segments | 已加载 H3 权重，或已观察真实头/层的数值结构 |
| 严格推导 | 独立 Q/K 置换、共同 LSE；份额/内容分解与删边公式；RoPE 换基条件；四角恒等式；满足结构假设后的张量积收缩 | 不附条件的压缩保证，或任意数据上的质量稳定 |
| 现有合成 oracle | 05D 的响应反例；05E 的重构/替换/界；05F 的布局覆盖、秩区别、任意 V 收缩、单侧质量界 | H3 的投影残差、native anchor 覆盖率、GPU 或成片收益 |
| 本轮解析反例 | 平滑、单位 RMS、Q=K 仍有非零混合差分 | H3 必然不可压缩；它只排除了过强的充分条件 |
| 待真实 H3 验证 | 原生字段的内容耦合、路由有效性、跨模态响应、最终质量与真实开销 | 当前还没有支持任一新候选优于既有方法的实测 |

现有复算入口为 [功能响应 oracle](h3_functional_sparse_oracle.py)与[结果](h3_functional_sparse_oracle_results.json)、[边界补全 oracle](h3_border_completion_oracle.py)与[结果](h3_border_completion_oracle_results.json)、[布局 oracle](h3_geometry_layout_oracle.py)与[结果](h3_geometry_layout_oracle_results.json)、[张量积 oracle](h3_geometry_tensor_product_oracle.py)与[结果](h3_geometry_tensor_product_oracle_results.json)。本篇不将旧脚本中的构造重标为真实 H3 验证；新增平滑反例的完整计算已写在 §7.2。

### 11.2 下一组观测按执行边界安排

| 待判别问题 | 固定什么 | 需要记录什么 |
| --- | --- | --- |
| 改变的是布局还是模型？ | 同一层、头、Q/K/V、原 position IDs 与同一逻辑 mask | pack/unpack、K/V 配对、mask 与输出一致性；格式转换耗时 |
| 摘要是否足以选边？ | 精算仍用原 Q/K/V；固定预算与补偿 | 逐 query 的真实/估计块质量、Value 对比、候选并集与路由成本 |
| 坐标依赖子空间是否适合？ | Norm 后、RoPE 前真实字段与原通道配对 | 各轴/轴组内容残差、混合差分、log-mass、完整 V 读出；按层/头/噪声阶段分布 |
| 原生行列是否提供便宜参照？ | 同样锚数、精算预算、受保护边 | 05E 的交互剩余量、跨块共享率、额外统计导出与读取成本 |
| 局部改善能否保住功能？ | prompt、seed、完整日程与同一参考 | 速度预测、有向条件响应、车头过灯/声音起点等成片事件；视频与音频质量分别观察 |

这些观测保留原 Q/K/V 与坐标作共同参照。若评分摘要有用而实际核投影误差大，就只在路由中使用摘要；若结构只在少数层头成立，就限定该范围；若真实格式成本抵消算术收益，则保留机制认识，不把合成计数写成速度结果。

## 固定实现与资料入口

以下代码链接全部使用本组讨论已有的固定提交。本文沿用旧文献台账，不新增查新结论。

- **D0**：[H3 transformer、refiner、AdaLN、QK-Norm、RoPE、FFN 与输出头][D0]。
- **D1**：[H3 patchify、目标噪声、原 position IDs、参考布局与逐行时间][D1]。
- **D2**：[Qwen3-VL hidden-state 编码、视觉条件与逐声道音频 VAE 调用][D2]。
- **D3**：[H3 视觉 VAE 的卷积、GroupNorm、分块与解码器][D3]。
- **D4**：[H3 mono 音频 VAE、采样率与 latent 率][D4]。
- **D5**：[H3 联合前向与目标采样写回][D5]。
- **D6**：[条件剥离、latent 布局恢复与音视频解码][D6]。
- **D7**：[H3 时间表、速度方向与确定性采样][D7]。
- **S0**：[VSA-H3 逻辑 tile、segment 切分、post-RoPE pack/unpack][S0]。
- **S1**：[VSA-H3 调用方实际提供的 prefix/Ref2VA segments][S1]。
- **S2**：[SGLang 音频行、原坐标与参考 stream 布局][S2]。
- **W0**：[Wan2.2 原注意力、Norm 与 FFN 实现][W0]。

[D0]: https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py
[D1]: https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py
[D2]: https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/encoders.py
[D3]: https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py
[D4]: https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3_audio.py
[D5]: https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/denoise.py
[D6]: https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/decoders.py
[D7]: https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/schedulers/scheduling_minimax_h3.py
[S0]: https://github.com/sgl-project/sglang/blob/84c9e7677a947d368c0d3ffff5861c9c8c8d07b4/python/sglang/multimodal_gen/runtime/layers/attention/backends/video_sparse_attn_h3.py
[S1]: https://github.com/sgl-project/sglang/blob/84c9e7677a947d368c0d3ffff5861c9c8c8d07b4/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/denoising.py
[S2]: https://github.com/sgl-project/sglang/blob/84c9e7677a947d368c0d3ffff5861c9c8c8d07b4/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/packed_sequence.py
[W0]: https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/model.py
