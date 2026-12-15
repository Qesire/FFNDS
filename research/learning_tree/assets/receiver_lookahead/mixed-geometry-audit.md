# H3 跨模态分块：几何来源、作用位点、严格反例与文献证据

核查日期：2026-12-15（北京时间）。本篇由固定源码、数学推导和原始文献阅读构成；未使用 H3 checkpoint，没有真实 H3 张量、视频质量或 GPU 性能实验。

## 1. 可直接交付的结论

**跨模态分块本身没有必然损害注意力的数学依据。** 需要分别判断四个动作：

| 动作 | 是否改变原函数 | 真正需要检查的条件 |
| --- | --- | --- |
| 物理 tile / gather / permutation | 保留身份和全部计算时，实数域不改变 | 原位置、K/V 配对、可见性、逐行调制、输出逆映射 |
| 同一块共享 keep/drop 决策 | 一般改变可表示的稀疏支持集合 | 块内 token 的读取需求是否相容、保护边是否仍执行、实际预算 |
| 块内 mean / merge / summary 替代逐 token 读取 | 一般改变 softmax 的质量和 Value 聚合 | 在实际 query 下的 logit 分散度、Value 与 logit 的联合分布、计数与归一化 |
| 用一个 modality/noise 标签或位置替代整块逐行信息 | 一般直接改变原模型算子 | AdaLN 查表项、原 position IDs、条件/目标角色及来源实例 |

因此“跨模态边重要”和“物理块不可跨模态”是两个不同命题。前者可以得到切边实验的支持；后者在精确 tiling 下有严格反例，在近似路由下需要独立的同预算比较。

H3 原始 attention API 已揭示这一点：固定 Diffusers 实现的 `dispatch_attention_fn` 只接收 Q/K/V、mask 等，不接收模态边界。模态差异此前通过逐行 AdaLN 等进入状态，原 attention 并不要求硬件 tile 模态纯净。对应源码为 `transformer_minimax_h3.py` 173–208。

## 2. 模态几何从哪里产生

将 token 身份集合写成不同来源实例的带标签不交并：

\[
\mathcal I=\bigsqcup_r\mathcal I_r.
\]

这里有五个不同对象，不能互相替代。

1. **媒体与编码网格。** 视频的采样网格和 codec 的步长决定 latent 的多轴地址；音频 codec 决定时间格和声道排列；文本/VLM 编码器决定 context 行及其来源。编码感受野可以重叠，且内容可以依赖很远处，网格地址不等于内容依赖范围。
2. **token 化映射。** H3 的视频 patch 为 `(1,2,2)` latent；patch 内坐标被并入特征轴，再投影到共同 hidden width。生成目标在相应 latent 网格直接采样噪声；只有输入参考媒体实际经过 encoder。`4×4×4` 是 64 个既成 token 的注意力分组，不是原编码单位。
3. **位置映射。** 每个来源有原模型定义的 \(p_i=(t_i,h_i,w_i)\)。这些是 RoPE 的操作坐标，不要求形成所有模态共用的真实世界欧氏空间。
4. **学习形成的读取关系。** \(q_i^Tk_j\) 依赖层、头、噪声阶段和实际内容；Q/K 一般不同，关系有向，也不保证三角不等式。仅由“原生几何”不能推出一种固定的内容相似度或低分离秩。
5. **物理地址。** \(\pi:\mathcal I\to\{0,\ldots,N-1\}\) 只决定怎样存储和访问。一个可逆排列可以改变地址邻接，保留前四项。

### 固定 H3 坐标的事实

基于 Diffusers commit `7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9`：

| 来源 | 原生身份与实际坐标 | 不能由此推出的结论 |
| --- | --- | --- |
| 目标视频 | latent token 的 `(t,h,w)`；空间按画幅面积归一化；时间间隔按 `(1,4,4,4,4)×5/3` | 4 个 latent 帧不等于统一的 4 个像素帧，也不保证相位变化小 |
| 立体声音频 | `(channel,u)`；channel-major；两声道共用时间轴，每个 latent 增加一个 rotary time 单位；40 latent/s | L 尾与 R 头在地址上相邻不代表同步；L/R 的 width 端点编码不是声源的真实场景坐标 |
| context prefix | 原 prefix row；位置 `(row,0,0)`，其中可包含 VLM 视觉来源行 | video tag 不意味着该 prefix 行属于目标视频三维网格 |
| reference 实例 | 各自媒体网格与角色；参考顺序推进媒体 rotary 时钟；有音轨的视频参考共用音画起点 | 仅 modality 标签不足以表示 target/reference、实例和不同噪声水平 |

源码定位：`before_denoise.py` 36–109（网格与 patchify）、112–133（audio）、302–371（T2VA/FL2VA 布局）、634–719（参考/目标身份与时钟）、869–892（初始噪声和 channel-major）；`transformer_minimax_h3.py` 36–37、358–374、530–555、688–704（逐行调制、配置和输出选择）。

### 展平本身与连续分块不同

视频 frame-major 地址为

\[
f_V(t,h,w)=(tH+h)W+w.
\]

一个 \(4^3\) token 立方体通常对应 16 段长度为 4 的原地址，不能通过原序列直接 reshape 为 `[N/64,64,d]` 获得。音频地址为

\[
f_A(c,u)=cU+u.
\]

改为 \(g_A(c,u)=2u+c\) 是可逆交错；随后连续切 64 行则每声道只有 32 个时刻。若 \(U=100\)，channel-major 的 `[64,128)` 包含 L64…99 与 R0…27，这是地址跨界，不是音画同步的几何构造。

## 3. 精确计算允许任意跨模态重排

令 \(Q,K\) 已经完成原 QK norm 与 RoPE。任意 query 置换 \(P_Q\) 和 key/value 共同置换 \(P_K\) 满足

\[
\operatorname{Attn}(P_QQ,P_KK,P_KV;P_QMP_K^T)
=P_Q\operatorname{Attn}(Q,K,V;M).
\]

这里 \(M\) 是对应原 token 对的可见性条件。若在 RoPE 前重排，需把原坐标同行搬运：

\[
R(Pp)(PX)=P[R(p)X].
\]

块可以由视频、音频、文字共同组成；每一对 Q/K 的原相位和每一个 K/V 对仍然正确。在实数域精确，在浮点上可能有归约顺序引起的末位差异。

重新估计量化 scale 的分组、重复 gather 同一 key、改变 padding 计数或把新地址当成 RoPE 坐标，属于另外的操作，不能援引上述恒等式宣称无损。

此置换自由度属于成熟性质。PBS-Attn §3.1 明确给出 query 等变、K/V 置换不变；SpargeAttn A.1 明确在位置编码后重排并在输出逆置换。这些性质不作为本项目的新颖性主张。

## 4. 整块路由：原生块与混合块没有普适优劣

给定 query/key 分区 \(\Pi_Q,\Pi_K\)，整块 mask 的形式为

\[
M_{ij}=\gamma_{B(i),C(j)}.
\]

分块决定哪些边必须共享行动。若一个分区是另一个的细化，则在**相同按边计费模型、允许复现旧支持**的条件下，其支持集合包含旧分区的所有选择，因此最优误差不更差。真实 kernel 的 metadata、启动与 packing 开销要另计。

“纯模态分区”和“跨模态分区”通常互不构成细化，不能直接排序。

### 两个四 token 的严格反例

一个 query，四个 key，logit 全为 0；Value 为标量。原顺序为 \((A_1,A_2,B_1,B_2)\)。比较

\[
\Pi_{native}=\{\{A_1,A_2\},\{B_1,B_2\}\},\qquad
\Pi_{mixed}=\{\{A_1,B_1\},\{A_2,B_2\}\}.
\]

两者每块两个 token，预算均为一个块；甚至允许为各自选择误差最小的块。

| Values | Dense 输出 | Native 最小绝对误差 | Mixed 最小绝对误差 |
| --- | ---: | ---: | ---: |
| `(0,0,2,2)` | 1 | 1 | 0 |
| `(0,2,0,2)` | 1 | 0 | 1 |

这证明模态纯度不能单独决定注意力输出误差。例子为数学构造，不是 H3 数据集结果。

### 共享 query mask 的真正冲突

若同块两条 query 各自需要不相交的 \(k\) 个 key，而整块预算只有 \(k\) 个，则共享 mask 无法同时表示两者的要求。跨模态 query 有可能出现这种异质性；同一模态不同对象/时间的 query 同样可能出现。

可以执行两组所需 key 的并集，同时用逐行内部 mask 保持各自原支持；代价是更高执行容量。只采用并集而不应用逐行 mask，会新增边，因此也不能直接说其输出等于两条原稀疏行。

### 保护策略与稀疏效率的关系

如果一个 K tile 只要含有受保护 token 就必须全选，令

\[
J(\Pi,S)=|\{B\in\Pi:B\cap S\ne\varnothing\}|.
\]

强制执行的 key 槽数约为 \(bJ\)。例如 \(N=4096,b=64,|S|=64\)：保护 token 集中于一个块只需 64 槽；每个块分散一个保护 token 会强制 64 个块，共 4096 槽。首先损失的是稀疏效率。若为满足固定预算而删去其他边或裁掉保护 token，才产生对应近似误差。

对混合 query tile 也一样：保护其中的 S 行而把整块做 dense，只增加计算。按角色拆执行视图、逐行 mask 或局部 dense 补算都可以保持原函数。

## 5. 聚合风险由读取下的分散度决定

令 \(\widetilde k_i=R(p_i)\bar k_i\)，\(\ell_i(q)=q^T\widetilde k_i/\sqrt d\)。块 \(B\) 的真实质量为

\[
Z_B(q)=\sum_{i\in B}e^{\ell_i(q)}.
\]

用 post-RoPE mean key 和计数 \(m=|B|\) 代表它，相当于

\[
\widehat Z_B(q)=m e^{\bar\ell_B(q)}.
\]

其遗漏项可以精确写成

\[
\boxed{\log Z_B=\log m+\bar\ell_B+
\underbrace{\log\mathbb E_{i\sim\mathrm{Unif}(B)}e^{\ell_i-\bar\ell_B}}_{\psi_B(q)\ge0}.}
\]

均值能够精确保留平均 logit，但不能由此保留 log-sum-exp。相位抵消使平均 key 接近零时，真实 block mass 仍可能很大。对小分散度，\(\psi_B\) 的首项为 logit 方差的一半；块内 Value 的条件均值还有 \(\operatorname{Cov}_B(v,\ell)\) 的一阶修正。二者均没有一个由 modality 标签直接决定的项。

若所有块内 key 对目标 query 集产生相同 logit，且这些 key 对每条 query 具有相同可见性，原计数加平均 Value 可以精确表示该块。特别地，不同模态 token 的 post-RoPE key 完全相同，则带 \(\log m\) 质量修正的聚合对任意 query 精确。相同模态也可以有相反的旋转 key：\(\ell_1=a,\ell_2=-a,v_1=1,v_2=-1\)，原块输出 \(\tanh a\)，mean K/V 给 0。

这还表明，几何邻近与模态纯净既不是精确聚合的必要条件，也不是充分条件。

### 原生 audio64 自身已有大相位跨度

固定 H3 的最大 RoPE 角频率是 \(\omega=1\)，同声道音频相邻 latent 的 \(t\) 差为 1。因此 64 个连续 audio token 首末相差 63 radians，约 10.03 圈。

如果仅考察这一时间频率的二维分量，并令其 pre-RoPE 内容恒定，则均值后的幅度比例为

\[
\left|\frac1{64}\sum_{u=0}^{63}e^{iu}\right|
=\frac{|\sin32|}{64|\sin(1/2)|}
\approx0.0179716.
\]

这是该二维频率分量的精确合成计算，不是整条真实 key 的幅度测量。它说明“各声道独立 64”本身并不能阻止高频抵消。连续四个 video latent 时间位置的首末跨度也可能为 15 或 20 个 rotary 单位；`4³` 不是天然低相位变化块。

### 与真实下一层读取的连接

若已有上一轮方法合法提前获得的真实下一层受保护 queries \(q_a^+\)，选择非负权重 \(w_a\)，可定义

\[
G=\sum_a w_a q_a^+(q_a^+)^T/d,
\quad
D_B=\sum_{i\in B}(\widetilde k_i-\overline{\widetilde k}_B)^TG
(\widetilde k_i-\overline{\widetilde k}_B).
\]

则 \(D_B=|B|\sum_a w_a\operatorname{Var}_{i\sim\mathrm{Unif}(B)}[\ell_i(q_a^+)]\)。它给出比标签纯度更贴近 summary 风险的几何量；Value 项、非线性尾项和计算成本仍需另计。该量不用于声称“低 K 分散度必然使当前稀疏路由最佳”。路由保留逐 token attention 时，根本不要求块内内容相同。

任意混合块也可保留多个子摘要：\(B=\bigsqcup_cB_c\)，随后按

\[
Z_B=\sum_cZ_{B_c},\qquad U_B=\sum_cU_{B_c}
\]

合并。物理 tile 与摘要单元不必相同。分别归一化子摘要后相加或平均，会改变原模态份额。

## 6. 上一轮方法真正要求的边界

真实下一层 \(Q_S\) 可提前计算的证明，要求当前层 S query 行仍读取原完整 K/V，且后续逐行映射不变。**它约束的是计算依赖和行动角色，不是物理 tile 的模态纯度。**

S 本身可以含参考视觉、context 的 VLM 视觉行、audio 等，因而不能只按 `video` / `audio` / `text` 标签建立这一集合。若硬件把 S/V query 混在一块而仍能分别执行正确行，证明继续成立；若同一个稀疏动作裁掉了 S 行的读取，证明的前提才失效。

可以继续把原生块作为便宜的初始分区，但下一步应比较：同样角色约束下，哪些 token 共享稀疏行动损失更小，哪些块的 function/Value 修正互相抵消，哪些摘要能在实际 receiver 集上共享。原生坐标负责保持原位置和定义候选邻接，不承担未经证明的最佳分块结论。

## 7. 原始文献和实现能支持到哪里

| 来源及版本 | 本次实际阅读 | 与跨界分块问题有关的证据 | 不能据此宣称什么 |
| --- | --- | --- | --- |
| [StripeAttn v1, 2026-12-08](https://arxiv.org/html/2612.12344v1) | §3、D.1–D.4、E；尤其 D.2、D.4 | D.2 比较默认 64-row query 块与严格 42-row 空间行均值；配对指标未检出显著差别。D.4 分别切断两条音画方向边，调整 router 以避免旁路 | D.2 不是跨模态实验；D.4 的退化证明切边影响，不能转成“混合 tile 有害” |
| [SpargeAttn v2, 2025-05-01](https://arxiv.org/html/2502.18137v2) | §3.2、§3.7、A.1–A.2 | 不相似块保留完整计算；位置编码后重排。A.1 的联合视觉语言模型只重排视觉 | 没有对混合模态与纯模态 tile 的独立因果消融；Hilbert 重排不是内容聚类 |
| [PBS-Attn v1, 2025-10-24](https://arxiv.org/html/2510.21270v1)；[ICML 2026 版本入口](https://proceedings.mlr.press/v306/wang26ir.html) | v1 §3.1–3.4 | 形式化置换性质，以 query-aware key 排序提升块集中度；主对象为 causal LLM prefill | 置换/按读者排列本身已经有先例，不能单独作为本项目贡献；没有 H3 混模态消融 |
| [FlashOmni v1, 2025-09-29](https://arxiv.org/html/2509.25401v1) | §3.1–3.5 | 保护影响文本或受文本指导的视觉块；支持多类稀疏符号 | 支持跨模态更新重要，未建立物理模态边界的必要性 |
| [FastH3 Preview v1, 2026-08-27](https://haoailab.com/blogs/fasth3-preview/) | 官方发布的 checkpoint、稀疏训练与执行设置 | student 只稀疏 VV，文本/audio dense，teacher/critic dense；稀疏 checkpoint 要匹配后端 | 训练后的质量不能隔离“纯模态分块”的单独作用 |
| [SGLang VSA-H3 固定源码](https://github.com/sgl-project/sglang/blob/84c9e7677a947d368c0d3ffff5861c9c8c8d07b4/python/sglang/multimodal_gen/runtime/layers/attention/backends/video_sparse_attn_h3.py) | 完整 backend 与 denoising 调用 | 64/128 logical tile；prefix 按显式 segment 切块；通常音频整体是一个 segment，允许跨 L/R 边界 | 实现的 segment 选择不等于一种模态几何定理；L/R 跨界也没有独立质量证据 |
| [Occipital-Labs/h3-sparse-attn](https://github.com/Occipital-Labs/h3-sparse-attn/tree/4ad4541c54c4d68657ec0d2bafa12c09f6d8ff62) | 取得完整初始 commit；逐行核对 `patch.py`、`routing.py`、`reference.py`、tests/bench | 原 QK norm/RoPE 后对整段连续 128 行分块，不接收模态边界；未选块用均值 K/V 和计数进入近似 | README 质量断言缺少当前仓库的配套任务质量实验；随机张量对自身 reference 测试不是 dense/H3 质量或混块消融 |
| [Spark-H3 文件](https://huggingface.co/Aazeus/Spark-H3/blob/main/h3_sparse_attention/README.md)，页面最后修改 commit `a506693c8410c3d3a1bb0693de2d774c0781a176` | README 全文、commit 页面；未在本次执行 kernel | 默认把 target/context 交界的混合尾块 dense；pad 仅替换用于稀疏执行的虚拟 Q 槽，真实 context Q 另算；原 K/V 不改 | 默认 dense-tail 是工程策略，不能当作 mixed tile 必坏的实验。固定 commit blob URL 本次 web reader 未成功打开，不能冒充已逐行核对代码 |

QUASAR `2612.14231v1` 的主站 HTML、abs 和 PDF 在本次 web reader 均未成功访问。本轮不把二手摘要当作新核查结论；此前项目审计仍可作为待回溯线索。

### 特别需要保留的可复核差别

StripeAttn D.2 的几何分组实验是 **64 token 块跨越 42 token 空间行** 与 **按行 query 均值** 的比较，不改 key 分组，不跨模态，也不证明全部分组均等价。论文报告该设置的 paired 指标没有显著差异，后者延迟约增加 0.9 s（123.44 vs 122.57）。

SGLang 固定 backend 的 `_h3_segment_tile_geometry` 对每个 int segment 独立切 tile，但普通布局实际传入 `prefix_segments=(text_len, cond_rows, audio_rows)`，不是 `(..., audio_left_rows, audio_right_rows)`。因此“这个实现明确左右各 64”仍然是不准确表述。源码定位：backend 61–65、73–153；denoising 1344–1372。

Occipital 实现的实际处理可从接口直接判断：`patch.py` 35–44 先 QK norm/RoPE，再将整段 QKV 交给 kernel；`routing.py` 17–35 对连续 128 行求均值。此实现证明有人采用跨界分块，但不证明这种选择在真实 H3 数据上更好或更差。

## 8. 最有区分力的检验

1. **纯布局检查。** 固定原 Q/K/V、位置和 token 级支持，仅改变跨模态排列和执行 tile；验证误差处于归约精度范围，并比较访问/packing 成本。这回答身份是否真正保留。
2. **路由分区检查。** 固定质量目标、受保护角色、原逐 token kernel 与实际执行预算，比较纯模态、混合和内容/读取相容分区；把打分误差与分区可表示性分开。
3. **摘要检查。** 固定同一组选中边，只改变余项摘要；直接测 \(\Delta Z\)、\(\Delta U-o\Delta Z\)，以及下一层受保护读取误差。这样能够判断失误来自相位/质量估计还是选边。

上述区分可先从少量真实层/头/噪声阶段的 frozen-input 张量完成，之后才需要完整 H3 轨迹。当前数学反例已经排除了“跨模态分块必坏”与“原生几何分块必好”两条普适命题。

## 来源固定链接与 tool refs

- Diffusers model: https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py
- Diffusers input layout: https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py
- Diffusers modality rates: https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/modular_pipeline.py
- SGLang caller: https://github.com/sgl-project/sglang/blob/84c9e7677a947d368c0d3ffff5861c9c8c8d07b4/python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/stages/denoising.py
- StripeAttn primary HTML refs: `turn837270783view0`, `turn763293547view0`（后者含 D.2/D.4）。
- SpargeAttn primary HTML refs: `turn837270783view1`, `turn475327663view2`, `turn510750224view3`。
- PBS-Attn v1 methods: `turn241779496view0`；official PMLR entry: `turn763293547view1`。
- FlashOmni methods: `turn510750224view2`。
- FastH3 official release: `turn837270783view3`、`turn475327663view4`。
- Spark current README: `turn514161665view1`；commit metadata: `turn510750224view4`。
- Occipital repo README: `turn514161665view0`；固定 commit、源码和测试已通过 GitHub connector 直接读取。

主代理使用上述子代理 web refs 前需自己 open 相应原文，再在正式回答中引用。
