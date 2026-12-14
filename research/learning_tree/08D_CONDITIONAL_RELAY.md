# 补遗：H3 动态条件状态与层间中继的有限机制查新

日期：2026-12-15（北京时间）。范围限定为条件 token 的动态状态、跨去噪步缓存、跨层消息消元，以及输入—输出降阶；本轮不扩大为缓存方法综述。H3 的代码事实以主结构审计为准：本补遗使用“同次 DiT forward 中条件 C 被音画更新，下一去噪调用从原条件重置”的前提，未在这里重复核查 H3 实现。

## 结论

**“条件 token 会接收视觉信息并重新指导视觉”已有明确研究；“以跨层条件中继的输入—输出响应为目标压缩其内部状态”在本轮已读 diffusion 主源中未找到直接完成的方法。** 前半句不能作为新发现，后半句只能写成有限检索下的待验证缺口。

FlashOmni 已直接说明 visual→text 更新文本状态、text→visual 回写指导，并据此保护对文本影响大或受文本指导强的视觉块。DifFRACT 已通过局部替换模型追踪跨层、跨 stream 的语义路径。DiTFastAttnV2 已保护文本相关区域并按 head 跨步复用输出。一般线性时变系统的输入—输出平衡降阶也早已存在。因此拟议工作需要区别于上述各点的简单组合，并证明它能够保持 H3 的实际条件中继响应且节省总成本。

## 1. 最邻近主源与精确边界

| 主源 | 本轮实际读取 | 已有机制 | 与拟议层间条件中继的边界 |
|---|---|---|---|
| [FlashOmni v1，2509.25401](https://arxiv.org/html/2509.25401v1) | §3.2–3.5，尤其 Observation1 与两项缓存评分 | vision→text contribution、text→vision guidance 判断哪些视觉块不能缓存；跨去噪步 update/dispatch；输出投影后汇总缓存 | 明确承认条件会被生成状态更新。选择依据是当前压缩 attention map 的方向分数；所读方法没有消元条件内部状态，也没有匹配 \(E_\ell A_{\ell-1}\cdots B_j\) 的跨层传递核。 |
| [DiTFastAttnV2 v1，2503.22796](https://arxiv.org/html/2503.22796v1)；[ICCV2025正式论文](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_DiTFastAttnV2_Head-wise_Attention_Compression_for_Multi-Modality_Diffusion_Transformers_ICCV_2025_paper.pdf) | §3.1–3.4、§4设置及消融 | Arrow保留全部涉及文本的注意力区域；按head缓存前一步同层 attention output；用单层RSE校准混合方案 | 直接保护局部边及同层跨步输出。压缩的是计算，不是以可达/可观测子空间降阶条件状态。实测对象SD3/FLUX图片；没有H3的A→C→V及反向响应评估。 |
| [DifFRACT v2，2606.15796](https://arxiv.org/html/2606.15796v2) | §3.1–3.3、局部替换模型说明及摘要中的迁移范围 | 时间条件transcoder替代双流MLP；冻结attention概率、LN分母及active set，加入原输入的重建误差，得到局部仿射归因模型；跨层、跨stream virtual weights | 提供中继路径分析的直接近邻，但目标是解释/干预，非推理状态压缩。对当前输入“精确重建”不等于完整原网络的扰动Jacobian。冻结P省略了扰动引起的dP项；主实验FLUX双流，并扩到FLUXdev/SD3.5。 |
| [Farhood & Dullerud, On the Balanced Truncation of LTV Systems，IEEE TAC2006](https://farhood.aoe.vt.edu/IEEETAC_LTVred.pdf) | 作者托管原论文摘要、引言、问题定义 | 稳定离散线性时变系统，时变状态维数，广义Gramians与输入—输出误差界 | “同时看可控性与可观测性再压缩内部状态”是成熟数学路线。其稳定性、模型类别、Gramian与误差界假设不能直接搬给输入相关的非线性DiT。 |
| [Son等，Online balanced truncation for linear time-varying systems，2019](https://sites.uclouvain.be/absil/2019-01/revisedCODIT19_0360_MS.pdf) | 作者托管正文首页及问题定义 | 有限时间区间LTV系统；先算两个Gramians与投影，再在稀疏时间网格存子空间并插值，减少在线重复求解 | “跨状态缓存低维子空间”也已有方法论来源。深度离散且跨step输入依赖的H3需要自己的误差控制与刷新准则；不能宣称一般在线平衡降阶新颖。 |

### CachedContext 的证据缺口

本轮精确检索 CachedContext 以及“cached context + diffusion/joint attention/text tokens”，没有确认该名称对应的 diffusion 研究原文。返回主要是同名API和一般cache文档。**因此没有把它写成一篇已核实论文，也没有断言它不存在。** 若后续取得确切URL，应补查其缓存对象究竟是固定encoder输出、每层动态C、每层K/V还是attention写回；这些对象的可缓存条件不同。

[Diffusers官方缓存文档](https://huggingface.co/docs/diffusers/main/en/optimization/cache)区分通用层输出缓存与Text KV Cache，并说明目前后者针对NucleusMoE image hooks。文档不能证明H3中每层动态条件可直接复用。固定的初始编码不是每层条件hidden state固定的证据。

## 2. 层间中继核是什么：本补遗的线性化推导

固定一次去噪调用、prompt和当前基线轨迹，令 \(c_\ell\) 为条件状态的微扰，\(u_\ell=[a_\ell;v_\ell]\) 为音画状态微扰。用真实block Jacobian分块写为

\[
c_{\ell+1}=A_\ell c_\ell+B_\ell u_\ell,\qquad
u_{\ell+1}=D_\ell u_\ell+E_\ell c_\ell.
\]

这里 \(A_\ell,B_\ell,D_\ell,E_\ell\) 都包括该block内实际归一化、注意力、FFN、门控和残差的导数；仅把attention map当矩阵会漏项。

定义 \(\Phi(\ell,j+1)=A_{\ell-1}\cdots A_{j+1}\)，空乘积为单位阵。消去条件状态得到

\[
u_{\ell+1}
=D_\ell u_\ell
+E_\ell\Phi(\ell,0)c_0
+\sum_{j<\ell} E_\ell\Phi(\ell,j+1)B_j u_j.
\]

因此 \(C\) 可以在代数上消去，但代价是出现**沿深度的记忆核**。把它删成无记忆的当前层映射通常不会等价。令 \(B_j=[B_j^A,B_j^V]\)、\(E_\ell=[E_\ell^A;E_\ell^V]\)，两条目标通道是

\[
K_{\ell j}^{A\to C\to V}
=E_\ell^V\Phi(\ell,j+1)B_j^A,\qquad
K_{\ell j}^{V\to C\to A}
=E_\ell^A\Phi(\ell,j+1)B_j^V.
\]

这只是给定线性化的代数分解，不是H3已经具有低秩核的实测结论。若同一prompt下仅扰动生成音画而初始条件保持固定，则 \(c_0=0\)。下一去噪调用重置C，不会消除该次forward中的深度记忆；先前信息还可通过已经写回的音画latents进入下一调用。

## 3. 可以区别于普通缓存的具体压缩对象

候选对象是低维条件中继状态 \(\xi_\ell\)，使

\[
\widehat c_\ell\approx T_\ell\xi_\ell,\qquad
\xi_{\ell+1}=\widehat A_\ell\xi_\ell+\widehat B_\ell u_\ell,\qquad
\widehat m_\ell=\widehat E_\ell\xi_\ell.
\]

拟合重点应是两条中继通道及必要的文字条件响应，而非单独最小化 \(\|c_\ell-\widehat c_\ell\|\)。一个高能量C方向若几乎不被下游读出，可以很不重要；一个能量很小但承担音视频事件对齐的方向可能必须保留。LTV balanced reduction提供此目标的数学先例。

但“在C上做PCA/SVD”不是这一目标的等价替代；只看下游敏感度也可能保留实际上无法由音画输入激发的方向。应同时度量从A/V注入的可达性与对A/V目标的可观测性。离线或少量在线JVP/VJP可以估计有限窗口的输入—输出作用，不必显式形成整个Jacobian；是否足够便宜仍是未验证的实现问题。

## 4. 三个必要的区分实验

1. **同层即时分数 versus 跨层中继响应。** 以FlashOmni方向分数、DiTFastAttnV2局部输出误差为基线，检验哪些块/方向的排序发生改变，以及改变是否改善真实音视频功能。若排序与结果几乎不变，复杂中继建模没有显示额外价值。
2. **冻结P的路径 versus full Jacobian。** 对音频或视频做小幅正负扰动，分别通过冻结attention概率的局部替换模型和原模型传播。两者差异测量路由变化的作用；若dP项主导，就不能仅压缩V通道传递。
3. **保留响应 versus拟合hidden state。** 在相同状态维数、相同预算下比较C-PCA、缓存C、低秩输入—输出中继。分别报告A→C→V、V→C→A、文字条件响应与最终音视频同步。要将中继投影、状态更新、刷新与调度成本全部计入。

此外必须在闭环下复测：\(u_\ell\)不是自由外生输入，它会受前层C回写影响。分块消元是精确线性代数，但单独近似某条开环核并不自动保证整个音画—条件反馈系统稳定。有限扰动还会改变attention概率、门控与激活区间，因此需要小扰动校验与实际rollout两级评价。

## 5. 可写入研究机会谱的措辞

可写：

> 将每次去噪调用内的动态条件token视为沿深度运行的中继状态，测量音画经其传播的输入—输出通道，并探索保留双向条件响应的低维实现。已有工作研究了双向多模态缓存保护、跨stream归因与一般时变系统降阶；尚需证明H3中的中继核有可利用的低维结构，以及其选择和刷新成本低于节省的计算。

不宜写：

> 首次发现条件token中继；首次考虑跨模态双向依赖；首次按输入—输出压缩状态；删除条件流可天然等价；固定prompt可以安全缓存各层条件状态。
