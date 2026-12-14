# 从这里已经能够推导哪些研究机会？（G00–G09）

> 2026-12-15续接：[整模型24项机会谱](08_FULL_STRUCTURE_RESEARCH_SPECTRUM.md)、[最新机制文献审计](08C_LITERATURE_AUDIT.md)、[本轮优先级](08E_RESEARCH_PRIORITY_AND_DISCRIMINATING_TESTS.md)。下文保留原阶段的编号、来源和结论；新材料逐项指出覆盖与修正。

2026-12-11 · 独立研究分支 research/wan-learning-tree。这里保留由机制学习产生的研究问题及各自的文献查证，而不是现行 FFNDS 的任务单。前置学习：[输入与条件](01_INPUT_BRANCHES.md)、[Flow Matching 与采样](02_FLOW_MATCHING_AND_SAMPLING.md)。符号：N=31668，d=5120，m=13824，L=512，视频时空位置 p=(tau,i,j)，去噪步 k，专家 e，层 ell。以下 MAC/容量为静态计算，实数恒等式与原生 BF16/FP32 等价分开。

## 本轮收口

当前排序以 [研究机会优先队列（2026-12-12）](RESEARCH_PRIORITY_QUEUE.md) 为准；逐篇文献的信息读取点、干预点、机制、效果与竞争边界以 [机制位点—文献—效果矩阵](MECHANISM_LITERATURE_MATRIX.md) 为准。[2026-12-11 清查](LITERATURE_AUDIT_20261211.md) 保留历史口径。以下保留历史推导和原始研究编号。R10 的整网计算覆盖、独立FP64复算与主线恢复点见 [阶段回顾](MECHANISM_REVIEW.md)。

## 共同根与研究枝之间的关系

本表应与 [信息依赖分解](03_INFORMATION_DEPENDENCY.md) 连读。R01/R02 由固定条件推出；R03 由提前可知调度推出；R04 由动态状态差分推出；R05/R06 是压缩表示与观测预算的延伸；R07/R08 通过生成动力学和后缀响应返回 R04；R09 是条件变化反事实。新 R10 由 R01、R03、R04 的组合产生，见共同根第4节（Patch–LN–AdaLN–QKV 精确紧凑投影）。原文献枝保留原有编号及证据范围。

## 0. 源码事实与生命周期

- [官方 Wan2.2 I2V generate](https://github.com/Wan-Video/Wan2.2/blob/main/wan/image2video.py)：采样16通道噪声、首帧加零视频 VAE encode、mask 重排、UMT5 正负文本均发生于去噪循环前。y=[mask,z_I] 与 context 在循环内复用。A14B 的 I2V 使用 concat；其他变体（如 TI2V-5B）有不同的条件路径。
- [官方 Wan2.2 model.py](https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/model.py)：forward 再 concat、Conv3D patch、时间MLP和text embedding；WanCrossAttention 从 context 投影K/V，从当前视频状态投影Q。
- 本轮重新通过 GitHub 读取固定 LightX2V@ed146db64d0b6130c669285fc1aa0b280a6a4823 的 [pre_infer.py L94–220](https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/networks/wan/infer/pre_infer.py#L94-L220)、[transformer_infer.py infer_cross_attn](https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/networks/wan/infer/transformer_infer.py#L306-L365)、[step_distill scheduler](https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/schedulers/wan/step_distill/scheduler.py)。
- 固定源码每次 pre_infer 计算 text embedding，每次 infer_cross_attn 显式计算 K/V；RoPE cos_sin 已按 grid_sizes 缓存；时间 MLP 直接处理 t.flatten()，没有官方 model.py 中无条件把标量 timestep 展开为 seq_len 的步骤。 [scheduler.step_pre](https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/schedulers/wan/scheduler.py#L353-L357) 默认构造标量，特定 conditioned-prefix 路径构造 per-token t。FFNDS 冻结运行的所有适配器、具体 t.shape、cache hooks 和 profile 仍需结合实际运行核验；不能将官方未优化路径的机会全部算给 FFNDS。
- 研究对象的可复用键至少包含模型/权重和 LoRA 身份、专家、层、条件、序列布局、dtype/量化路径；时间表及位置变化按对应算子决定失效。固定值缓存是工程等价问题，动态值缓存是近似建模问题。

## R01 静态条件分解：图像与 Mask

### R01a — 固定首帧 VAE latent 和文本编码的生命周期
I2V 条件 y=(M,z_I)，固定输入图、预处理、尺寸和 VAE 后跨步不变。UMT5(s) 也固定。官方 Wan 已在采样循环前构造这些对象；新增机会是跨请求/多 seed 复用、减少传输、复用明确相同的输入资产，而非重复宣称跨步编码加速。若更换视频规格、模型或图像预处理，则缓存键改变。文献/实现：[官方 I2V](https://github.com/Wan-Video/Wan2.2/blob/main/wan/image2video.py)、[FLUX precomputations 工程案例](https://a-r-r-o-w.github.io/blog/3_blossom/00002_productionizing_diffusion-2/index.html)。状态：已存在基础优化；跨请求收益待 profile。

### R01b — Patch 静态投影分解
令 X_k、M、Z_I 分别为按 patch 展平的 N×64、N×16、N×64 矩阵，R_k=X_k W_x^T+M W_m^T+Z_I W_I^T+1 b^T。固定专家下 S_I=M W_m^T+Z_I W_I^T+1 b^T 不变。单次复用可省 N*d*80=12.971 G MAC，缓存 N*d*2=309.26 MiB BF16/专家。四步 HHLL 两个命中合计25.94 G MAC，为全四步 FFN 主MAC约0.0036%；静态投影拆分可能增大内存流量及舍入差。研究问题：通过融合、分块、分时生命周期复用避免物化巨型 S_I；向较大模块迁移仿射依赖分解。
文献查询：[Wan patch](https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/model.py)、[FLUX precomputations](https://a-r-r-o-w.github.io/blog/3_blossom/00002_productionizing_diffusion-2/index.html)。搜索词 diffusion transformer static condition patch embedding / affine split / precomputation。此次未找到以该 Wan patch 拆分为主要贡献的直接论文，不能据此判断创新性。优先级：低成本工程分支；抽象迁移价值较高。

### R01c — Mask 的低秩、广播表示（从 R01b 继续推导）
单首帧、无额外条件时，官方 mask 的4个通道在潜时间 tau=0 全1，后续全0。因此 patch 后 M=m 1_16^T，其中 m_p=1[tau(p)=0]，M rank=1。M W_m^T=m( W_m 1_16)^T：整个 mask 贡献只需一个 d 维向量及位置指示，不需要 N×16 稠密投影。该分解可省去 mask 部分原始 dense 的约2.594 G MAC/次，和 R01b 不能重复计入。VAE 的后续条件 latent 并不因此为零。生成任意 mask 时改用其独立模式数/实际 rank。文献：官方 I2V mask 代码是直接依据；FLUX 条件预计算是邻接工程思路。尚未找到直接 Wan mask rank-1 专项论文。验证：合成 mask 检验实数等价、原生数值顺序、性能及容量。

## R02 文本状态与 Cross-Attention

### R02a — 文本特征投影、K/V 的精确缓存
text MLP C'=g_e(C) 依赖专家、文本与固定参数，不依赖 x_k；K_{e,ell}=norm_k(C' W_K^T+b_K)，V_{e,ell}=C' W_V^T+b_V。每层固定 K/V，当前 Q 动态。L=512 时40层K/V需400MiB BF16/专家；一次命中省约1.074T MAC，另有 text MLP 投影可复用。固定 LightX2V 上游路径明确每次计算这两类投影；还需核验实际部署包装层。显式 CFG 下正负文本分开缓存；HHLL 专家切换时更换键/分时槽。
直接实现：[Diffusers TextKVCache API](https://huggingface.co/docs/diffusers/main/api/cache)、[缓存实现说明](https://huggingface.co/docs/diffusers/main/optimization/cache)（当前文档说明只接 NucleusMoE 图像模型 block，不能当成 Wan 已支持）。[LightDiffusion-Next 实现报告](https://aatricks.github.io/LightDiffusion-Next/implemented-optimizations-report/) 有固定 context K/V 缓存；为工程例，不是 Wan 测速。
结论：直接成熟机制，适合做中性工程控制；论文贡献应寻找更大的动态 Q/输出结构。

### R02b — 固定 K,V 的动态 Query 非线性增量（新的推导）
单 head：q∈R^dh，K,V∈R^(L×dh)，a=softmax(Kq/sqrt(dh))，A(q)=V^T a。对 q 的精确导数 J_A=V^T(diag(a)-aa^T)K/sqrt(dh)。若 q'=q+delta_q，精确重加权为 a'_i=a_i exp((K delta_q)_i/sqrt(dh))/sum_j a_j exp((K delta_q)_j/sqrt(dh))。可用低秩 JVP/割线、少量当前查询及逐位置锚点估计 A(q')-A(q)，但全量重加权仍须处理 L 个 logit；存每位置、每头、每文本位置的 BF16 attention 权重约1.208 GiB/层、约48.3 GiB/专家，不应直接采用。可利用固定文本子空间或共享变化方向，显式研究误差和带宽。
近邻文献：[TGATE](https://arxiv.org/abs/2404.02747) 观察图像 diffusion cross-attn 输出后期趋稳，做阶段 gating；[PAB ICLR 2025](https://arxiv.org/abs/2408.12588) 按注意力类型广播历史输出；[Chipmunk](https://arxiv.org/abs/2506.03275) 利用 attention/MLP 跨步变化集中性及列稀疏 kernel；[TaylorSeer ICCV 2025](https://arxiv.org/abs/2503.06923) 从历史高阶差分外推。
它们支持研究输出稳定、增量与预测；本次摘要级核查未确认是否已覆盖具体固定 K/V 的 query-response 割线+实时探针构造。研究机会：在 HHLL 各专家仅两个调用的约束下，比较直接输出缓存、当前输入驱动 JVP、少量在线观测与密集 cross-attn；建立同成本对照。状态：数学推导，待专门文献深查与原生实验。

## R03 时间条件、RoPE 与结构化广播

### R03a — 按唯一 timestep 计算，按位置广播
时间 MLP 和 time projection 是逐位置共享函数 E(t_p)。令 U={不同的 t_p}，先对每个 u∈U 求 E(u)，通过 index/broadcast 在 p 上读取。标量 timestep 情形 |U|=1；二值 mask 条件可为最多2。官方 Wan2.2 model.py 在 t.dim()==1 时 expand 到 seq_len 再做 embedding；按 N=31668,d=5120,freq_dim=256，三次线性原理论 5.853T MAC/前向，对一个唯一 t 的理论计算0.185G MAC；显式 FP32 e0 约3.624GiB、e约0.604GiB。真实收益受 PyTorch/编译器、具体形状、融合及 allocator 影响，不是已测结果。固定 LightX2V 上游已直接以 t.flatten() 处理，并对单个 timestep 的 embed0 squeeze；因此不将上述官方重复计算估为 FFNDS 新收益。如果逐 token t 仅两种值，仍可检查是否重复计算。
邻接实现：[Wan official model](https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/model.py)、[Wan S2V zero timestep 分组实现](https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/s2v/model_s2v.py)、[FLUX precomputation](https://a-r-r-o-w.github.io/blog/3_blossom/00002_productionizing_diffusion-2/index.html)。状态：已有源码级机会/已有优化对照；优先看适用版本。固定全步时间表还可预先准备各专家 time/head/modulation 向量；对动态状态仍需施加 scale、shift、gate。

### R03b — 固定三维坐标上的 RoPE
固定坐标 p 下 R_p 为固定旋转，R_p q 与 R_p k 仍随当前 q/k 改变；可缓存的是频率、cos/sin 和位置布局。固定 LightX2V pre_infer 已按 grid_sizes 缓存 cos_sin；不重复列为尚未实现的加速。若 token 合并/动态分辨率更改网格，需重建坐标语义。相关：[DLFR-Gen ICCV 2025](https://mlanthology.org/iccv/2025/yuan2025iccv-dlfrgen/) 的 DyRoPE 和动态帧率，说明表示变化会影响位置编码。
研究机会：R05 动态域与 R03 坐标保持的联合设计；避免将 RoPE 预计算与动态 Q/K 旋转混为一谈。

### R03c — 时间调制作为提前可见的预测信号
u_k=(1+s_k)⊙LN(r_k)+b_k。精确差分 delta_u=(1+s_{k+1})⊙delta_n+delta_s⊙n_k+delta_b。用旧 n、当前便宜统计和确定时间变化构造 FFN 输入差分预测；局部 gate 不是整网敏感度。文献：[TeaCache CVPR 2025](https://arxiv.org/abs/2411.19108) 用 timestep-modulated input change 预测输出差异并调整缓存（作者报告 Open-Sora-Plan up to4.41×，VBench -0.07%）；[Learning-to-Cache NeurIPS 2024](https://proceedings.nips.cc/paper_files/paper/2024/hash/f0b1515be276f6ba82b4f2b25e50bef0-Abstract-Conference.html) 学习 timestep-variant layer router；[LightX2V Feature Caching](https://github.com/ModelTC/LightX2V/blob/main/docs/EN/source/method_tutorials/cache_source.md) 现有 TeaCache、TaylorSeer、AdaCache。机会：将时间变化与输入变化拆开建模，对比只看 timestep、只看输入与联合预测；连接 FFNDS F01/D01。

## R04 动态 latent 的差分与低维子空间

同一专家 delta_R=delta_X W_x^T。由于每个动态 patch 仅64维，矩阵 rank(delta_R)≤64，所有行变化位于 W_x 的至多64维固定像空间（在实数、无额外输入变化条件下）。整个 I2V patch R 的 rank≤145（含bias；单首帧 rank-1 mask 时≤130）。静态条件消除不是只让每行数值变小，而是给出了初始变化的严格低维子空间。不同专家 W_x 不同；经过 norm、attention、GELU、残差后不保证仍在这个子空间。直接计算 delta_X W_x^T 与原 dense 动态 GEMM 同形状；需要延迟展开、组合线性算子或真正结构化的近似来换取收益。
文献：[Chipmunk](https://arxiv.org/abs/2506.03275) 报告两模型 5–25% activation entries 解释70–90%变化并用列稀疏增量，HunyuanVideo/FLUX up to2.16×/1.41×；[TaylorSeer](https://arxiv.org/abs/2503.06923) 多步预测；[SenCache](https://arxiv.org/abs/2602.24208) latent 与 time 扰动敏感度；[FFNDS 原复现](../../reports/20261117/ffnds_strict_reproduction/README.md) 与[逐位置锚点联合读出](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/outputs/FFNDS_anchor_scale24/保留锚点方法总结.md)。
问题：初始差分像空间经过每层的何种映射发生旋转/扩张？可否分离可精确预知的驱动与必须在线观察的新方向？以同专家真实 delta_R、逐层跨步差与方向作用为证据，而不是根据输入低秩直接宣称全网低秩。连接 R02b/R03c/R08。

## R05 计算域与 VAE 表示

FFN 与所有逐行投影 MAC∝N，全量 Self-Attn 的 QK/AV MAC∝N²；按比例 rho 缩减 token 时，相应理论系数 rho、rho²（其他开销需计入）。三类分支：
- R05a 表示层重新设计：[LTX-Video](https://arxiv.org/abs/2501.00103) 联合 VAE/DiT 设计，将 patchify 前置到 VAE；[GRACE 2026-10-07](https://arxiv.org/abs/2610.10524) 保留基底、学习残差 latent 与 DiT 特征对齐，并适配 DiT/非对称去噪，作者报告 Wan2.1-I2V-14B 8× token reduction、11.1× latency，480×832×81；不与四步 FFNDS 直接比较。
- R05b 动态时空 token：[ADAPTOR CVPRW 2025](https://openaccess.thecvf.com/content/CVPR2025W/EDGE/html/Peruzzo_ADAPTOR_Adaptive_Token_Reduction_for_Video_Diffusion_Transformers_CVPRW_2025_paper.html) 从时空信息密度出发做 adaptive token reduction；[DLFR-Gen ICCV 2025](https://mlanthology.org/iccv/2025/yuan2025iccv-dlfrgen/) 早期内容预览后动态合并 latent frames、适配 RoPE，作者报告 up to3×。两者初步看是直接邻接，需进一步读取方法/数据和算子调用边界。
- R05c 可逆展开/层内虚拟 token：设压缩映射 P 与恢复 U，研究 F(X)≈U F_c(PX)，结合 FFNDS 逐位置锚点保留高频差模。压缩误差、恢复成本、位置信息和输入分布适配为决定性条件。R05a/b/c 分开比较训练需求与真实端到端时延。
该方向值得独立追踪，即使不限定 FFN。

## R06 条件敏感度与预算

相同首帧、文本中的运动条件对各空间位置的影响不同。可以用当前 x、首帧、时间、上游 attention 估计区域/方向需要精确更新的程度。固定首帧不等于未来视频区域静止；attention 权重、变化幅值和实际因果功能需区分。
文献：[AdaCache](https://arxiv.org/abs/2411.02397) 按视频生成动态安排缓存并利用 motion regularization；[ProfilingDiT](https://arxiv.org/abs/2504.03140) 前景/背景偏好层及不同阶段缓存，报告 Wan2.1 2.01×；[SenCache](https://arxiv.org/abs/2602.24208) 按样本输出敏感度；[MotionCache 2026](https://arxiv.org/abs/2605.01725) 自回归视频 token 级运动敏感缓存（任务与非自回归 Wan 不同）。
连接 [FFNDS 当前图谱](../EXPERIMENT_FINDINGS_ATLAS.md) 的64/128点、轮换布局及成片反例。研究机会：相同真实 FFN 探针预算，比较区域/方向敏感观测与固定全局观测，在线只使用已可见信息。需要同时验收运动、边缘、纹理及墙钟。

## R07–R09 从生成动力学继续发散

- R07：时间步长与计算预算。HHLL 固定时间表 h=[.0625,.104166687,.208333313,.625]。末步直接 flow-error 更新系数为首步10倍、Step1约6倍；优先保持蒸馏时间表，调整同预算计算精度/观测。后缀传播 A_k=I-h_k J_v 会改变终局权重。已有 [UB1 历史记录](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/docs/28_固定步间计算预算对照.md)。文献：[Align Your Steps](https://arxiv.org/abs/2404.14507) 优化采样坐标以匹配 solver/model/data，而非固定轨迹内 FFN 预算；[DMD2](https://arxiv.org/abs/2405.14867) few-step 训练适配；[L2C](https://proceedings.nips.cc/paper_files/paper/2024/hash/f0b1515be276f6ba82b4f2b25e50bef0-Abstract-Conference.html) 按层和时间选择缓存。问题：在固定 D4 上以可见预测的后缀敏感度分配 FFN 预算，随后再研究联动 solver。
- R08：轨迹感知近似、方向校正。[SenCache](https://arxiv.org/abs/2602.24208)、[TaylorSeer](https://arxiv.org/abs/2503.06923)、[AlignCache 2026-10-12](https://arxiv.org/abs/2610.16545)（预印本；其摘要描述 phase-aware threshold、CFG 输出反事实误差在线反馈和方向/幅值门控外推）。AlignCache 与我们的 P/N、有符号交叉项、在线观测是新的直接邻接；它的反事实测量口径主要是 CFG 输出，而 FFNDS 冻结 D4 禁用显式 CFG，且采用 FFN 内部逐位置读出。需全文核对是否能迁移其反馈控制和分阶段预算，不能从摘要宣布创新。精确实数分解、局部线性化见[第二讲](02_FLOW_MATCHING_AND_SAMPLING.md)。
- R09：条件引导共享/差模。v_cfg=v_null+w(v_cond-v_null)，两分支的误差也线性组合。文献：[CFG](https://arxiv.org/abs/2207.12598)、[FasterCache ICLR 2025](https://arxiv.org/abs/2410.19355) 动态特征与 CFG Cache（作者报告 Vchitect-2.0 1.67×）、[AlignCache](https://arxiv.org/abs/2610.16545)、[DMD2](https://arxiv.org/abs/2405.14867)。冻结D4仅一个条件前向，优先在显式CFG的O模型中研究；亦可研究条件敏感结构与蒸馏后的迁移。

## 研究树维护方式

从每一讲的计算节点自然生长研究分支：根节点 → 对象和类型 → 恒等式或观察 → 机会 → 独立定向文献查询（记录词与原论文/实现、机制、数字的口径）→ 已覆盖/待区分的问题 → 可检验预测。本文是已完成的首次定向查证，不是系统综述、GPU实测、部署更新或新颖性结论。文献以公开摘要/官方说明和源码为主，后续按分支深读，不提前阻塞主线学习。

