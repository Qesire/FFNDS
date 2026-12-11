# 信息依赖分解：贯穿机制解析的数学方法（承接 G00–G03，进入 G11–G21）

日期：2026-12-11。主线仍由真实计算流程决定；此文给出贯穿各节点的共同分析方法。当前暂停，最新[阶段回顾](MECHANISM_REVIEW.md)、[文献清查](LITERATURE_AUDIT_20261211.md)、[研究队列](RESEARCH_PRIORITY_QUEUE.md)负责学习恢复位置、证据及研究取舍。保留 [01 输入](01_INPUT_BRANCHES.md)、[02 动力学](02_FLOW_MATCHING_AND_SAMPLING.md)、[R01–R09 历史机会与文献](RESEARCH_OPPORTUNITIES.md)，使后续每个算子的探索从真实依赖关系生长。仅维护独立分支，不改变部署、main 或实验授权。

## 1. 信息源、直接依赖、传递依赖和生命周期

一次 DiT 调用 v=F_{theta_e}(X_k,C,I,M,t_k,P)。X_k 是生成状态，C 是文本，I、M 是 I2V 图像和 mask，t_k 是去噪时间，P 是三维坐标，theta_e 是专家参数。精确缓存还取决于 dtype/量化、布局、参数版本及数值实现。时间表提前已知的结论以固定调度为条件。
- 模型级固定：参数、位置编码生成规则；专家 e 切换会改变权重。
- 任务级固定：文本、图像条件、mask、网格；预处理和权重身份属于缓存键。
- 调度级已知：t_k、h_k、专家顺序、各层时间调制；已知不等于恒定。
- 在线动态：X_k、各层 residual 及随其变化的中间量。
- 历史已观测：真实过去的输入/响应/探针/缓存；其有效域由专家、层、位置、数值路径决定。候选有缓存时也是带状态系统。

计算图对每个节点 f_j 区分直接父节点和由上游传来的根信息依赖；固定 C 不意味着包含 C 的 residual 或 attention 输出恒定。X_k 还间接受此前条件、时间和参数影响；对 x、t 分别做反事实控制是局部函数诊断，可能产生离轨输入，不直接代表真实生成的独立因果效应。

## 2. 可统一生成研究机会的数学结构

(1) 加法可分：F(x,c)=A(x)+B(c)。缓存 B(c)，例如 patch 静态项。
(2) 条件专门化：F(x,c)=A_c(x)，固定 c 时编译/折叠条件算子 A_c，而非仅存旧输出。线性例 W diag(c)x，可预构造 W_c。若每步 c 改变，需计入折叠成本、存储和复用次数。
(3) 有限变化与交互：锚点 (x0,c0)，Delta_x=F(x1,c0)-F(x0,c0)，Delta_c=F(x0,c1)-F(x0,c0)，Delta_xc=F(x1,c1)-F(x1,c0)-F(x0,c1)+F(x0,c0)。F11=F00+Delta_x+Delta_c+Delta_xc 精确。相加可分时混合项为零。光滑时混合项是混合偏导沿矩形的双重积分；一般 QDQ、非光滑函数使用有限差分，不以导数替代原生。
(4) 局部因果图：上游变化通过当前算子的映射及交互变成下游变化。直接观测的中间量与未来/完整 Dense oracle 分开；只有 cheaper equivalent 或近似路径真正减少原计算才产生加速。
(5) 压缩：若全部可实现输入在固定低维像空间，则将展开后的算子复合回紧凑坐标。若只是经验谱集中，则按误差方向、成本和终端传播设计近似。区分 token 数减少与特征坐标维数减少。
统一执行目标：在保真约束下最小化准备+在线算子+cache读写+通信及调度成本；数据和参数身份改变时重新评估。

文献共同根（本轮定向查询）：
- Jones/Gomard/Sestoft, Partial Evaluation and Automatic Program Generation (1993), https://raspi.itu.dk/people/sestoft/pebook/pebook.html ：静态输入绑定时间与 residual program。R01/R02/R03/R10 的精确计算分解对应这条经典思路。
- Acar et al., An Experimental Analysis of Self-Adjusting Computation (PLDI 2006; DOI 10.1145/1133255.1133993; TOPLAS 2009 DOI 10.1145/1596527.1596530)：依赖图和 memoization 联合，更新受变化影响的节点、复用其余计算。迁移到稠密 DiT 要寻找张量内部的更新粒度；依赖图本身并不保证稀疏计算。
- [TeaCache](https://arxiv.org/abs/2411.19108)（CVPR 2025）用 timestep embedding 或调制输入估计模型输出差异、选择刷新；R03/R04 的动态信号耦合。
- [Chipmunk](https://arxiv.org/abs/2506.03275) 动态列稀疏增量及可执行 kernel；R04/R08 对应由变化量转化为计算域。
- R02/R05/R06/R07/R09 的既有具体文献见 [RESEARCH_OPPORTUNITIES](RESEARCH_OPPORTUNITIES.md)。初查以公开摘要、项目及源码为主，未完成系统新颖性核查。

## 3. 继续主线：真实 Wan Block（固定 LightX2V@ed146db）

[官方 Wan2.2 model.py](https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/model.py#L88-L244) 的 norm1/norm2 为无可学习仿射 LayerNorm，norm3 在配置启用时有仿射；Self-Attention Q/K/V 为线性层，Q/K 随后 RMSNorm 和 RoPE。[固定 LightX2V infer_block/pre_process/self-attn/cross-attn/FFN/post_process](https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/networks/wan/infer/transformer_infer.py#L175-L445) 已本轮读取。下面用连续实数、标准非量化结构，实际 smooth/量化/精度分支另验。

固定专家 e、层 ell：
n1=LN1(r); u1=(1+s_sa(t))⊙n1+b_sa(t)
y_sa=SA(u1;P); r1=r+g_sa(t)⊙y_sa
n3=LN3(r1); y_ca=CA(n3;K(C),V(C)); r2=r1+y_ca
n2=LN2(r2); u2=(1+s_ffn(t))⊙n2+b_ffn(t)
y_ffn=W2 GELU(W1 u2+b1)+b2; r3=r2+g_ffn(t)⊙y_ffn
六组时间调制来自共享 time projection 与 layer-specific modulation 参数，提前已知；每层 residual 随输入而变。当前冻结 I2V A14B use_image_encoder=false，无独立 CLIP attention 路径。文本直接在 cross-attn 注入，之后通过 residual 继承；图像条件直接进入 patch，随后随 residual 传播。
固定专家连续两步 delta_u=(1+s1)⊙delta_n+delta_s⊙n0+delta_b。相对旧状态展开也可写 (1+s0)⊙delta_n+delta_s⊙n0+delta_b+delta_s⊙delta_n，最后一项是显式交互。gate 写入 delta(g⊙y)=g1⊙delta_y+delta_g⊙y0。由已知时间产生的部分与依赖当前特征的部分可分；非线性响应仍需要进一步建模。
FFN 本身固定函数 F(u)，时间/图像/文本通过 u 进入；gate 在外部。既有逐位置锚点 y0、u0、选中隐通道和在线64探针是在固定 F 下估计 delta_F，并非仅根据 t 预测。连接 [锚点原文](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/outputs/FFNDS_anchor_scale24/保留锚点方法总结.md)。

## 4. R04→R10：由输入结构推导跨算子的精确窄化（新机会）

用列向量，d=5120，N=31668。A14B I2V 每个 patch 动态 x_p∈R^64，条件 z_I,p∈R^64，mask 在同一空间 patch 的16个值全相同（单首帧固定条件）m_p∈{0,1}。定义紧凑坐标 xi_p=[x_p;z_I,p;m_p;1]∈R^130，B=[W_x,W_I,W_M 1_16,b]∈R^(d×130)，r_p=B xi_p。一般任意 mask 用145维（含 bias），T2V 用65维。此 rank 上界是逐行表示/特征子空间，所有 token 仍各有自己的坐标。

令 H=I-11^T/d 是中心化投影，G=B^T H B/d（PSD）。无仿射 LN:
s_p=sqrt(xi_p^T G xi_p+eps)，LN(r_p)=H B xi_p/s_p。
这一构造把均值/方差转化为紧凑坐标上的线性/二次型。只改变 X 时，条件进入交叉项 2*x^T G_xc c 以及静态二次项，准确描述静态条件如何调制动态输入。LayerNorm 不是分解终点：中心化是线性变换，归一化是逐位置标量，故矩阵 feature rank 仍≤130。固定 t 共享通道调制时 rank(u)≤131；有多个时间类时按类分别处理。
AdaLN: D_t=diag(1+s_sa(t)), b_t=b_sa(t)。任一 Self-Attn 的 pre-Q/K/V 投影 L∈{Q,K,V}：
l_p=W_L [D_t H B xi_p/s_p+b_t]+b_L
    = (W_L D_t H B) xi_p/s_p + (W_L b_t+b_L).
固定专家、t 时提前构造 Wtilde_L=W_L D_t H B∈R^(d×130) 和 btilde_L，在线在紧凑坐标上完成投影。保留后续 Q/K RMSNorm、RoPE、attention；原 r=B xi 仍须供 residual bypass 使用。本式不要求缓存庞大 N×d 的静态投影，也不减少 token 数。不推广至后续满秩层；需追踪实际子空间结构。
计数（N=31668,d=5120,130维；一次 block0 QKV，忽略 bias、标量等）：
- 原 dense QKV 3Nd²=2,490,472,857,600 MAC。
- 窄 QKV 3Nd*130=63,234,662,400 MAC；投影主MAC约39.38倍缩小。
- 每组 t 的权重折叠 3d²*130=10,223,616,000 MAC；另对 b_t 约3d² MAC，Gram 形成 d*130²=86,528,000 MAC，在线二次型约N*130²=535,189,200 MAC。仅三份折叠 BF16 投影约3.81 MiB/时间类，不含 bias/Gram/原权重。多时间类成本及预计算周期分开。
- 原 patch 残差、Q/K RMSNorm、RoPE、attention QK/AV、O 以及后39层都保留；本地 MAC 比例不是整片速度。原生先 materialize patch 再 cast/norm/QKV，折叠改变舍入；尤其 fake QDQ、packed quant、平滑分支不能直接交换。先用 dense BF16 原生 block0 对比，审计数值与墙钟，再判断可部署性。
- 阶段收口独立复算见 [阶段回顾及可复现 NumPy 代码](MECHANISM_REVIEW.md)：FP64 max abs 4.4408920985e-15，relative L2 4.1185682954e-16。只验证代数实现，未测试真实权重/GPU。40层full-SA主要MAC估计797.039T/前向，block0 QKV原覆盖约0.3125%，计折叠/Gram后理论减量约0.303%；局部39.38×非整网加速。
初步文献检索词：diffusion transformer first block patch embedding layer normalization QKV weight folding；transformer linear layer composition low rank input projection folding；partial evaluation static dynamic inputs。检索定位经典 partial evaluation 与已有缓存/增量机制；尚未查到直接覆盖此特定 Wan block0 紧凑二次型+条件折叠的工作，仍需进一步全文/实现检索，不认定新颖性。R10 是从 R01/R03/R04 联合推导的子枝，而非外加主题。

## 5. 跨步与跨层统一关系（从 G08 回到 G03）

同专家时在实数 Euler 下，X_{k+1}-X_k=-h_k patch(v_k)，因此 delta_r0=-h_k W_x patch(v_k)，静态条件项抵消。当前 flow 在 head 后产生，是下一次调用前可知量；以往误差/历史状态由实际 scheduler 传入。若切专家，r1-r0=B1 delta_xi+(B1-B0)xi0，需识别参数切换项；不能直接把两个专家当相同算子。
各层 delta_r 由上一层残差差、门控 Self-Attention 差、Cross-Attention 差和门控 FFN 差组成。入口的低维坐标经过非线性与 token 交互可生成新的方向。对各层输入的实际差分谱、各来源的 finite intervention 及混合项进行区分；后续可问哪些方向能够以已有算子基表达，哪些需要新的在线观测。固定时间表 h_k 与后缀 Jacobian 决定误差传播，而非只看局部 L2。见 [第二讲 P/N](02_FLOW_MATCHING_AND_SAMPLING.md)。

## 6. 重新建立 R01–R10 之间的依赖

根：不同信息来源与其绑定时间
- 固定任务信息：R01 静态条件分解→R02 固定文本 K/V；进一步研究条件固定的 CA 映射。
- 预知调度/坐标：R03 时间与空间条件专门化→R07 同调度预算；R03+R04→R10 首层精确紧凑投影。
- 动态信息：R04 输入差分/子空间→R05 表示域压缩（需要进一步假设/证据）→R06 敏感区域/方向预算→R08 闭环误差校正。R08 通过 scheduler 的新状态返回 R04，形成时间上的闭环，而非将论文作为直接继承关系。
- 条件改变的反事实分支：R09 CFG 差模与 R02 固定 context；冻结 D4 无显式 CFG，R09 适用于相应原模型。
- R06/R07/R08 的联合目标由可见信息和后缀响应确定计算预算，R02/R03/R04 的前置可用性给它们提供代理。
- R10 起点是严格恒等式，现为 FP64 合成验证，独立研究机会，尚未验证原生/创新。后续每个节点从直接来源、数学交互、生命周期、等价式/近似、真实代价出发；沿 G11–G21 主线逐层推进。

下一讲优先深化 norm/AdaLN、然后 Self/Cross-Attention 内部的 Q/K/V 依赖，再到 FFN。避免把本根文件当成所有节点已深读的标记。
