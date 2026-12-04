# 外层计算图的研究谱系：条件、采样、解码与成片读出

核查日期：2026-12-04。仓库锚点：`Qesire/FFNDS@7e683d999e0f03328e310d1b02a70a02d0069b98`，[docs/method/COMPUTATION_GRAPH.md](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/docs/method/COMPUTATION_GRAPH.md)。本报告只补外层机制及其与现有算子恢复的连接，不改运行实现，不产生新的实测结果。结构化证据、来源身份和指标配置见同名 JSON。

## 1. 先固定当前研究对象

当前 I2V 是四步 HHLL，H、L 分别执行高、低噪声专家；恢复历史只在 0→1、2→3 两个 pair 内传递。T2V 四步使用同一套模型权重，但前后噪声段仍有不同校准参数。两个情形均不能把“相邻去噪步”理解为无条件共享一份函数、路由和校准。视频帧索引 $f$、去噪步 $s$、噪声时刻 $\tau$ 和专家 $e$ 是四个不同索引。

每层的实际顺序是：自注意力→输出投影→当前 gate 与残差→交叉注意力与残差→FFN 的 norm/modulation→FFN→当前 gate 与残差。恢复器介入自注意力头响应与 FFN 门前响应；两个 P64 原生观测分别来自这两个接口。P64 没有直接观测整个后续采样、VAE 或运动功能。因此，局部探针拟合好只支持局部接口恢复，成片结论仍需后缀与读出证据。[仓库计算图]

这里需要区分四种研究动作：**保持同一数学图的执行优化、固定生成器的推理近似、训练新的生成函数/采样图、以及推理时主动改变生成行为**。最后一种可以完全不训练。例如修改 RoPE 的目标是改善运动行为，不是复现原模型函数；“training-free”本身不说明目标是否保持不变。

## 2. 节点—特性—观测—介入点

| 外层节点及旧锚点 | 可利用的结构特性 | 需要观测的特征/状态 | 介入点及已有覆盖 | 与当前恢复的连接 |
|---|---|---|---|---|
| 条件编码 OG01 / S17 | 同一请求内条件可保持固定；prompt、image、CFG 分支变化会破坏此条件 | 文本 context、image latent/mask、encoder/projection 版本 | L62 MotionStream、L66 EdenLive、L68 Astronex：增加控制或改变任务；Wan 架构源 | 给定相同输入的 encoder/KV 可精确复用；不能据此缓存整个 cross-attn 输出 |
| 噪声/专家 OG02 / G02 | 不同噪声区间的职责和状态分布不同；I2V 还更换模型参数 | $\tau_s,e_s$、调制/gate、进入下个专家的状态 | L118 CrossDistill、L135 rCM，L112 Turbo、L116 Spark 的组合 | HH、LL 分开建模；高低专家同编号 head 未必是同一功能坐标 |
| 条件交叉注意力 OG03 / G17 | 条件 K/V 与状态 Q 的来源不同 | 当前 Q、固定条件 K/V、对象 token 轨迹、因果贡献 | 新增 Physics 作者证据；L84 IMAP 仅定位特征、不能充当因果必要性证明 | 上游 attention 误差经过 cross-attn 后改变 FFN 输入；模块误差不独立 |
| 块后缀/输出头 OG04 / G21,F13 | 残差、门控、后续层把相同局部误差送往不同输出方向 | 输出方向敏感度、velocity/最终 latent 的有限变化 | L90 state-gradient reduction、L91 2ndMatch、L92 importance-aware low-rank | 可构造输出加权的恢复目标；这些先例均不等于已验证四步 Wan 的完整后缀 |
| 采样器 OG05 / S09,F13 | 更新依赖步长、prediction 类型及可能的多步历史 | $(z_s,\text{solver history})$、CFG 调用、真实 NFE | L105 solver-aware cache；L46 transition matching；PCM/DMD 基础源 | 同一个局部 prediction 误差在不同 solver 下作用不同；步数不能代替调用数 |
| 训练侧学生 OG06 / S01–S04,S21 | 可学习更长区间的流映射、输出分布和自生成历史 | teacher 轨迹/score、student rollout、训练目标 | L55–58 因果/forcing，L60 分离时序与去噪，L61/L65 因果少步，L118/L135 | 蒸馏改变所逼近的函数；必须先固定“哪个学生的 Dense4”再评估推理近似 |
| VAE OG07 / S10 | 时间因果卷积与 feature cache；latent→pixel 非恒等映射 | decoder 输入、跨 chunk cache、重建/时间连续性 | Wan-VAE；L59 StreamVAE、L61 异步 VAE、L66 LightTAE | latent误差需经过解码；因果 VAE 不意味着 DiT 自注意力也是因果的 |
| 成片读出 OG08 / D09 | 像素、语义、运动、分布只观测不同部分 | paired 视频、对象运动/事件、各指标具体定义 | L29 VBench、L30 VMBench；新 Physics/PCM 指标 | DD 与 flow magnitude 测运动量，不能单独证明运动方向或物理正确 |
| 硬件调度 OG09 / D09,S11,S12 | 并行、overlap、offload 和启动开销决定关键路径 | stage latency、transfer、TTFF、尾延迟、峰值显存 | L59 StreamDiffusionV2、L61 LongLive2、L64 FAST-AR；近期系统论文 | 少步化后探针/拟合/VAE 的相对成本上升；不能乘算子提速得到整片提速 |

已有文献保持原索引阅读深度。例如 L105 仍为摘要级，L135 仍为身份/摘要支持级，L63/L64 部分仍为正式摘要级；表中列出研究位置不代表本次重读了这些工作的全文。

### 条件支路必须绑定模型版本

Wan2.1 报告 §5.1.1 的 I2V 同时使用：图像经 VAE 得到的 latent/mask 拼接，以及 CLIP image encoder 产生的 decoupled cross-attention 全局条件。新核查的官方 Wan2.2 A14B I2V 代码则通过 T5 文本 context 和 VAE 图像/mask 拼接条件工作；`wan/modules/model.py` 的 cross-attn K/V 来自 text context。这两张图不能互相替换。[WAN21][WAN22_CODE]

本地 LightX2V 通用代码可能保留 `use_image_encoder` 分支，因此对当前实验的判断必须再绑定具体 profile/config。官方 Wan2.2 配置的 40 steps、guidance 3.5 是官方默认值，不是仓库四步蒸馏学生的运行合同。

对固定 layer、expert、CFG 分支，有

$$
K_{\ell,e}=W^K_{\ell,e}C,\qquad V_{\ell,e}=W^V_{\ell,e}C,\qquad
Y_{\ell,e,s}=\mathrm{softmax}(Q_{\ell,e}(R_s)K_{\ell,e}^{\mathsf T}/\sqrt d)V_{\ell,e}.
$$

固定 $C$ 和参数使 K/V 可复用，$Q(R_s)$ 仍随当前状态变化。跨专家、跨 prompt 或跨 CFG 分支复用需要重新证明条件相同。是否值得实现还取决于当前框架是否已经缓存和 K/V 投影占端到端时间的比例。

## 3. 从局部误差接到终态目标

下面是针对当前计算图的推导，不是声称某篇论文已经证明 FFNDS 的误差界。

将采样器历史以及恢复所需的 pair-local cache/观测状态一起纳入增广状态 $u_s$。在分析中可让对照图维护同类型的辅助状态而不替换原生主输出，使两条算法具有共同的状态接口。固定模型、条件、时间网格和 solver，原图记为
$$
u_{s+1}=F_s(u_s).
$$
同一接口处的近似引入 $\epsilon_s$，记其完整一步为 $\widetilde F_s$。有限误差恒等式是
$$
\delta u_{s+1}
=F_s(u_s+\delta u_s)-F_s(u_s)
+\{\widetilde F_s(u_s+\delta u_s)-F_s(u_s+\delta u_s)\}.
$$
它不要求误差小，也没有把门控比率当作误差放大率。若局部光滑且扰动足够小，才有
$$
\delta u_{s+1}\approx J_s\delta u_s+B_s\epsilon_s,
\qquad
\delta u_S\approx\sum_s J_{S-1}\cdots J_{s+1}B_s\epsilon_s.
$$
$B_s$ 包含该介入点之后的当前层映射及 solver 注入，$J_s$ 包含模型状态依赖和 solver 历史。自注意力头响应的 $B_s$ 与 FFN 门前响应的 $B_s$ 不相同；前者还经过输出投影、当前 gate 和 cross-attn。若恢复系数依赖当前探针，算真实算法敏感度时也必须包括这种依赖。

设 $D$ 为实际 VAE decoder，$\psi$ 为所选下游特征或运动读出：
$$
x_{\rm video}=D(z_S),\qquad q=\psi(x_{\rm video}),\qquad
\delta q\approx J_\psi J_D\,\delta z_S.
$$
对二次型特征损失 $\|\delta q\|_W^2$，局部接口 $a$ 的有效权重是
$$
G_a=J_{a\to q}^{\mathsf T}WJ_{a\to q}.
$$
这解释为什么“保留高能量方向”和“保留质量重要方向”可能不同，也解释 L90 的状态/输出梯度、L91 的逐步 $J^\mathsf TJ$、L92 的生成集合 CMMD 为什么处于同一问题域而并非同一目标。

联合误差还包含
$$
\Big\|\sum_a J_{a\to q}\epsilon_a\Big\|_W^2
=\sum_a\|J_{a\to q}\epsilon_a\|_W^2
+2\sum_{a<b}\langle J_{a\to q}\epsilon_a,J_{b\to q}\epsilon_b\rangle_W .
$$
因此两个模块分别有低误差，不保证联合误差是二者的简单和。有限扰动可以检验线性近似是否可用；阈值、top-k、光流估计和人工事件判定可能不可微，不能强行把其变化解释成精确 Jacobian 保证。

### 目标层次必须单列

| 目标 | 典型观测 | 能回答的问题 | 不直接回答的问题 |
|---|---|---|---|
| terminal latent | 同 seed 的终态 latent 距离 | 采样结果是否贴近指定 Dense4 | 解码后哪种误差更显眼或更伤运动 |
| pixel | 同 VAE 下 MSE/PSNR | 像素恢复是否接近 | 样本多样性、语义或物理充分性 |
| perceptual/semantic feature | LPIPS、CLIP 等 | 特定特征下的感知/语义差异 | 任意运动或物理功能都正确 |
| motion function | flow 差异、对象轨迹、接触/落体事件 | 指定运动量、方向或事件是否保持 | 单一 flow magnitude 无法概括全部运动 |
| generated distribution | FID/FVD/CMMD | 样本集合分布质量 | 同 seed 是否复现 teacher 的那条轨迹 |
| causal contribution | 配对介入前后任务读出变化 | 在该条件下某接口是否影响目标 | 零消融可能离开正常状态分布；不能推广为永久 head 语义 |

Wan-VAE 的时间因果缓存使前一 chunk 的特征参与后续解码，所以“某 latent frame 的误差只影响对应四个像素帧”也不能直接成立。应在相同 latent 上替换/固定 decoder，区分采样误差与解码误差。[WAN21]

## 4. 扩展出的机制关系

**明确的作者方法关系。** PCM 和 DMD 分别是 L118 CrossDistill 高噪轨迹保持与低噪分布匹配的入口；CrossDistill 又被 L116 Spark 用作少步组件。L112 Turbo 使用 L135 rCM。该组边由 12/04 已完成的原文审计支持。rCM 本条仍保持支持文献原阅读深度，不凭名称补出未核公式。

**PCM 补齐的是“学习区间流映射”。** 在相位 $[s_m,s_{m+1}]$ 内，$f_\theta^m(x_t,t)$ 学习映射到相位端点 $x_{s_m}$，Eq.5 用 teacher 的一步求解与 EMA student 建立一致性。它改变网络学习目标，不是让原瞬时 score 在大步长上原样工作。原论文还有 Eq.8–9 对抗分布一致性，不能缩写成“仅 L2 轨迹匹配”。[PCM]

**DMD 补齐的是“匹配输出分布”。** Eq.1–2 以 $D_{\rm KL}(p_{\rm fake}\|p_{\rm real})$ 和 real/fake score 差训练生成器。DMD1 另有 Eq.9 的 teacher 配对 LPIPS 回归；分布目标本身不要求相同初噪得到相同图像。后续 DMD2 的变化应另引 DMD2，不能反写到 DMD1。CrossDistill 把两类目标沿噪声段组织起来；这种组织是函数训练层的机制，与 FFNDS 在固定四步学生上恢复算子属于不同层面。[DMD][L118]

**运动功能先例补齐的是“图案—因果效应”的区别。** Physics 作者在 Wan2.1-T2V-1.3B 的 50 步设置中，区分了轨迹图清晰且贡献高的 heads，与图同样清晰但因果贡献接近零的 heads；zero ablation 的轨迹后果不同。作者还报告 spatial RoPE 修改，保持 temporal RoPE 不变。[PHYSICS] 这为 cross-attn→velocity→成片运动提供可用先例，但“前 5/50 步”不能机械映射为四步学生的首步，1.3B 的 head 编号不能搬到 14B 或跨专家使用。

**可检验的机制类比。** 用输出敏感度替代单一局部能量排序、按 HH/LL 分配误差预算、检查 RoPE 改动是否破坏稀疏路由/校准分布，均是本报告构造的研究连接。没有将这些边写成作者互相继承，也没有声称它们已经在本仓库验证。

## 5. 新来源的加速、质量与协议

所有数值都是作者报告，本次没有重跑。JSON 保存 29 个配置/声明记录，其中 Physics 原图的 8×8 质量单元、PCM Table4 全部 12 个方法/步数行、DMD 关键 teacher/student 行均有出处。它们是本次核读范围，不是新增四篇论文的所有表格全量审计。

| 来源/配置 | 质量 | 速度与成本 | 解释范围 |
|---|---|---|---|
| Wan-VAE，200 视频、25 帧、720×720 | Fig.7 报 PSNR；本次未从曲线估读数值 | 文本报告比 HunyuanVideo VAE 重建快 2.5×；绝对 FPS、GPU 型号和精确边界 NR | VAE 重建段，不能替代整片生成 |
| PCM，UCF101 captions，1/2/4 steps | CLIP Score 29.88/30.22/30.72；RAFT-Large Flow Magnitude 4.56/4.38/4.69；帧间 CLIP Consistency .956/.962/.968 | 记录步数；Table4 没有可配对墙钟/显存 | AnimateLCM 式视频网络；不是 Wan |
| DMD ImageNet64，teacher→student | FID 2.32→2.62 | forward passes 512→1；不是已测 512×墙钟 | 64×64 图像 |
| DMD SD1.5，COCO30k，CFG3 | FID 8.78→11.49 | batch1 latency 2.59→0.09s；约28.8×按表计算 | GPU、精度、完整阶段边界在本次核读表中 NR |
| DMD SD1.5，COCO30k，CFG8 | FID 13.45→14.93；CLIP .322→.320 | 同表 batch1 latency 2.59→0.09s | 不与 CFG3 或另述 FP16 20 images/s 混为一套配置 |
| Physics，原始→仅 modified RoPE | Overall SA 53.64→57.43%；PC 29.45→39.94% | 50 steps；时延/吞吐/显存均 NR | 344 VideoPhy human cases，Wan2.1-T2V-1.3B；不是加速结论 |
| Physics，LoRA+modified RoPE+PR | Overall SA87.46%、PC62.68% | 训练和 prompt refinement 为额外因素；速度 NR | 不能把组合全部增益归因于 RoPE |
| Wan2.2 官方源码 | 不报告新的测量 | NR | 架构和条件来源的证据 |

PCM 另记录 FID、FID-CLIP、FID-SD、跨步 CLIP similarity、HPSv2、PickScore、LAION AES 的名称/方向/协议；自动偏好预测不能写成重新进行了人工评测。其附录“20倍或更多”只有概述级声明，不纳入可比计时。DMD 还登记了 LPIPS/L2 训练目标、72 A100 约36小时与高 CFG 的约80 A100 两周训练成本，二者属于不同训练设置。Physics 登记 SA/PC 的总体与 solid-solid、solid-fluid、fluid-fluid 四组，不用总分遮蔽类别差异。

### 端到端成本的统一口径

无重叠的请求可写为
$$
T_{\rm req}=T_{\rm cond}+T_{\rm init}
+\sum_s(T_{\rm DiT,s}+T_{\rm solver,s}+T_{\rm transfer,s})
+T_{\rm VAE}+T_{\rm output}.
$$
若其中占比 $p$ 的阶段被加速 $a$ 倍，且其余开销和执行安排不变，才有
$$
S_{\rm req}=[(1-p)+p/a]^{-1}.
$$
存在流水/异步解码时应测任务图的关键路径，不再把 stage 时间简单相加。校准成本可以另列 $T_{\rm offline}/M$，但只有部署确实服务 $M$ 个有效请求时才成立。

共同记录的最小协议是：checkpoint 与模型任务、分辨率/帧数/latent网格、sampler/实际调用数/CFG、dtype与量化、硬件数量与显存、batch和并发、cold/warm、是否包含 condition/VAE/transfer/route/probe/fit、统计量与样本数、质量配置、离线训练/校准成本。生成输出的“24 fps”播放速率不能作为生成吞吐；低 NFE 不能替代墙钟。

## 6. 能区分解释的下一步实验

| 问题 | 最小干预/对照 | 预测与判别 |
|---|---|---|
| 条件静态性有无可用收益 | 固定 expert/layer/CFG/prompt，缓存文本 K/V；换 prompt/expert 作失配对照 | 同条件应保持数值结果；总收益取决于当前是否已缓存和实际占比 |
| 局部 MSE 是否能排序最终损伤 | 同接口、相同局部范数、不同方向的有限扰动，固定 seed 跑真实后缀 | 若 latent/pixel/motion 排名分离，才支持增加输出敏感度权重 |
| HH/LL 能否共享恢复参数 | 等预算共享与分段校准；跨专家仅作诊断 | 观察 L 段入口的探针/velocity/成片变化；不可先假定同 head 编号可对齐 |
| 可视轨迹能否定位功能 | 按图案强度与下游归因分别选等预算 heads；小幅扰动与零消融两档 | 高图案、低功能一组可检验关联与因果的分离 |
| RoPE 改动与加速是否干涉 | 原/改 RoPE × dense/近似，必要时加重校准 | 显著交互项意味着单独收益/误差不能相加；同时看路由重合、运动和成本 |
| 质量变化发生在哪个读出层 | 同终态 latent 换 decoder；同 decoder 换采样器 | 隔离解码平滑/时间缓存与 DiT 采样影响 |
| 少步后谁占主耗时 | 同配置测 stage 与关键路径，计入 route/probe/fit/offload | 若 VAE/固定控制开销占比上升，应把预算移向真实瓶颈 |

这些实验是有条件的后续方向，不是扩大当前验收套件的默认承诺。先做最能改变研究判断的小规模配对试验，再决定是否投入完整统计。

## 7. 新来源身份与阅读边界

- **[WAN21]** Team Wan 等，*Wan: Open and Advanced Large-Scale Video Generative Models*，arXiv:2503.20314v2，2025-04-19。[原文](https://arxiv.org/html/2503.20314v2)。核读 §4.1、§4.2.1、§4.3.1、§5.1.1；不是全报告全部表格。
- **[WAN22_CODE]** Alibaba Wan Team，官方 Wan2.2，固定 commit `1ea34ff48f87168174e12956e200b1d908b1c5ff`。[I2V管线](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/image2video.py) · [模型](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/model.py) · [A14B配置](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/configs/wan_i2v_A14B.py)。
- **[PCM]** Fu-Yun Wang 等12位作者，*Phased Consistency Models*，NeurIPS2024；arXiv:2405.18407v2，2024-12-04。[原文](https://arxiv.org/html/2405.18407v2)。核读主要方法、实验和选定附录；Table4 视频行完整转录；全作者见JSON。
- **[DMD]** Tianwei Yin、Michaël Gharbi、Richard Zhang、Eli Shechtman、Frédo Durand、William T. Freeman、Taesung Park，*One-step Diffusion with Distribution Matching Distillation*，CVPR2024，pp.6613–6623；arXiv:2311.18828v4，2024-10-04。[原文](https://arxiv.org/html/2311.18828v4)。核读 §3–4、关键表和选定附录。2403.16627 是 SDXS，不能用作本论文标识。
- **[PHYSICS]** Yueyan Li、Haibo Wang、Caixia Yuan、Xiaojie Wang，*Why Do Video Diffusion Models Violate Physics? Unveiling the Flaws in Attention Mechanisms*，arXiv:2609.23658，2026-09-20。[论文身份](https://arxiv.org/abs/2609.23658) · [作者源码固定版](https://github.com/Siriuslala/physics/blob/e20e09832b3b1321266810ac0fbbc597803e3e11/README.md) · [原始量化表](https://github.com/Siriuslala/physics/blob/e20e09832b3b1321266810ac0fbbc597803e3e11/assets/videophy_eva_table.png)。本次论文 HTML/PDF 接口不可达，核读作者 README、project HTML 和原表；**精确 arXiv version 未确认，不能写全文核验或 v1 已读**。

## 8. 与已有仓库条目的对齐

### 补充基础条目：DMD2（L140）

[DMD2 的本次核读版 arXiv:2405.14867v2](https://arxiv.org/html/2405.14867v2)明确扩展 DMD：§4.1 去掉配对 regression，§4.2 采用更频繁的 fake-score 更新，§4.3 加入 GAN，§4.4–4.5 训练少步学生并模拟其自身历史。这补齐 DMD→DMD2 的作者扩展关系，也给 VSA 已核的 DMD2 训练组件一个独立书目身份。该版本的读取不宣称覆盖后续版本。

速度与质量按原表同时登记在 [METRIC_EXTENSIONS.json](METRIC_EXTENSIONS.json)：Table2 完整保留 SDXL 的10行，DMD2 四次前向对应 FID19.32、Patch FID20.86、CLIP0.332；cfg6 teacher 的100次前向对应19.36、21.38、0.332。Table6另给该DMD2的diversity0.61、teacher0.64，定义为每提示四图的平均两两LPIPS。这个多样性协议来自PartiPrompts子集，FID/CLIP来自COCO2014 10K，不冒充同一评价集。

选读的Table5保持512×512、COCO2014 30K协议：DMD2为0.09秒/FID8.35，50步cfg3 ODE teacher为2.59秒/FID8.59；硬件与完整计时边界在本次选读范围内为NR。DMD原论文的teacher FID8.78与此表8.59保持各自版本身份。前向次数差不直接记为墙钟提速。新条目还登记human preference、训练成本与这些指标的定义/缺失状态；这是指定表与方法选读，不是全文表格穷尽审计。

L55–68 扩展的是训练和流式系统图，并非都可插到 frozen Wan2.2 I2V。L90–92 扩展的是输出敏感度/分布选择准则；L105 提醒 solver 与 cache target 耦合；L118/L135 解释当前少步学生的训练机制；L29/L30 负责成片功能观察。新增来源只补这些已有条目缺少的基础目标、原生架构与运动因果入口。

最终可形成的研究主线是：**先明确被保持或改变的生成函数，再在其计算图上选择可观测状态和介入接口，沿真实采样与解码后缀定义误差，最后在同一质量协议下核算请求成本。** 每条连接均可落到具体变量、读出和区分性试验；相似机制不自动产生作者继承关系。

