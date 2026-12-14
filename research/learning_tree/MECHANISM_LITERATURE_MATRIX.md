# 机制位点—文献—效果矩阵（2026-12-12）

> 2026-12-15续接：[整模型24项机会谱](08_FULL_STRUCTURE_RESEARCH_SPECTRUM.md)、[最新机制文献审计](08C_LITERATURE_AUDIT.md)、[本轮优先级](08E_RESEARCH_PRIORITY_AND_DISCRIMINATING_TESTS.md)。下文保留原阶段的编号、来源和结论；新材料逐项指出覆盖与修正。

本文件是当前文献清查的主视图。保留[原清查台账（2026-12-11）](LITERATURE_AUDIT_20261211.md)作为历史资料；对已有 R01–R10 重新映射，并补足最大计算域 G14 的竞争文献。当前暂停学习在 G13/G14 入口；G14/G16/G19 的文献定位是竞争态势与作用边界索引，不代表这些节点已完成机制教学或新的模型实验。独立分支 research/wan-learning-tree。

## 1. 统一坐标、文献记录规则

原图：[G0–G6 固定版本](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/docs/98_端到端计算图与证据注解_20261025.md)。固定 [LightX2V pre_infer](https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/networks/wan/infer/pre_infer.py) / [transformer_infer](https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/networks/wan/infer/transformer_infer.py) / [scheduler](https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/schedulers/wan/step_distill/scheduler.py) 的源码事实以此前读取与保存的运行审计为依据。

| 机制位点（按执行顺序，非编号顺序） | 数学对象 | 信息输入及输出 | 研究枝 |
| --- | --- | --- | --- |
| G00 | VAE/UMT5/Noise/Mask | 原始条件和随机种子 → z_I,C,M,x_init | R01a,R05a |
| G01/G02 | 时间网格、专家选择、CFG 分支 | 固定调度、当前状态 → t,e/分支 | R07,R09 |
| G03 | Patch、text、time embedding | x_k,固定图像/文本、已知t → r0,context,e_t | R01,R02a,R03,R04,R10 |
| G11/G12/G13 | residual/LN1/AdaLN | r,e_t → 当前归一化调制输入 | R03c,R04,R10 |
| G14 | SA 的 QKV、Q/K norm、RoPE、QK^T/softmax/AV、O | 动态视频 token 与坐标 → 视频交互结果 | R04,R05,R06,R10；SA竞争索引 |
| G15 | gate-SA + residual | 原状态、当前 SA、已知 gate → r1 | R04,R08 |
| G16/G17 | LN3、CA Q/K/V、softmax、O、residual | 当前视频 query 与固定文本 K/V → r2 | R02a/b,R04,R06 |
| G18/G19/G20 | LN2/AdaLN、W1→GELU→W2、gate+residual | 当前状态与时间 → 层输出 | R03c,R04,R06,R08；历史 FFNDS |
| G07/G08/G09 | head、unpatchify、flow、scheduler | 当前输出/时间 → 下一 latent | R04,R07,R08,R09 |
| G10 | VAE decoder / 后处理 | 最终 latent → RGB | R05 |

对每篇论文登记 **读取位点和信息 → 干预位点与输出对象 → 实际减少的工作 → 作者效果及比较口径 → 与我们的重合/差异**。映射为 Wan 的功能等价节点，不声称原论文实际运行 Wan2.2。区别：改变 N（token 计算域）、改变交互对数、改变特征/通道维度、复用模块、改变 NFE、减少 I/O；这些是不同的计算轴。同一个收益不得重复计入。A=原摘要/会议页可核，M=原文HTML方法或表已读，P=作者项目/正式实现，X=索引/镜像/部分可得，S=固定源码或原仓库记录；U=旧链接仍待核。未给定的数字不猜，完整表待核。所有效果是作者报告，除明确标为 FFNDS 外均非本地测量；不以加速倍数直接跨模型排名。

## 2. G00–G03、G08/G10：表示与计算域

| 文献与证据位置 | 读取信息 | 干预位点 / 实际算子变化 | 作者效果及比较口径 | 对应研究与拥挤度 |
| --- | --- | --- | --- | --- |
| [LTX-Video](https://arxiv.org/abs/2501.00103) A | 原始视频与训练任务 | G00/G03/G10；patchify 前移至 VAE，高压缩 latent，decoder承担末端去噪；改变 N 和表示空间，需训练 | 1:192 表示压缩，32×32×8 像素/时空 token；非 Wan D4 墙钟 | R05a；已有端到端联合设计 |
| [GRACE](https://cvlab-kaist.github.io/GRACE/) P；[arXiv](https://arxiv.org/abs/2610.10524) 直开失败 | 预训练VAE基底与冻结DiT特征 | G00/G03/G10、G01：学习残差 latent、生成特征对齐，扩展输入输出投影与LoRA、基底提前去噪；减少所有Block的N | Wan2.1-I2V-14B 480×832×81，32.8k→4.3k tokens，863→78s，11.1×；50步CFG5，单A100 80GB BF16，含AE，作者称匹配VBench | R05a强直接竞争；不是免训练/四步结果 |
| [DLFR-Gen, ICCV 2025](https://mlanthology.org/iccv/2025/yuan2025iccv-dlfrgen/) A；[DOI](https://doi.org/10.1109/ICCV51701.2025.01523) | G07/G08 早期生成内容、运动频率 | G08→G03 调整 latent 帧率，去噪对齐后合并帧；G14 DyRoPE，G10插值恢复；真实减少后续 DiT 的 N | 最高3×视频生成加速、作者称质量损失小；完整逐配置表待复核 | R05b/R03b；直接覆盖动态潜时间压缩 |
| [ADAPTOR, CVPRW 2025](https://doi.org/10.1109/CVPRW67362.2025.00632) A/X（原论文索引§4.1） | 层内特征/非均匀运动 | G11–G21 之间插入可学习时间下采样、路由和上采样，空间区域选择1/2/4倍率；中间层缩短N并恢复；需微调 | Open-Sora Plan 2.77B，480×640×29，50 DDIM/CFG7.5；作者报TFLOPs 2.85×减量、VBench质量/动态度优于相关基线；计算量非整片墙钟 | R05c/R06，已有训练式可恢复域 |
| [PostDiff, ICCV 2025](https://arxiv.org/html/2508.06160v1) A（HTML目录§2.2、§2.5） | 去噪阶段、频率信息、模块跨步冗余 | G08→G03混合分辨率，G14/G16/G19混合模块缓存；分别降低N与部分单步工作 | 多种模型改善保真—效率；本轮未提取可靠数表 | R05/R07；较便宜单步与减步的竞争已明确 |
| [SDTM, CVPR 2025](https://arxiv.org/abs/2505.11707) A；[会议索引](https://mlanthology.org/cvpr/2025/fang2025cvpr-attend/) | 去噪先结构后细节，token相似/注意分布 | G14/G19 前动态合并视觉token，分阶段比率调整与文本重加权；改变局部N | 图像DiT作者报1.55×、质量影响小；视频迁移待核 | R05c/R06；先验驱动合并已有邻接 |
| [TAPE](https://arxiv.org/abs/2605.17837) A/X（表4索引） | G14 注意力分数、邻帧/层与时间 | G14及后续Block的token集合：时间平滑重要性、重选、步预算；减少执行token数 | HunyuanVideo13B 720p A100，表4索引：20% reduction 1.3×、VBench total83.24→83.16；40% 1.8×、81.04；表格仍待原版核验 | R05b/c,R06,R07；时间一致性与分配直接拥挤 |
| [PreSTP](https://arxiv.org/abs/2611.07551) A（搜索返回原摘要，2026-11-05） | G07/G08早期clean estimate、跨帧相似与跨步收敛 | 后续Block token剪除，last-computed-value恢复，mask复用；AR chunk 模型 | 5秒1.52–3.20×，30秒最高1.96×、VBench-Long改善，甚至1步可省算（作者摘要） | R05b/c,R06；少步直接竞争，但AR不等于双向A14B |
| [PCRG](https://arxiv.org/abs/2611.22717) A（搜索原摘要片段） | VAE reference tokens邻域冗余、模型已有信号 | G03/G14参考序列 prune/cache/keep；减少参考token参与后续计算 | 参考token约半序列；本轮未取得可靠完整效果表或第二信号 | R01/R05邻接；R2V序列拼接与I2V通道拼接有本质差别，不能直接迁移 |

## 3. G03–G13：静态计算、低维坐标和动态状态信号

| 文献/实现 | 读取信息 | 干预位点 / 机制 | 效果 | 对应研究 |
| --- | --- | --- | --- | --- |
| [Wan2.2 model.py](https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/model.py)、[固定 LightX2V pre_infer](https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/networks/wan/infer/pre_infer.py) S | G00 固定文本图像条件、G01 t、坐标 | G00 条件循环前准备；G03固定上游标量时间处理、RoPE cos_sin缓存；text MLP及每层KV仍显式计算 | 源码事实，实际部署hook/profile待核；不能把已有优化重复计入 | R01a,R02a,R03a/b；工程 |
| [Diffusers TextKVCache](https://huggingface.co/docs/diffusers/main/optimization/cache#text-kv-cache) P | 固定文本context及参数 | G16 K/V线性投影只执行一次；不是缓存CA输出 | 当前只hook NucleusMoE图像Block；无Wan实测 | R02a直接覆盖 |
| [Partial Evaluation](https://raspi.itu.dk/people/sestoft/pebook/pebook.html) P（上一轮） / [Self-adjusting computation](https://doi.org/10.1145/1596527.1596530) X（上一轮） | 固定输入/程序依赖图、更新 | 静态专门化/动态更新依赖节点；G03/G13可迁移 | 一般计算机科学机制；无DiT性能 | R01/R03/R04/R10理论根 |
| [SliceGPT, ICLR 2024](https://arxiv.org/abs/2401.15024) A | 校准激活谱、Transformer旋转等价 | 层间 residual 基变换与小能量方向截断；缩减embedding维和所有相连矩阵 | Llama2-70B、OPT66B、Phi2可删25%参数，保留99%/99%/90%零样本表现；非视频 | R10跨层推广的邻接基线，不是同一精确首层构造 |
| [TeaCache, CVPR 2025](https://arxiv.org/html/2411.19108v2) M §3.2–3.4、表2 | G03/G13输入与时间调制后的相邻差异 | 用重标定差异决定刷新；缓存DiT输出减输入的residual信号，跳过后续Block堆栈，保留当前输入/head路径；不是优化AdaLN本身 | OpenSora-Plan 150步、65帧512²，作者表4.41×、VBench80.39→80.32 | R03c/R04/R08，联合状态/时间信号已覆盖 |
| [DiCache, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/78288ef33b18a351c3cd679dc9a15c8d-Abstract-Conference.html) A | G11–G13/浅层真实变化与历史深层轨迹 | 以浅层在线探针判断是否刷新并对齐历史深层特征；替代后续网络计算 | Wan2.1/HunyuanVideo/FLUX作者称提升效率/保真；数表待核 | R04/R08直接邻接：浅层信号预测深层、轨迹对齐已有方法 |
| [FFNDS R10](03_INFORMATION_DEPENDENCY.md) S/ALG | G03 130维 I2V 紧凑输入坐标，G12已知时间 | G13二次型LN、AdaLN与G14第0层QKV合并，保留residual和后续Q/K norm/RoPE | 39.38×首层QKV主MAC理论缩减；整网净理论减量约0.303%，合成FP64代数已记录；原生未测 | 只覆盖block0的实例，不把后层低秩当恒等式 |

旧 FLUX precompute 博客、LightDiffusion-Next 实现、Wan S2V unique-time 分组为 R01/R02/R03 的工程线索，本轮未复核其完整路径与数字，保留在[旧机会表](RESEARCH_OPPORTUNITIES.md)，不用于判断论文创新。

## 4. G14/G16：Attention 的不同干预位置（覆盖判断，学习待继续）

| 文献 | 读取信息 | 干预位点 / 机制 | 作者效果 | 竞争判断 |
| --- | --- | --- | --- | --- |
| [SVG, ICML 2025](https://proceedings.mlr.press/v267/xi25c.html) A | 当前head的时空注意模式 | G14 QK/AV：在线辨别空间/时间head，稀疏交互并配合布局/kernel | CogVideoX-v1.5 2.28×、HunyuanVideo 2.33×端到端 | 直接占据大计算域 |
| [VSA, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/dfc310e81992d2e4cedc09ac47eff13e-Abstract-Conference.html) A | pooled tile及粗粒度选择 | G14粗筛细算、可训练块稀疏注意；训练与推理 | Wan2.1-1.3B attention6×、31→18s；14B 1274→576s；训练FLOPs2.53×降低且loss相当 | SA训练式成熟竞争；与FFN稀疏不同 |
| [Video-SVD, ICML 2026](https://proceedings.mlr.press/v306/wan26g.html) A | pre-softmax QK^T谱、混合时空模式 | G14离线正交基、在线子空间投影与组合，双流残差恢复 | HunyuanVideo1.92×、Wan2.1-1.3B1.75×、14B1.79×端到端，作者报告质量保持 | R04/R10迁移强邻接；注意力矩阵低秩不是输入残差低秩 |
| [SPADE](https://arxiv.org/abs/2608.03335) A（原摘要检索） | 输入自适应3D块、head策略 | G14 mask估计、低开销索引与block-sparse kernel | Wan2.1/2.2及HunyuanVideo attention2.26–3.40×、E2E1.49–1.80× | 训练免改执行强邻接 |
| [SparsePR](https://arxiv.org/abs/2608.18484) A（原摘要检索） | sampled query-key响应与少量真实query行 | G14响应耦合分组K/V、共享路由、根据probe residual做调用级仿射恢复 | 4种视频/世界模型，实际交互对密度22–26%，E2E1.48–2.61×，作者称保持生成质量 | R02b/R06/R08 的强邻接；不能把「少量当前探针+残差恢复」视为新意 |
| [ESTRA](https://arxiv.org/abs/2611.10448) A（2026-11-07原摘要检索） | 相似query分组、代表query对key打分 | G14精算重要KV、簇代表近似其余，方差校正softmax权重 | Wan2.1-14B/HunyuanVideo13B：5% attention density E2E3.26×/4.71×，多数VBench及dense fidelity超对照（作者） | 稀疏+近似遗漏交互非常拥挤 |
| [GlanceAttn](https://arxiv.org/abs/2612.08952) A（2026-12-05原摘要检索） | 相邻query块共享近邻query锚点 | G14跳过块用Virtual KV，锚点处精确log-weight、随query线性校正，与选中块统一softmax | 作者称glance <0.3% dense FLOPs、最高2.51×、PSNR比固定块高3.6–8.4dB | R02b query-response线性化的直接数学邻接（SA非固定文本CA），先查全文 |
| [TGATE, TMLR](https://arxiv.org/abs/2404.02747) A | G14/G16输出随生成阶段的变化 | 跨步缓存attention输出，按阶段跳过SA或CA | 图像模型10–50% acceleration，作者报告 | R02b直接覆盖output cache，不是精确K/V |
| [PAB, ICLR 2025](https://arxiv.org/abs/2408.12588) A | 不同attention类型的跨步变化U型 | G14/G16不同间隔广播输出，另有sequence parallel优化 | 三模型最高10.5×（含分布式贡献，不归给CA单项） | R02b/R04; 原分离attention结构与Wan full-SA不同 |
| [Chipmunk](https://arxiv.org/html/2506.03275v1) M §3.3.1 | dense步注意力变化、列统计 | G14按历史indices稀疏重算选中的交互，合成缓存补集输出，voxel/layout与kernel | 与MLP结合HunyuanVideo最高2.16×，FLUX1.41×；叠加full-step cache Wan2.1 2.67× | R04/R08；不能把组合加速归于attention或FFN单项 |
| R02b 本树 | 固定文本K/V、当前query及历史anchor | G16 A(q)=V^T softmax(Kq/sqrt(d_h)) 的增量JVP/割线 | 尚无实际结果；若Q/O保持dense，仅交互0.833%全前向主MAC | 数学结构明确但上限小，且探针恢复/线性化有强竞争 |

## 5. G18/G19/G20：特征通道、增量算子与真实执行

| 文献/实验 | 读取信息 | 干预位点 / 机制 | 效果 | 竞争判断 |
| --- | --- | --- | --- | --- |
| [Chipmunk](https://arxiv.org/html/2506.03275v1) M §3.3.2 | F05 tile平均preactivation历史与当前输入，缓存F06/F10 | F04/F06/F09 对token块共享选择变化最大hidden列，重算激活差经W2回写，稀疏gather与流水 | 5–25% activation解释70–90%变化；93% sparsity下kernel最高9.3×；全模型数见上一表，非FFN-only | R04直接竞争，FFNDS已有严格复现 |
| [ICC, CVPR 2025](https://arxiv.org/html/2505.05829v1) M §3.3–3.4/§4.3 | 线性层输入/输出跨步差、离线CA/CD通道统计、历史锚点 | 对注意力与MLP内线性映射（对应G14/G16/G19的W投影）用加权SVD低秩增量校准缓存，非线性保留实际边界 | DiT-XL/2 30步vs35步DDIM，MAC-45%、IS+12、FID增加<0.06；1.8×理论，非wall | R04直接竞争；FFNDS已做80站CAL11/CD比较 |
| [RT-Lynx, ICML 2026](https://proceedings.mlr.press/v306/cong26a.html) A；[作者说明](https://huggingface.co/papers/2605.26632) P | 当前GEMM输入activation | F03/F08等线性输入处N:M，norm/LoRA补偿、融合稀疏压缩与Tensor Core | 线性层平均最高1.55×、作者说明图像模型E2E约1.2× | 与跨步Δ不同，是当前输入执行稀疏；实际量化依赖需复核 |
| [E-DiT, ICML 2026](https://proceedings.mlr.press/v306/wang26dd.html) A | 各Block输入latent、轻量router | G11–G21 跳Block；未跳时G19动态MLP宽度，router结合cache | Qwen-Image/FLUX/Hunyuan3D-3.0最高约2×，作者称质量损失小 | R04/R06/R07；样本依赖动态宽度+block跳过已覆盖；原模型与router训练细节待核 |
| [FFNDS wide8192](../agent_protocol/CURRENT_CONTEXT_PACKET.md) S | 同专家逐位置u0/F(u0)/部分hidden，当前u1及64个原生probe | F04/F06/F09/F10两命中步估计增量、门控前联合读出，probe直接写回 | 3源六配对A100 41.532→39.440s（-5.04%）；INT8变体单独峰值47.57→32.77GiB，十片均值近似不变 | 内部真实对照；下一创新需提升计算覆盖/保真/缓存而非泛化命名 |
| [FFNDS严格复现](../../reports/20261117/ffnds_strict_reproduction/QUALITY_AND_COST.md) S | DEV11配对视频 | 统一D4中的ICC/Chipmunk/Q1r2/Global-P64 | 例如0392 RAFT幅度Dense3.120→ICC1.559、Chipmunk1.513、Global-P64 1.891px/两帧；不是跨源均值或最终视觉判定 | 原多步外部效果不可直接搬入HHLL |

## 6. G01/G08/G09 与跨层/跨步控制：选择何时、何处、如何更新

| 文献 | 读取信息 | 干预位点 / 机制 | 作者效果 | 对应研究 |
| --- | --- | --- | --- | --- |
| [Align Your Steps](https://arxiv.org/abs/2404.14507) A | solver、模型和数据的积分误差结构 | G01改变采样时间表；固定NFE或同等预算比较 | 多种图像/视频采样器优于手工表；本轮未提取数表 | R07；不同于固定调度下局部算力 |
| [DMD2](https://arxiv.org/abs/2405.14867) 旧主线资料 | 教师生成分布、模拟推理状态 | G01/G02/训练权重，少步分布匹配 | 原文图像少步效果；本轮未重核精确指标 | 主线基础；不等同实际D4训练配方 |
| [AutoTarget](https://arxiv.org/abs/2610.03577) A（搜索原摘要；直开失败） | uncached轨迹、solver、时间表与候选cache张量 | G07/G08缓存flow/端点等求解器输入、跳某次DiT；校准选择目标，Euler等价类 | 作者摘要称减少NFE与存储、保真近dense；旧FLUX1.289×、HunyuanVideo1.539×保留在旧审计，本轮未重新取得原表 | R07/R08，少步缓存对象及Euler等价已有直接先例 |
| [SenCache](https://arxiv.org/html/2602.24208v2) M §4/§5表1 | G00/G01 noisy latent和timestep变化、输出敏感度 | G07整网输出缓存与逐样本NFE分配 | Wan2.1 50步同NFE21/cache58%时，MagCache→SenCache LPIPS0.0603→0.0540、PSNR28.3684→29.14、SSIM0.9143→0.9219 | R03c/R07/R08；NFE非wall，不是局部FFN敏感度 |
| [Learning-to-Cache](https://arxiv.org/abs/2406.01733) A | 离线优化、timestep，不依赖具体输入 | G14/G16/G19等layer缓存router | U-ViT-H/2 cache步计算减93.68%，全步46.84%，FID变化<0.01 | R07；已有层/步预算学习 |
| [AdaCache](https://arxiv.org/abs/2411.02397) A | 中间残差变化和视频运动 | G14/G19等模块缓存，MoReg逐视频调整刷新频率 | Open-Sora 720p 2s最高4.7×，作者称质量保持 | R06/R07，按运动调预算已有覆盖 |
| [ProfilingDiT](https://arxiv.org/abs/2504.03140) A | G14注意力前/背景层偏好，预测噪声跨步趋势 | 选择背景偏好Block特征缓存、保留动态前景计算 | Wan2.1 2.01×，作者称指标保持 | R06；前背景不是新意 |
| [ToCa, ICLR 2025](https://arxiv.org/html/2410.05317v4) M §3.3–3.6/附录A.4 | token敏感性、attention分数、缓存频率与空间分布 | G14/G16/G19按token复用模块输出、层类型/深度配比，部分SA执行 | OpenSora2.36×、PixArt-alpha1.93×，作者称质量近似 | R05c/R06/R07；不同位置影响终局早有研究 |
| [TokenCache](https://arxiv.org/abs/2409.18523) A v2 | 学习式Cache Predictor | G11–G21 token/Block/时间三级选择复用 | 多模型质量效率折衷，数字待核 | R06/R07 |
| [DuCa](https://arxiv.org/abs/2412.18911) A v3 | token选择有效性、历史缓存误差 | G14/G19等token特征缓存，交替激进/保守策略并随机选择；具体V路径待核 | DiT/PixArt/FLUX/OpenSora作者报告改进，数表待核 | R06/R08：随机probe必须作为对照 |
| [TaylorSeer, ICCV 2025](https://arxiv.org/abs/2503.06923) A | 历史特征的高阶有限差分 | 以Taylor外推替代对应模块/网络特征，减少刷新；精确选定层边界视配置 | FLUX4.99×、HunyuanVideo5.00×作者称近乎无损；DiT 4.53×下FID较先前SOTA低3.41 | R04/R08；同专家D4仅一对调用限制纯历史法 |
| [CalibCache](https://searcharxiv.org/abs/2611.25296) X（原arXiv直开失败） | 一对full/naive-cache轨迹的二阶有限差分 | 中间特征外推，离线标量加速度校正，不增全网调用 | FLUX.1-dev 20步/N=5 LPIPS0.563→0.429（vsTaylorSeer），vsfull2.86×去噪；DiT FID16.39→10.37 | R04/R08；仅镜像摘要，精确子模块及表待核 |
| [AlignCache](https://www.alphaxiv.org/abs/2610.16545) X（原arXiv直开失败） | 轨迹阶段、CFG输出反事实误差 | G07/G09 cache threshold EMA校准、方向幅值门控外推、无条件校正 | 作者称提高质量—效率；本轮无可靠具体效果表 | R07/R08/R09；不能把CFG输出误差当RGB直接质量 |
| [FasterCache](https://arxiv.org/abs/2410.19355) A | 跨步变化与同一步cond/uncond差 | attention/中间特征动态复用及G07 CFG输出共享 | Vchitect-2.0 1.67×，作者称质量相近 | R09直接覆盖；当前D4显式CFG关闭 |
| [MotionCache](https://arxiv.org/abs/2605.01725) A v2 | 帧间差、残差稳定性 | AR chunk token级更新频率与warmup | SkyReels-V2 6.28×、MAGI-1 1.64×，VBench下降1%/0.01%（作者摘要） | R05/R06/R07邻接，非双向A14B |
| [Chorus](https://arxiv.org/abs/2604.04451) A | 跨请求相似latent/文本 | G08相似请求latent全量/区域复用、G14注意力放大；跳后续计算 | 工业4步蒸馏模型最高45% speedup，具体口径待核 | R01a扩展至近似跨请求时的直接竞争 |
| [FFNDS UB1](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/docs/28_固定步间计算预算对照.md) S | 固定时间表与离线组排序 | G19四步宽度25/50/50/75%，总主FFN MAC50%，rank256额外计算 | 原20完整FFN1.546×；分离补充20 imaging降3.166% | R07既有内部例证，预算本身不是新机制 |
| [FFNDS P/N与逐位置证据](MECHANISM_REVIEW.md) S/ALG | 同候选输入整网反事实、历史输出与当前响应 | G19→G07→G08 传播分析、实际在线probe恢复 | 有符号交叉项、局部与视频排序可不同；诊断非加速。64/128、轮换与成片证据见[当前图谱](../EXPERIMENT_FINDINGS_ATLAS.md) | R06/R08；先有可执行近似，再以传播约束预算 |

主线基础参考继续保留旧审计中的 [Wan](https://arxiv.org/abs/2503.20314)、[DiT](https://arxiv.org/abs/2212.09748)、[Flow Matching](https://arxiv.org/abs/2210.02747)、[Rectified Flow](https://arxiv.org/abs/2209.03003)、[CFG](https://arxiv.org/abs/2207.12598)、[UniPC](https://arxiv.org/abs/2302.04867)、[DPM-Solver++](https://arxiv.org/abs/2211.01095)。这部分讲义引用不是竞争方法指标表；具体机制已由学习主线解释。

## 7. 拥挤度从作用重合而非论文数量产生

- R05：表示重构、token合并/恢复、动态时序、阶段预算均有直接先例（GRACE、DLFR-Gen、ADAPTOR、TAPE、PreSTP、PostDiff）。高拥挤；潜力仍最大，核心待区分是低维计算域能否在原模型同专家少步条件下由已知固定/动态信息与逐位置恢复构成，且运动与细节保真。
- R04/R03c/R10推广：一般Δ缓存、低秩与动态MLP宽度很拥挤（Chipmunk、ICC、RT-Lynx、E-DiT、DiCache等）；由输入信息来源推导的逐层紧凑坐标及非线性交互、真正执行缩窄有较明确的独立问题，但直接重合程度仍待全文检索。SliceGPT/Video-SVD提示跨层/子空间先例，不得宣称空白。
- SA交互：SVG、VSA、SPADE、SparsePR、ESTRA、GlanceAttn、Video-SVD表明多种机制和强性能前沿，非常拥挤。作为R05/R04的比较基础；不因51.54%理论MAC就盲设新稀疏注意课题。
- R06/R07/R08：ToCa/ProfilingDiT/DiCache/AutoTarget/SenCache/AlignCache 等重合度高，单独换重要性分数、阈值、步预算或在线probe意义有限。其价值来自为新的可执行算子提供可辨识信息和质量约束，避免把辅助策略的收益与被优化算子重复计入。
- R02b：精确固定文本K/V已经解决静态部分；query响应线性化与SparsePR/GlanceAttn存在明确邻接。窄交互计算范围，优先级低。
- R01/R02a/R03a/b：成熟工程或局部等价，优先作为基线/资产；R10首层实例虽直接重合未定位，作用域不足以优先。

本轮查询覆盖已出现R01–R10及高影响SA竞争索引，检索词包括 few-step solver-aware cache, video DiT token pruning/merging, dynamic latent frame rate, fixed text KV, dynamic column-sparse deltas, DiT dynamic MLP width, activation N:M sparsity, attention probe residual reconstruction, feature subspace/weight folding。未全面读完所有方法节和实验配置；特别是2026年新预印本、R10直接新颖性及少步D4同口径对比仍待核。未知拥挤度不是低拥挤度。当前暂停学习和实验。排序见 [优先队列](RESEARCH_PRIORITY_QUEUE.md)。

## G16/G17 · 第五讲的复用边界

[第五讲](05_CROSS_ATTENTION.md)区分视频间的信息传播与共同文本条件，[实验附录](05_CROSS_ATTENTION_LAB.md)复核投影与复用误差。下表把文献中的干预与可检验的结果对齐。

| 来源 | 作用位置与机制 | 效果及适用条件 |
|---|---|---|
| [ToMe，式 1](https://arxiv.org/pdf/2210.09461) | 在 softmax 前加 log 组大小，保留 token 重数 | 作者在 ViT 上报告吞吐提升，包含相似 token 的近似合并。这里仅将重数等式用于完全相同且可见的填充行，独立重放 5 种重数。 |
| [TGATE](https://arxiv.org/abs/2404.02747) | 图像扩散后段复用交叉注意力响应 | 作者观察后期响应收敛。本讲反例显示固定文本仍可改变响应，四步视频需要另测收敛点。 |
| [PAB](https://arxiv.org/abs/2408.12588) | 按注意力类型跨步广播输出，结合序列并行 | 论文报告跨三个模型最高 10.5×。该数字含系统方案，不能归因于单次文本 K/V 命中。 |

新的工程对照先固定同一专家与相同可见集合，分别计时全长、仅 K/V 复用、重复行折叠、两者合用。记录各步真实长度、最大输出误差、缓存字节与计时，保留完整去噪作为质量对照。

## 跨模型对照 · 谁能读谁，谁能把状态带到下一步？

| 模型及路径 | 来源和作用位置 | 对照时观察什么 |
| --- | --- | --- |
| [Wan2.2 I2V](05_CROSS_ATTENTION.md) | 视频自注意力先聚合，交叉注意力读取外部文字 | 保持本步状态，换映射后文字，核对首次差异在视频侧的位置 |
| [H3-Base-FL2VA](02B_H3_INPUT_AND_LOOP.md) | 音视频各有去噪时间表和采样器，模型在一次前向读两份状态 | 固定条件与视频，替换音频，分别查本步视频速度及下一步状态 |
| [H3 密集主干](05B_H3_SINGLE_STREAM.md) | 所有可见来源共用一次 Softmax，文字行跨层更新 | 改相同的视频候选名单，比较保留和恢复各来源总份额的音画差异 |
| [HunyuanVideo 原版 T2V](https://github.com/Tencent-Hunyuan/HunyuanVideo/blob/4eda9cb44c3be82a6b9c4261897cb6bd3cfb084e/hyvideo/modules/models.py#L161-L252) | 双流段已有联合读取，后段进一步共享参数 | 固定全局调制，在下一层入口仅恢复文字行，隔离中转作用 |

这些是可达性与干预设计。两类模型的请求与采样配置各有边界，速度和成片质量需要各自的配对实验。

