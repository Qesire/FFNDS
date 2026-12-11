# 阶段性文献清查（2026-12-11）

> 2026-12-12 更新：本文件作为上一轮历史台账保留。当前引用和排序优先使用[机制位点—文献—效果矩阵](MECHANISM_LITERATURE_MATRIX.md)及[研究机会优先队列](RESEARCH_PRIORITY_QUEUE.md)。新矩阵重新核对可得原文，区分读取与干预，补足计算覆盖和竞争态势；此前部分预印本原表本轮访问受限，未重新取得的数字仍仅作历史线索。

范围：本独立学习树已经提出的 R01–R10，以及会改变其排序的直接竞争工作。原仓库全量历史文献库保持原状；这次不是对所有历史论文的系统综述。优先级见 [RESEARCH_PRIORITY_QUEUE](RESEARCH_PRIORITY_QUEUE.md)，机制主线见 [MECHANISM_REVIEW](MECHANISM_REVIEW.md)。停止在 G13（首层 LN/AdaLN 到 QKV 入口），暂不展开后续机制或 GPU 作业。

## 1. 来源和验收口径

A = 本轮重新打开原论文摘要/会议页面；M = 已定位并检查原文 HTML 的具体方法/结果节（不等于逐行复现）；P = 作者项目/官方文档；S = 固定代码及仓库记录；X = 镜像摘要或访问有限；U = 尚未核对的旧链接/主张。不同级别分别记录。论文报告只用于理解方法和定位对照，不与 FFNDS 四步实测混成排名。每个性能数值注明比较器和类型；摘要没有给出的步数、GPU、画幅或指标标为待核，不补猜。直接引用为链接，所有文字是概括。

## 2. 主线必读（不参与研究机会竞争排序）

| 原文 | 验证 | 机制与边界 |
| --- | --- | --- |
| [Wan: Open and Advanced Large-Scale Video Generative Models](https://arxiv.org/abs/2503.20314) | A v2 2025-04-19 | Wan 家族 VAE、DiT、文本条件和生成框架；这份是 Wan2.1 时代报告，不能独自证明 Wan2.2 双专家实现。 |
| [Wan2.2 官方 model.py](https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/model.py)、[I2V](https://github.com/Wan-Video/Wan2.2/blob/main/wan/image2video.py) | S（此前读取） | A14B patch、图像条件、LN、时间调制、Q/K norm 和 RoPE；以固定运行审计约束 FFNDS。 |
| [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748) | A v2 | DiT latent patch 与计算规模；用于理解 AdaLN/Block 的原始背景。 |
| [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)、[Rectified Flow](https://arxiv.org/abs/2209.03003) | A | 前者学习条件概率路径的边缘速度场，后者研究 rectification 与路径直化；线性训练配对不保证生成轨迹直线。 |
| [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598) | A | 有/无条件预测合成；在冻结 D4 显式 CFG 关闭。 |
| [UniPC](https://arxiv.org/abs/2302.04867)、[DPM-Solver++](https://arxiv.org/abs/2211.01095) | A | predictor/corrector 与 guided diffusion 高阶积分；不能直接替代冻结蒸馏调度。 |
| [DMD2](https://arxiv.org/abs/2405.14867) | A | 分布匹配少步训练，不要求逐轨迹对应；冻结 D4 的具体训练配方尚未绑定原权重。 |

固定执行依据：[LightX2V@ed146db pre_infer](https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/networks/wan/infer/pre_infer.py)、[transformer_infer](https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/networks/wan/infer/transformer_infer.py)、[step_distill scheduler](https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/schedulers/wan/step_distill/scheduler.py)，[FFNDS 计算图 G0–G6](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/docs/98_端到端计算图与证据注解_20261025.md)。这些上游源码在上轮已读取；运行时 hook/量化适配仍以实际 profile 判定。

## 3. 按机制清查既有直接与邻接研究

| 分支 | 原论文/实现 | 证据 | 已覆盖的机制与性能口径 | 对当前研究的作用 |
| --- | --- | --- | --- | --- |
| R01/R02a/R03/R10 | [Partial Evaluation (1993)](https://raspi.itu.dk/people/sestoft/pebook/pebook.html) | P | 绑定静态输入、生成专门化残余程序 | 数学/编译概念根；不是 DiT 性能论文 |
| 同上/R04 | [Self-adjusting computation, TOPLAS 2009](https://doi.org/10.1145/1596527.1596530)（[馆藏摘要](https://ndl.iitkgp.ac.in/re_document/acm_dl/12345678_acm/20700)） | A（DOI 跳转受限） | 依赖图和记忆化传播更新 | 解释为何要找局部可更新结构；旧 PLDI DOI 本轮未核对，引用 2009 版 |
| R01/R03 | [FLUX productionizing diffusion II](https://a-r-r-o-w.github.io/blog/3_blossom/00002_productionizing_diffusion-2/index.html) | X | 页面标题可访问，正文未完整返回 | 旧链接作工程线索，不用于支撑具体性能或实现细节 |
| R02a | [Diffusers TextKVCache](https://huggingface.co/docs/diffusers/main/optimization/cache) | P | 文本 K/V 投影一次，现文档仅支持 NucleusMoEImageTransformerBlock | 精确复用已存在；Wan 实际路径和内存收益需确认 |
| R02b | [TGATE, Faster Diffusion via Temporal Attention Decomposition](https://arxiv.org/abs/2404.02747) | A v3 | 交叉注意力输出在后期趋稳 | 已覆盖跨步输出复用；不是固定 KV 的精确投影缓存 |
| R02b/R03 | [PAB, ICLR 2025](https://arxiv.org/abs/2408.12588)；[会议页](https://proceedings.iclr.cc/paper_files/paper/2025/hash/092c2d45005ea2db40fc24c470663416-Abstract-Conference.html) | A | 注意力输出差异的 U 型趋势，按类型广播；最高 10.5×，含分布式策略，摘要未提供该点精确比较配置 | baseline；Wan 全量时空注意力不等同三个分离 attention |
| R03c/R04 | [TeaCache, CVPR 2025](https://arxiv.org/html/2411.19108v2), §3.2–3.3、§4 | M | 时间调制输入差异经重标定估算输出变化与刷新；Open-Sora-Plan 4.41×，作者报 VBench -0.07% | 已覆盖状态与时间联合代理；单独展开各项并证明增益才是候选空间 |
| R03c/R06/R07 | [L2C, NeurIPS 2024](https://proceedings.nips.cc/paper_files/paper/2024/hash/f0b1515be276f6ba82b4f2b25e50bef0-Abstract-Conference.html) | A | 输入无关、时间相关的可学习 layer router；U-ViT-H/2 全步计算减量46.84%，缓存步93.68%，FID变化小于0.01 | 时间/层预算已成熟；不是逐样本在线观测 |
| R04/R08/R02b | [Chipmunk](https://arxiv.org/html/2506.03275v1), §3.1–3.3/§4 | M | attention/MLP 5–25% 激活解释70–90%跨步变化；voxel 重排、共享列稀疏与稀疏 gather kernel；HunyuanVideo 2.16×、FLUX.1-dev 1.41×；叠加全步缓存 Wan2.1 2.67× | 已有 FFNDS 严格复现；对照不能把叠加结果当 FFN-only |
| R04/R08 | [ICC, CVPR 2025](https://arxiv.org/html/2505.05829v1), §3.3–3.4/§4.3；[作者代码](https://github.com/ccccczzy/icc) | M | 缓存增量通过 channel-aware SVD/CA-CD 校正；DiT-XL/2 30步 vs 35步 DDIM：计算减45%，IS +12，FID增加<0.06，1.8×为理论比值；另在 PixArt-alpha 验证 | 已有 FFNDS CAL11/CD/4S 复现，保留原数值与终局运动差异 |
| R04/R08 | [TaylorSeer, ICCV 2025](https://arxiv.org/abs/2503.06923) | A v2 | 高阶有限差分外推；FLUX 4.99×、HunyuanVideo 5.00×（作者报告几乎无损）；DiT 4.53×下 FID 较前 SOTA 低3.41 | HHLL 每专家仅两次调用，纯同专家历史高阶差分资源不足 |
| R04/R06/R08 | [SenCache](https://arxiv.org/html/2602.24208v2), 2026-09-20 v2 §4, Table1 | M | noisy latent/timestep 对整网输出的敏感度，逐样本刷新；Wan2.1/CogVideoX/LTX，NFE/cache ratio 及 LPIPS/PSNR/SSIM | 状态与时间敏感度已有直接先例；局部 FFN/CA 方向、同预算探针和视频运动仍需区分；NFE 非 wall speed |
| R05a | [LTX-Video](https://arxiv.org/abs/2501.00103) | A | VAE 与 DiT 联合设计 | 训练式表示重构 |
| R05a | [GRACE](https://arxiv.org/abs/2610.10524)；[作者项目](https://cvlab-kaist.github.io/GRACE/)、[论文摘要](https://huggingface.co/papers/2610.10524) | P/X（arXiv直开失败） | base/residual latent、DiT feature alignment 与适配；Wan2.1 I2V14B 约32.8k→4.3k tokens，863→78s（11.1×），81帧、单A100 80GB、50步、CFG5、batch1、BF16、含AE，作者称匹配 VBench | 强直接竞争，但非冻结四步/免训练；旧记录中的此口径由作者项目复核 |
| R05b/R06 | [ADAPTOR, CVPRW 2025](https://doi.org/10.1109/CVPRW67362.2025.00632)；[IEEE摘要](https://xplorestaging.ieee.org/document/11147829) | A | 非均匀时空 token 预算；Open-Sora Plan 计算量 TFLOPS 减少2.85×，VBench质量报告 | 已覆盖按运动区域缩减 token；该数字不是墙钟 |
| R05b/R03b | [DLFR-Gen, ICCV 2025](https://mlanthology.org/iccv/2025/yuan2025iccv-dlfrgen/) | A（会议文献索引） | 去噪/重加噪后 latent frame merging、动态帧率、DyRoPE，报告 up to3× | 比直接删除帧成熟；D4 只有少量时间步供压缩与恢复 |
| R06/R07 | [AdaCache](https://arxiv.org/abs/2411.02397) | A v2 | 逐视频缓存调度与 MoReg；Open-Sora 720p/2s，最高4.7× | 运动感知计算预算已有覆盖 |
| R06 | [ProfilingDiT](https://arxiv.org/abs/2504.03140) | A v2 | 识别动态前景与静态背景的差异；Wan2.1 2.01×（作者报告） | 前背景敏感区域不是新颖性；当前层有限观测的方向/邻边约束仍可研究 |
| R06/R09 | [Motion-Aware Caching for Efficient Autoregressive Video Generation](https://arxiv.org/abs/2605.01725) | A v2 | AR chunk 内细粒度 motion-aware cache | AR 任务不同，不直接当 Wan 双向 FFN baseline |
| R07 | [Align Your Steps](https://arxiv.org/abs/2404.14507) | A | solver/model/data 特定采样坐标优化 | 调度重设计，不等同固定 D4 的 FFN 预算 |
| R08/R09 | [FasterCache, ICLR 2025](https://arxiv.org/abs/2410.19355)；[项目](https://vchitect.github.io/FasterCache/) | A/P | 历史差分加权外推及 CFG 同步差模/频率校正；Vchitect-2.0 1.67×、作者称质量相近 | R09 直接覆盖；D4关闭显式CFG，R08历史需求单独考虑 |
| R08/R09/R07 | [AlignCache](https://arxiv.org/abs/2610.16545), 2026-10-12；[可访问摘要](https://www.alphaxiv.org/abs/2610.16545)；[代码](https://github.com/jiangjyjy/AlignCache) | X | 分阶段阈值、CFG 输出反事实反馈、EMA校准和方向幅值门控 | 直接相邻；不能把 CFG 输出误差等同最终 RGB 质量；原文/指标尚待核，降低通用闭环阈值方案的新颖性判断 |

## 4. 本轮补充、改变排序的文献（优先读）

| 文献 | 级别 | 可利用的信息与机制 | 数值及比较范围 | 对研究枝的约束 |
| --- | --- | --- | --- | --- |
| [AutoTarget, 2026-10-02](https://arxiv.org/abs/2610.03577), §3.2 Prop.1, §4/Table1–2；[代码](https://github.com/wali1024-offical/AutoTarget) | M（可访问原文段落） | 固定模型、solver、复用表，校准选择缓存张量；Euler 固定速度/干净端点/噪声端点可在共同锚点后等价，缓存旧步长位移则一般不等价 | FLUX.1-schnell 4步：cache-only 1.289×，ImageReward0.886/CLIP28.376；HunyuanVideo CFG蒸馏20步231.5→150.4s，cache-only1.539×，VBench total75.5→78.9；7.55×含原50步参照 | R07/R08 首要新对照。单独提出 solver-aware cache target、端点等价或预算不够；FFN 内部的源依赖与逐位置恢复另行判别 |
| [CalibCache, 2026-11-18](https://arxiv.org/abs/2611.25296) | A（摘要，HTML直开失败） | 一对 full/cache 轨迹离线拟合二阶差分校正，低成本应用 | 20步FLUX.1-dev N=5：LPIPS 0.563→0.429（相对TaylorSeer），相对 full-compute 去噪2.86×；DiT-XL/2 FID16.39→10.37 | R04/R08 新竞争：校准变化而非历史值；D4 单专家只有一对，跨层/实时信息能否替代历史差分 |
| [ToCa, ICLR 2025](https://arxiv.org/abs/2410.05317) | A（会议页） | token 对缓存的异质敏感性，层/类型/深度预算 | OpenSora2.36×、PixArt-alpha1.93×，作者称质量几乎不变 | R06 不应只做 token importance；需围绕真实功能方向和恢复能力 |
| [TokenCache](https://arxiv.org/abs/2409.18523) | A | 学习 token importance、block 选择及两阶段轮换 | 当前摘要无可核定数值 | R06/R07 直接邻接 |
| [DuCa](https://arxiv.org/abs/2412.18911) | A（原文部分） | aggressive/conservative 交替缓存、token-wise V caching、误差恢复 | 本轮未提取完整数表 | R06/R08，校正早期缓存误差已是既有机制 |
| [PostDiff, ICCV 2025](https://arxiv.org/abs/2508.06160)；[会议索引](https://mlanthology.org/iccv/2025/du2025iccv-fewer/) | A | 比较减步数与降低单步成本；混合分辨率和模块缓存 | 本轮仅摘要与会议元数据，未审全文数表 | R05/R07 应把表示域/每次调用/步数三个轴分开 |
| [Chorus, 2026-04-06](https://arxiv.org/abs/2604.04451) | A（摘要） | 跨请求相似 latent 的全量/区域复用 | 工业4步蒸馏作者报告 up to45% speedup，指标口径待全文 | R01a 若扩展到相似请求而非完全相同条件，就进入这个近邻领域 |
| [PreSTP, 2026-11-05](https://arxiv.org/abs/2611.07551) | A（摘要） | 用早期 clean estimate 发现跨帧静态与跨步提前收敛 token；last-computed-value恢复 | AR 5s 1.52–3.20×，30s最高1.96×，VBench-Long作者报告改善 | R05b/R06 可迁移先验，但 AR 与 Wan A14B 双向结构不同 |

## 5. R10 与 R02b 的专门排查

查询词包括 diffusion transformer first block patch embedding layer normalization QKV folding, low-rank input subspace projection composition, cross attention incremental query fixed text K/V cache, few-step solver-aware cache, token-wise feature caching。R10 在本轮可获取资料中未找到直接给出相同的 Patch–LN 二次型–AdaLN–QKV 精确合成；部分求值与线性组合属于经典知识，不能宣布论文创新。其优先级由整网覆盖和可扩展性决定，而非只看局部39.38×。
R02b 的固定 K/V 直接等价缓存已由成熟实现覆盖；TGATE/PAB/Chipmunk/ICC 等覆盖 output reuse、变化列稀疏或低秩校正。固定文本响应的 Jacobian/割线结合少量当前真实 query 是待比较构造，需进一步全文检索。不能把 softmax 导数恒等式当成省算证明。

## 6. 文献核验收口与未决项

本次以已提出的机会为全集做定向清查，不扩展到尚未学习的 attention/FFN 论文全集。2026年若干工作仅为预印本/摘要；GRACE/AlignCache 的 arXiv 直开受限，分别用作者项目/镜像记录，并保留全文待核。旧 FLUX 博客正文、LightDiffusion-Next 实现报告、S2V 分组细节和 LightX2V main cache 文档未逐项重新读取，先作为低优先工程线索，不用它们判定新颖性。文献指标非本地测量，未完整提取全部实验表的项目不填空猜值。源代码/运行/历史结果见 [机制回顾](MECHANISM_REVIEW.md)。下一轮用户要求恢复主线时再按计算节点深化，不自动启动研究作业。
