# Wan 机制学习与研究树：01 输入、条件与表示（G00–G03）

日期：2026-12-11。目标是从真实计算图产生研究问题，将数学结论、外部文献和 FFNDS 实证分开维护。本树服务认知与研究探索；本次文献检索和静态推导没有改变 ACTIVE、部署默认值或生成作业。

## 根：实际计算对象

[历史端到端计算图 G0/G1](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/docs/98_端到端计算图与证据注解_20261025.md)；[现行方法](../../tools/ffnds_fourstep/README.md)；[官方 Wan2.2 model.py](https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/model.py)；[Wan 技术报告](https://arxiv.org/abs/2503.20314)。

主线：随机 latent / 首帧 VAE 条件 / 文本 UMT5 / 时间 → Patch、text、time embedding → [02 Flow Matching 与采样](02_FLOW_MATCHING_AND_SAMPLING.md) → Block → Attention → FFN → 读出 → 更新 → 解码。
A14B 的 I2V：16 动态通道 + 4 mask + 16 图像条件通道，T2V：16 动态通道；输出均为 16 通道。81 帧、464×832：latent 16×21×58×104，patch (1,2,2)，N=31668，d=5120。研究时明确视频潜时间 tau、去噪时间 sigma、层 ell、专家 e。

## 从这里已经能够推导哪些研究机会？

本阶段已收口；[机制回顾](MECHANISM_REVIEW.md)、[文献清查](LITERATURE_AUDIT_20261211.md) 与 [机会优先队列](RESEARCH_PRIORITY_QUEUE.md) 是当前统一入口。

[共同根：信息依赖分解](03_INFORMATION_DEPENDENCY.md)将本讲的静态/动态仿射分解延伸至 LayerNorm、AdaLN 与第一层 QKV，导出 R10。

[完整研究机会与独立文献初查](RESEARCH_OPPORTUNITIES.md)保留本讲所有机会：静态首帧/VAE 与文本、mask 秩一表示、Patch 静态分解、Text MLP 与 K/V、时间去重和 RoPE、动态差分子空间、条件敏感度与计算域。2026-12-11 后续通过 GitHub 重新读取固定 LightX2V pre_infer、cross-attn 与调度器源码，已在该文登记新证据。

## 独立研究枝

### R01 — 静态条件仿射分解（G03）
ALG：按 patch 展平，R_s = X_s W_x^T + M W_m^T + Z_I W_i^T + b。固定专家/图像/mask/布局时，后 3 项固定；同专家跨步差为 (X_s'-X_s) W_x^T。BF16 浮点执行需单独验收。
成本：N=31668、d=5120、动态宽64、静态宽80，单次节省 N*d*80=12.9712 G MAC；完整 BF16 静态项约309.26 MiB/专家。HHLL 四步仅两次命中，节省约25.94 G MAC，约为全四步FFN主MAC的0.0036%。此比例非墙钟实测。候选优先级：较低；抽象迁移价值高。
文献/实现：[FLUX 生产级预计算案例](https://a-r-r-o-w.github.io/blog/3_blossom/00002_productionizing_diffusion-2/index.html)，[官方 Wan patch embedding](https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/model.py)。检索尚未定位专门以 Wan I2V patch 静态投影为主贡献的论文；新颖性未审定。
问题：静态条件是否能在更大矩阵、注意力及低秩算子中分解？固定计算是否值得存储？

### R02 — 文本状态与 Cross-Attention（G03/G16）
SRC/ALG：官方 WanCrossAttention 的 q=norm_q(Q(x)), k=norm_k(K(context)), v=V(context)。固定专家、层、文本、数值路径，K/V 不依赖 x_s；注意力输出仍依赖动态 Q。L=512、d=5120、40层、BF16：K/V缓存400MiB/专家，复用一次省投影约1.074T MAC（忽略归一化/搬运；实际 text length 及 runtime 已有缓存需核对）。四步中两个专家分别管理。
文献：[Diffusers TextKVCache](https://huggingface.co/docs/diffusers/main/optimization/cache) 是固定 K/V 投影缓存；[PAB, ICLR 2025](https://arxiv.org/abs/2408.12588)、[TGATE, TMLR 2025](https://arxiv.org/abs/2404.02747) 是近似复用 attention 输出；二者不同。[FasterCache](https://vchitect.github.io/FasterCache/) 也研究 CFG 分支冗余。
问题：固定 K,V 的 softmax(QK^T/sqrt(d_h))V 是否能用当前位置锚点、JVP/割线及少量当前查询估计增量？需要计入 K/V 容量、动态 Q、softmax 非线性与原生运行。
状态：数学结构已定位；冻结 LightX2V 版本的具体 cache 实现未直接取得；不宣称新增实现或加速。

### R03 — 时间与坐标条件（G03/G12）
SRC/ALG：Wan 共享 timestep MLP 及 block-specific modulation bias；固定模型/时间表时可预计算 time embedding、六组调制及固定 grid 的 RoPE 频率/旋转因子；RoPE 坐标与去噪时间不同。时变 gate 及 norm 后动态乘加仍依赖当前状态。复用粒度可由实际 scalar/expanded timestep 表示决定。
文献：[Wan report](https://arxiv.org/abs/2503.20314)，[TeaCache CVPR 2025](https://arxiv.org/abs/2411.19108) 通过时间调制输入估计输出变化，[Learning-to-Cache](https://arxiv.org/abs/2406.01733) 学习按层与时间选择缓存。
问题：时间调制是否能给跨步 FFN 变化提供更便宜的先验或路由信息？共享时间特征和真实层响应必须区分。

### R04 — 动态 latent / activation 差分（G03/G08/G19）
ALG：同专家 R_s 的差分精确，dense 差分投影自身没有降低 GEMM 形状。要省算需低秩/稀疏/共享支持，或由较便宜的状态直接构造增量。跨专家权重变化须单独处理。
文献：[Chipmunk](https://arxiv.org/abs/2506.03275) 动态列稀疏增量；[TaylorSeer ICCV 2025](https://arxiv.org/abs/2503.06923) 历史有限差分外推；[SenCache 2026](https://arxiv.org/abs/2602.24208) 对 latent 和 timestep 的输出敏感度；[Rectified Flow](https://arxiv.org/abs/2209.03003) 轨迹几何。
内部证据：[严格 Chipmunk/ICC 复现](../../reports/20261117/ffnds_strict_reproduction/README.md)；[逐位置锚点联合读出](https://github.com/Qesire/FFNDS/blob/2c4aa753761194994ee25ea8caba76a29445912d/reports/20261121/anchored_video_experiments/outputs/FFNDS_anchor_scale24/保留锚点方法总结.md)；[现行证据](../EXPERIMENT_FINDINGS_ATLAS.md)。
问题：由浓缩输入/当前观测得到的增量相较历史外推，何时能够保留同一时空位置与邻域的差模变化？四步同专家只有两个调用，纯历史高阶差分的在线样本不足，需要新的观测、离线先验或模型结构。

### R05 — 改变表示空间（G00/G03）
N 是主干计算域：FFN MAC 随 N 线性、full attention score/value MAC 随 N 二次。减少 N 的方式分为 VAE/patch 表示重设计、层内 token reduction、latent 时域压缩。文献：
- [LTX-Video](https://arxiv.org/abs/2501.00103)：高压缩 VAE，把 patchify 提前至 VAE，并由 decoder 负责末端细节。
- [ADAPTOR, CVPRW 2025](https://doi.org/10.1109/CVPRW67362.2025.00632)：按运动信息分配 token，Open-Sora Plan 上报告 2.85× TFLOPS 降低（非墙钟）。
- [DLFR-Gen, ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/html/Yuan_DLFR-Gen_Diffusion-based_Video_Generation_with_Dynamic_Latent_Frame_Rate_ICCV_2025_paper.html)：动态 latent 帧率、时间位置适配。
- [GRACE, 2026-10-07 预印本](https://arxiv.org/abs/2610.10524)；[项目](https://cvlab-kaist.github.io/GRACE/)：在 Wan2.1-I2V-14B 报告 8× token reduction、11.1× latency speedup；作者摘要报告 480×832×81、8× token reduction 和 11.1× latency speedup；涉及 VAE 训练与 DiT 适配，非四步 FFNDS 同口径。具体步数、CFG 与硬件以后续全文核对为准。
问题：在保留输出坐标、运动及细纹理的前提下，何时能压缩计算域？该分支独立于 FFN-only 省算。

### R06 — 条件/空间/阶段敏感度（G03/G12/G19/G08）
文献：[ProfilingDiT ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/html/Ma_Model_Reveals_What_to_Cache_Profiling-Based_Feature_Reuse_for_Video_ICCV_2025_paper.html) 根据前景/背景偏好及阶段变化进行缓存；[SenCache](https://arxiv.org/abs/2602.24208) 用输入扰动敏感度估计缓存误差；[TeaCache](https://arxiv.org/abs/2411.19108) 使用 timestep-conditioned 输入变化代理。
内部证据：[现行发现图谱](../EXPERIMENT_FINDINGS_ATLAS.md) 的 64/96/128 点、轮换布局与局部/成片关系。
问题：从首帧、prompt、当前 latent 或已有 attention 中识别需要精确更新的区域及方向，配合固定同预算 probe 对比；不可读取未来 Dense 视频来作在线选择。
状态：条件依赖与相关文献已登记；尚未建立跨源的可靠敏感度预测器。

## 更新约定
每枝记录根计算节点、可见信息时点、严格恒等式、近似目标、引用、作者实验口径、FFNDS 既有证据、待判别问题、计算/存储代价。文献条目为定向初筛，不代表全部全文复核；论文指标为作者报告。推导和实测单独登记，不启动生成。