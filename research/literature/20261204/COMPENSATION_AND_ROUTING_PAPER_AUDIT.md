# 注意力补偿与预算分配论文：描述、质量与加速指标核验

核验日期：2026-12-04。范围为附件涉及的 ALLOT、DecoupAttn、InstaGen、Token2Tile、SparsePR、SVG2、SVG-EAR、PISA 及相关综述，共 9 篇。本文核对作者报告与原始实现；没有重跑生成实验。

配套数据：[compensation_papers.json](compensation_papers.json)保存论文身份、指标定义、标准与分片入口；每篇配置、数值与claims完整保存在[raw_tables/compensation](raw_tables/compensation)。本组351条结果、55个配置已并入[RESULT_ROWS.csv](RESULT_ROWS.csv)、[CONFIGURATIONS.json](CONFIGURATIONS.json)和[METRIC_REGISTRY.csv](METRIC_REGISTRY.csv)。DecoupAttn官方Table1/2原始JSON完整保存在[decoupattn.json](raw_tables/compensation/decoupattn.json)的source_files，含方法、标准差与汇总。

## 1. 核验结论

这组论文均能核实身份，附件主要问题是范围、目标函数、计时口径与因果强度。直接对应四步 Wan 的是 DecoupAttn；ALLOT 和 InstaGen 的主要实验为 50 步；Token2Tile 的少步表是 8 步蒸馏 H3。不能把它们的多步或多卡速度放入同一个“四步 Wan 实测”栏。

“最终潜变量 L2 直接优化”的描述需要改写。ALLOT 的实际轨迹校准量是最终解码视频的像素 MSE；DecoupAttn 用最终 latent MSE 标定局部误差的传播敏感度，然后优化可分的加权局部代理。它们都没有精确优化完整采样轨迹的全局终端损失。局部/终端代理不等于运动与审美质量，是合理的审计问题；但目前材料不足以判定这两篇论文已被用户的内部 47/50 与 6/50 反例证伪。

“已有工作只报 PSNR/VBench 汇总，代理错配与运动问题完全没有被触及”也不成立。ALLOT 本身研究局部误差与最终视频误差排序错配，并比较 MSE、LPIPS、DISTS 校准；DecoupAttn 有逐维 VBench、动态程度、分组尾部结果及失败样例；Token2Tile 有逐维指标与盲评；综述专节讨论局部近似到轨迹稳定性的断裂。可以保留的较窄问题是：这些材料中尚未找到与本项目完全同口径的四步双专家、逐片光流方向误差和联合通过率验证。

## 2. 书目身份与版本

| 方法 | arXiv / 已读版本 | 日期 | 原始来源与定位 |
|---|---|---|---|
| ALLOT | 2610.29441v1 | 2026-10-21 | [原始论文](https://arxiv.org/html/2610.29441v1)；Sec4–5; Tables1–4; AppendicesA,E–K |
| DecoupAttn | 2611.05917v1 | 2026-11-04 | [原始论文](https://arxiv.cnoctave.top/pdf/2611.05917)；Secs4–5; Tables1–2,4–5,7,27–35; code |
| InstaGen | 2611.08610v1 | 2026-11-05 | [原始论文](https://arxiv.cnoctave.top/pdf/2611.08610)；Secs3–5; Table1; Figures4,6 |
| Token2Tile | 2611.17930v1 | 2026-11-13 | [原始论文](https://arxiv.cnoctave.top/pdf/2611.17930#page=2)；Secs3–4; Tables1–3,A1,A4–A6; AppendixB |
| SparsePR | 2608.18484v2 | 2026-09-27；首发 2026-08-19 | [原始论文](https://arxiv.org/html/2608.18484v2)；Sec4–5; Tables1–4; AppendicesA–D |
| SVG2 | 2505.18875v4 | 2026-04-30；首发 2025-05-24 | [原始论文](https://arxiv.org/html/2505.18875v4)；Sec5; Table1; AppendicesB–E |
| SVG-EAR | 2603.08982v2 | 2026-07-05；首发 2026-03-09 | [原始论文](https://arxiv.org/html/2603.08982v2)；Secs4–5; Table1; AppendixD |
| PISA | 2602.01077v5 | 2026-11-21；首发 2026-02-01 | [原始论文](https://arxiv.org/html/2602.01077v5)；Secs3–4; Tables1–2; AppendicesC–E |
| 综述 | 2611.21029v1 | 2026-11-16 | [原始论文](https://arxiv.org/html/2611.21029v1)；SecsIV,VI–VII; TablesV–VI |

完整作者名单在 JSON 的 `papers[].authors`；此处不把预印本自动标为会议录。PISA 的 arXiv v5 作者备注称 NeurIPS 2026 已接收，会议原站未在本分项独立复核。SVG2 采用 v4 作者列表，旧版作者名单不可不加说明混用。

### 必须修复的书目条目

- InstaGen 补齐 `arXiv:2611.08610`。
- SparsePR 补齐 `arXiv:2608.18484`。2026 年 8 月 19 日是首发，9 月 27 日是 v2；附件中的 8 月/9 月可以用版本解释。
- SVG-EAR 是 `arXiv:2603.08982`；`2602.01077` 属于 PISA。应分成两条文献。
- 综述补齐 `arXiv:2611.21029`。

## 3. 机制与目标函数应如何表述

### 3.1 ALLOT：最终像素误差校准的预算代理

令单元为层与步 `(ℓ,s)`。单层稀疏产生的单步 velocity prediction MSE 是 `e_hat_ℓ(t_s,b)`；只在一段窗口稀疏的最终解码视频像素 MSE 为 `M_k`。其实际优化为：

\[\min_{b_{\ell s}}\sum_{\ell,s}w(s)\widehat e_\ell(t_s,b_{\ell s})\quad\text{s.t.}\quad\sum_{\ell,s}r(b_{\ell s})\le C,\qquad w(s)=\frac{M_k}{\sum_{(\ell,s)\in\Omega_k}\widehat e_\ell(t_s,b_0)}.\]

`r(b)` 是实测注意力延迟。最终 latent 一阶扰动只是动机；实际 gain 含 latent 到像素的变换。论文承认单元误差加性、层间可分等近似，代理更适合预测排序。它还将原始 threshold 接口转换为 density cutoff，保留 ranking/kernel 但移除了原有 per-head/per-input 自适应；“只替换分配”须按这个定义理解。[来源：Sec4 与 AppendixE](https://arxiv.org/html/2610.29441v1)。

### 3.2 DecoupAttn：传播敏感度乘局部失真的代理

局部选项误差先经输出投影 `W_o,h` 测量为 `ε_u`，再用真实稀疏注入引起的最终 latent MSE（减去 dense 数值 floor）标定分组敏感度 `J_u`。规划器最小化 `Σ_u J_u w_u ε_u(option)`，同时控制实际密度。它并非直接求解完整终端 L2 的精确全局最小值。`Reassign Cache` 将键重分配到缓存质心，每次仍用当前 K/V 重新计算簇统计；精确位置块与语义补偿簇通过计数关联。[论文 Sec4.2、AppendixA.7/A.10](https://arxiv.cnoctave.top/pdf/2611.05917)；[官方实现](https://github.com/YJLi-new/DecoupAttn)。

残差抵消理论讨论一轮 attention 内的补偿块，不是跨去噪步的误差内积。其条件包括固定块选择与随机置换等独立性；实测 coherence κ 从 4.69/5.03/10.37 降到 1.61/1.65/2.69，仍非全部精确抵消。不能与附件跨步 `cos=0.832` 直接对立。

### 3.3 InstaGen、Token2Tile 与 SparsePR 不是同一种“去质心”

InstaGen 对尾部实际 keys 进行组共享重要性采样。逆 inclusion probability 权重使注意力分子与分母的求和估计分别无偏；最终输出是二者的比值，不能据此宣称输出向量无偏，更不能声称“保留无偏尖锐运动向量”。[Sec4](https://arxiv.cnoctave.top/pdf/2611.08610)。

Token2Tile 保留 per-query 的质心尾部补偿：在在线保 logit 的低秩空间里选择 key clusters，query cluster 执行成员选择的并集，未选簇仍用每个 query 自己的 centroid logits、簇大小和值和贡献到统一分子/分母。低秩投影优化 `||QKᵀ−QP_qP_kᵀKᵀ||²_F/N²`，并不是最终视频 L2 目标。[Sec3，Eq3–7](https://arxiv.cnoctave.top/pdf/2611.17930#page=2)。

SparsePR v2 的修复是当前 attention call 内 64 个精确 probe 的加权仿射 ridge 拟合：

\[B_\lambda=\arg\min_B\|W^{1/2}(\bar R_\mathcal P-\bar X_\mathcal P B)\|_F^2+\lambda\|B\|_F^2,\qquad\widehat O_i=O_i^{sp}+\mu_R+\bar x_iB_\lambda.\]

默认不做 residual SVD、输出子空间截断或 norm cap；预测自然处于中心化 probe 残差的张成空间，但这与显式输出 rank 截断不同。v2 的 K/V 分组特征只用 keys 对 sampled queries 的响应；values 进入 routing score，不进入聚类特征。官网仍含“value-aware / low-rank probe-residual subspace”的简写，应以 v2 正文为准。[Sec4，AppendixA.3/B.1/B.3/C.2](https://arxiv.org/html/2608.18484v2)。

### 3.4 SVG2、SVG-EAR 与 PISA

SVG2 独立聚类 Q/K，按 centroid top-p 估计保留注意力质量，再执行变长块；SVG-EAR 加入 error-aware 路由和参数无关的 centroid 补偿；PISA 使用块零阶项与全局一阶 Taylor 统计，并通过 covariance 信息修正路由。它们的理论误差对象、normalizer 假设和近似粒度均不同，应作为三个对照记录。[SVG2](https://arxiv.org/html/2505.18875v4)、[SVG-EAR](https://arxiv.org/html/2603.08982v2)、[PISA](https://arxiv.org/html/2602.01077v5)。

## 4. 与附件最相关的速度—质量配对

| 论文 / 配置 | 方法 | 速度范围 | PSNR / SSIM / LPIPS | 同行任务质量 |
|---|---|---|---|---|
| Decoup，Wan2.1 4步480p81帧 | SVG-EAR → Decoup | DiT 0.67× → 1.06× | 22.95/.858/.074 → 24.70/.889/.057 | 六维均值 .8675→.8673；dynamic .5312→.5312 |
| Decoup，Wan2.2 4步480p81帧 | SVG-EAR → Decoup | DiT 0.66× → 1.07× | 18.12/.614/.218 → 18.43/.634/.202 | 六维 .8634→.8639；Aesthetic .6759→.6718 |
| InstaGen，Wan2.1-14B50步720p81帧 | SVG2 / SVG-EAR / Insta importance8+8warm | E2E 1.53× / 1.48× / 1.65× | 22.38/.749/.167；23.55/.827/.126；24.61/.871/.083 | 四项逐维见主表；三个速度不共用一个baseline名 |
| Token2Tile，WanT2V，8H200，81帧 | SOL → Token2Tile b2.5% | E2E 1.417× → 1.538× | 22.70/.800/.137 → 27.48/.899/.064 | SC97.46→97.52；AQ58.99→58.94 |
| Token2Tile，WanI2V，同硬件 | SOL → Token2Tile b2.5% | E2E 1.411× → 1.516× | 25.63/.836/.100 → 30.26/.910/.054 | SC94.29→94.39；AQ59.80→59.84 |
| Token2Tile，8步H3 LightX2V，4GPU | Token2Tile T2V / I2V | DiT1.17×/1.14×；E2E1.11×/1.09× | PSNR35.57 / 35.02；其余NR | 不得改写成4步Wan |
| Token2Tile，8步H3 HyperFlow，4GPU | Token2Tile T2V / I2V | DiT1.16×/1.13×；E2E1.06×/1.03× | PSNR30.53 / 30.71；其余NR | 同一模型自身Dense为参考 |
| SparsePR，Wan2.2-I2V，1H100 | SVG-EAR → SparsePR | E2E1.61× →1.80× | 29.75/.921/.086 →30.66/.907/.044 | IQ.680→.687；SC.970→.973；SSIM下降 |
| SparsePR，CosmosPredict2.5-14B | SVG-EAR → SparsePR | E2E1.10× →1.51× | 25.54/.908/.062 →26.33/.942/.068 | PBench77.76→77.75；LPIPS变差 |
| ALLOT，Wan1.3B50步480p81 | XAttn default → ALLOT | E2E均1.24×，148.7→148.6s | 18.14/.659/.268 →25.37/.835/.106 | VBench70.27→71.24，dense72.35 |
| PISA，Wan14B720p | SVG2 → PISA | E2E1.77× →1.91× | 22.92/.796/.121 →22.69/.787/.124 | IQ66.97→67.88；AQ61.92→63.38；相似性略差但任务分更高 |

上表的统计均来自各论文内部配对，不能跨行比较绝对速度排名。未列出的主表基线与质量分项均在结构化表中。特别是 PISA 与 SparsePR 的部分行清楚显示：更高速度、PSNR、SSIM、LPIPS、美学可能并不同向；应记录整个向量。

### DecoupAttn 真正全流程的额外开销

Table 27 是独立计时实验：1×H800、batch1、BF16，五次交错运行中位数。Wan2.1 Dense→Decoup 的 DiT 为 13.649→12.908 秒；完整生成（encoder+DiT+VAE+transfer）为 16.399→15.658 秒，即约 1.047×。峰值 allocated memory 35.9→59.4 GiB；显存测量采用单方法进程且预计算文本嵌入，必须保留这一口径。不能把此处数值与附件 `~13 GiB` 的低噪 Compact 配置直接排序。离线校准与计划求解另计，不在主表 speedup 中。[Table27/30](https://arxiv.cnoctave.top/pdf/2611.05917)。

## 5. 指标与标准

质量记录分四类：相对 dense 的 PSNR/SSIM/LPIPS/DISTS，VBench 逐维/任务分，attention/logit 层误差，人工或真值指标。加速记录分为 kernel、完整 attention operator、DiT 和完整请求四个 scope；显存区分 resident workspace/state 与整个生成 peak allocated。JSON 和 CSV 同时保留原数值、单位、升降方向与上下文，不合成为一个“质量不降”布尔值。

| 方法 | 原文标准 / 配置约束 |
|---|---|
| ALLOT：win/tie/loss | atmatched/fastertime,win iff pairedPSNR95%tCI lower>0 AND meanLPIPS lower;loss iff upper<0 ANDmeanLPIPShigher;else tie;VBenchexcluded；AppendixA.1 |
| ALLOT：matchedwallclock | method≤1.01×baselineper-videomedian; includesencoding+DiT+VAE; eachpipelineownDense；AppendixA.2 |
| ALLOT：calibration | 4OpenVidrealvideos×8densities×9noiselevels;8trajectoryprompts;10five-stepwindows b.30;50UniPCsteps CFG5;offline~6/17/23GPUh, Wan2.2 26+6.5GPUh;resolve~4sCPU；Sec5.1/F.6/K.4 |
| DecoupAttn：densityaccounting | target.200 band.195–.205;allcomputedpadded128×96blocks; denseunitsone;baselinesat.20orofficialhigherminimum (Wan2.2SVG2.225/EAR.224)；Table4/AppendixC |
| DecoupAttn：planconstants | densityoptions.05,.10,.15,.20,.30,.45 plusDense/CompOnly;C880;kmeans10;firststep/layerdense;blockranking16clips;distortion/J4clips;seed1000；Table4/codeconstants |
| DecoupAttn：reassignment / speedguard | staleness threshold1dB;Smax densefallback threshold1.10 (paperexperimentsdoNOTapplyspeedcheck);shapevalidationdecisiongap.1dB；AppendixB |
| DecoupAttn：uncertainty | Table1 perclipmeans+SD;Table6 pairedablationΔmean±SD &wins/8;Fig4 bootstrap95%;notallreported±areSE/CI；Tables1,6/Fig4 |
| InstaGen：warmup/density | E+S=sparsecallkeyshares;overall density counts first30%steps+3%layersdense;50UniPCsteps flowshift5 CFG5;22prompts singlefixedseed；Table1/Sec5 |
| Token2Tile：budget vs density | b=per-querykeyfraction;ρ=Σquerycluster\|Q_a\|Σselectedkeycluster n_c/N²;wholeclusters+unionsinflateρ; R4default/R1eightstep;d128→r32;Ck2048;Cq≈N/128；Sec3Eqs3–7 |
| Token2Tile：matchedbaselinepolicies | SOL/SubBlock10denseprefixcalls vsToken12;keepingall12boostsbaselineH3PSNR1.2dB;doNOTclaimstrictmatchedwarmupunlesscontrolled；AppendixB |
| Token2Tile：uncertainty/human | video95%CI uses5000promptbootstrap;human95%CI bootsraters;score=win+.5tie;ratersincludeauthor;ablationtieΔPSNRwithin.1dB；AppendixB/A1/A16 |
| Token2Tile：kernelaccounting | CUPTIdurationsums includeallGPUrouting/structurekernels excludehost;1refresh+3reuse mean;actualkernelqualityvsFP32dense;same-maskFlashInfercomparisonseparatefromwholecall；AppendixB/A4/A6 |
| SparsePR：executeddensity | ρ_exec=ρ_route+M/Nq;M64 exactprobes recomputationscount;target22% exceptNano26%;realized21.92/21.97/22.14/25.96%；Sec4.3/AppendixB.3 |
| SparsePR：fitconfiguration | Cq300/Ck1000,rK48/rQ64;querysample2048/head;kmeans25/2max,tol1e-4;λ1;defaultoutputtruncationNone;RMSfloor1e-6；TableC.1 |
| SVG2：warmup/kernel | first30%stepsdense;Cq100/Ck500;H100CUDA12.8;13%pairworkcapturing95%attentionmass isdiagnostic,notguaranteeallgenerationmetrics；Secs3,5 |
| SVG-EAR：EARnormalizer | boundassumesnormalizerstability;measuredaveragerelativeZchange4.18%;50samples;50stepswith10dense；Secs4–5/AppendixD |
| PISA：sparsity | ratioofapproximatedblocks,notzeroedblocks;kernel64×64;benchmark12.5%density at32K gives3.5×FA3;fasterifdensity<50%for≥8K or<30%for4K underreportedH800shape；Sec4.1–4.2 |
| 综述：pairedqualityandefficiency | samecheckpoint,input,seeds,sampler,steps,hardware,precision,resolution,frames;logicaldensity/actualkernel/E2E/peakmemorydistinct;includeoverheads;composedspeedupsnotautomaticproducts；SecsVI–VII |

“阈值”不等于文献给出的普适验收门槛：绝大多数论文没有 PSNR 必须多少 dB、美学必须几分的统一要求。ALLOT 的统计胜负、Token2Tile 的消融 tie 和 Decoup 的密度/重分配阈值属于其具体实验协议；应与用户拟定的联合通过率分别保存。

## 6. 附件说法逐条判定

| ID | 判定 | 应替换的结论 | 原文定位 |
|---|---|---|---|
| ALLOT-1 | 需纠正范围 | 主试验全部50步；鲁棒性另测30步。Table2九项为四pipeline在多模型/分辨率的六胜三平，不能写成九种4步配置。 | [Sec5.1,Table2,AppendixK.4](https://arxiv.org/html/2610.29441v1) |
| ALLOT-2 | 需精确化 | Cell probe是单层稀疏引起的单步velocity prediction MSE；w由稀疏window最终解码视频pixel MSE / cell误差总和校准；优化Σw·e的可分代理，约束实测attention latency。不是直接优化精确全轨迹latent L2。 | [Eqs1–5,Sec4.2–4.4](https://arxiv.org/html/2610.29441v1) |
| ALLOT-3 | 不支持 | Win需要paired95%PSNR CI下界>0且meanLPIPS更低，VBench不参与。SVG2+ALLOT一行LPIPS.151→.156、VBench71.09→70.75；RadialHunyuanPSNR28.08→27.53被判tie。需保留原判据。 | [Table2,Sec5.1,AppendixA.1](https://arxiv.org/html/2610.29441v1) |
| ALLOT-4 | 不支持 | ALLOT标题与核心观察就是局部代理与最终视频误差排序不一致；明确加性/可分近似局限，附录I.3比较pixelMSE/LPIPS/DISTS校准。新颖性只能收窄到特定4步双专家、逐片运动方向的可复现实测。 | [Sec3,ConclusionLimitations,AppendicesE,I.3](https://arxiv.org/html/2610.29441v1) |
| DECOUP-1 | 已验证但补齐结果 | 确实包含两种4步LightX2V Wan，以及另外三个4步模型和五个35/50步模型。Wan2.1 PSNR24.70/SSIM.889/LPIPS.057/DiT1.06×；Wan2.2 18.43/.634/.202/1.07×。不能把全模型最高1.65×当Wan4步。 | [Tables1,5;officialconfigs](https://arxiv.cnoctave.top/pdf/2611.05917) |
| DECOUP-2 | 需纠正算法陈述 | 实际优化局部补偿误差经Wo的ε_u乘以实测final-latent敏感度J_u的可分proxy；sensitivity用真实稀疏注入的最终latent MSE，减数值floor后归一。未直接对完整终端loss做精确离散全局优化。 | [Sec4.2,Eqs10–12;AppendixA.7,A.10;planner代码](https://arxiv.cnoctave.top/pdf/2611.05917) |
| DECOUP-3 | 不支持 | 附录Table28逐项报告8维含dynamicdegree、motion smoothness和overallconsistency；Table32含fastmotion等分组worst10%，Table35conditionF1与GTPSNR，附录E有运动/遮挡及worstclips。尚未见逐像素光流方向误差。 | [Tables28,32,35;AppendixE](https://arxiv.cnoctave.top/pdf/2611.05917) |
| DECOUP-4 | 不支持 | 块内/跨块补偿分析与跨denoising step误差是不同对象。随机置换/独立固定块等假设约束理论；实测coherence κ仍1.61–2.69，大于1。不能用它反驳或支持用户50/50跨步同向数据。 | [TheoremA.10,Table11,Figure4](https://arxiv.cnoctave.top/pdf/2611.05917) |
| DECOUP-5 | 错误 | Table1是DiT去噪loop；Table27单列fullE2E（含encoder/VAE/transfers），Wan2.1 16.399→15.658s≈1.047×。离线校准另计Table30。 | [Sec5.1,Tables27,30](https://arxiv.cnoctave.top/pdf/2611.05917) |
| INSTA-1 | 部分正确 | 1.65×对应importance8+8warm，1.48×是SVG-EAR；SVG2 p=.9为1.53×。对应PSNR24.61/23.55/22.38，LPIPS.083/.126/.167。所有50步，22prompt，H100，不能解释为4步成绩。 | [Table1,Sec5](https://arxiv.cnoctave.top/pdf/2611.08610) |
| INSTA-2 | 基本正确需保留机制 | 保留exact heavy keys，用PPSWOR在剩余key上组共享importance采样；实际keys+inverse inclusion weights估计分子和分母。仍可利用聚类centroid作proposal/score；去质心仅指尾部输出近似。 | [Secs3–4,Algorithm1](https://arxiv.cnoctave.top/pdf/2611.08610) |
| INSTA-3 | 无理论/实验支持 | 分子Σe^logit v与分母Σe^logit的HT估计分别无偏，不推出其比值softmax output无偏，更不推出最终运动向量或光流方向保真。应写为待检验假说。 | [Sec4 residualapproximation](https://arxiv.cnoctave.top/pdf/2611.08610) |
| TOKEN-1 | 错误 | 其Eq7明确以每query centroid logits、cluster value sums补偿未选key clusters，并统一softmax；区别是per-query选择与残差及tile execution。 | [Sec3.3 Eq7](https://arxiv.cnoctave.top/pdf/2611.17930#page=2) |
| TOKEN-2 | 需收窄 | 摘要1.48–1.54覆盖MiniMax-H3和Wan多任务；8H200主表WanT2V1.538×、I2V1.516×（b2.5%），H3为1.493/1.476×。单卡WanT2V5%另报告1.48×，不同配置。 | [Sec4.1–4.2,Table1](https://arxiv.cnoctave.top/pdf/2611.17930#page=2) |
| TOKEN-3 | 无对应证据 | few-step实测是8步蒸馏H3 LightX2V/HyperFlow，4GPU,b5%,3densecalls,R1；DiT1.13–1.17×，fullrequest1.03–1.11×，PSNR30.53–35.57。未找到4步Wan表。 | [Table2](https://arxiv.cnoctave.top/pdf/2611.17930#page=2) |
| TOKEN-4 | 错误 | Table1逐项SC/BC/MotionSmoothness/Aesthetic；附录A1dense-reference盲评，95%bootstrap；没有找到逐片光流方向偏差。 | [Table1,A1;AppendixB](https://arxiv.cnoctave.top/pdf/2611.17930#page=2) |
| SPARSEPR-1 | 可调和 | arXiv首发2026-08-19，v2更新2026-09-27。引用时标版本与日期，补编号2608.18484、作者Taghavi/Langari/Pandey。 | [arXivsubmissionhistory](https://arxiv.org/html/2608.18484v2) |
| SPARSEPR-2 | 需精确化 | v2使用M64的weightedridge B∈R^{d×d}，默认无residualSVD、输出截断或normcap；预测自然落在中心化probe残差span，但不能等同另加低秩截断。官网旧文low-ranksubspace表述应以正文v2为准。 | [Sec4.2 Eq7–8,AppendixA.3,C.2](https://arxiv.org/html/2608.18484v2) |
| SPARSEPR-3 | 不支持因果 | 该论文测attentionrelativeL2、mean/p99和dense-fidelity/任务分数，不提供本项目光流方向因果实验；其结果也不能直接反证项目的特定失败。回归和平滑之间需受控干预。 | [Sec5,AppendixD](https://arxiv.org/html/2608.18484v2) |
| EAR-PISA-ID | 书目错误/歧义 | SVG-EAR独立编号2603.08982；2602.01077是PISA。分别建BibTeX。EAR用error-aware routing+parameter-free centroid补偿；PISA用block零阶+全局一阶Taylor/covariance近似，不能混成一篇。 | [SVG-EARtitle/Sections4;PISAtitle/Section3](https://arxiv.org/html/2603.08982v2) |
| SURVEY-1 | 不支持绝对新颖性 | 综述VII-B明确retainedmass/smallonestep error不保证longhorizon identity,motion,geometry；建议轨迹传播与motion/scene骤变评估。具体4步双专家的方向指标联合通过仍可研究，需自己形成证据。 | [SecsVI–VII](https://arxiv.org/html/2611.21029v1) |
| CROSS-1 | 不支持宽泛表述 | 这些attention替换工作大多不改模型FFN，保护原生FFN本身不能立新颖性。可研究点需限定权重、采样器、特定低噪相、memoryscope与motionfailure及修复。 | [frameworkscope](https://arxiv.org/html/2611.21029v1) |
| CROSS-2 | 逻辑过强 | 删除补偿是有效干预，但阴性结果只能排除该补偿是唯一充分原因；须固定exact支持/归一化/预算，并分别操作分块、cache、headbudget才能区分三者。 | [mechanisticinference](https://arxiv.cnoctave.top/pdf/2611.17930#page=2) |

## 7. 研究范围与复现优先级

DecoupAttn 已有官方可检视代码、模型配置和计划数据，可作为四步 Wan 的直接基线；代码核对到提交 `523a9ca8e8d57b1558743c18bb111c3b61298918`。其计划、密度、dense warmup、backends 和 offload 必须按配置保存，另测全流程秒数和显存。SparsePR 官方仓库核对到 `e028c78e6b40a29cb9683a9f90f7d7fa422b2b0e` 时只有待发布说明，不能把论文结果写成已具备可直接运行的官方实现。ALLOT 项目仓库包括论文和展示，但本分项没有确认完整可复现实验实现。

要验证“路由还是补偿导致方向漂移”，应固定同一 exact 支持，分别切换 hard drop、centroid、sampled-tail、probe repair；再单独改变分块、跨步缓存和头预算。只删除 probe 后仍有漂移，只能说明 probe 不是唯一充分原因，无法自动判定三种路由因素中的哪一种是病因。每个干预仍需要同条件 E2E、实际 density、显存与逐片质量成对记录。

可用于新颖性陈述的审慎版本是：在固定四步 Wan2.1/Wan2.2 权重与硬件预算下，研究现有稀疏/补偿方法的终端代理改善能否转化为逐片运动曲线、方向与美学/成像的联合改善，并用受控路由—补偿干预定位失败。是否首次、是否稳定改进，都需以公开检索与实际实验继续建立；本核验不把未找到某指标等同于相关文献不存在。

## 8. 数据使用说明与剩余缺口

- 原始 HTML 已核验：ALLOT v1、SparsePR v2、SVG2 v4、SVG-EAR v2、PISA v5、Survey v1。InstaGen、DecoupAttn、Token2Tile 的原始 PDF 经镜像读取，arXiv 身份由原站摘要独立确认；JSON 同时保存 canonical URL 和 read URL。
- 所有方法主表均保留 baseline 与 method 的速度—质量行，不把其他模型或其他 warmup 的质量拼到一个速度上。辅助匹配密度行若没有对应计时明确标 NR。
- 原文没有明确给出的硬件、帧数、步数、测试样本量，字段保留 NR。SVG2 的物理帧数若从 latent 帧推断，仅存在 `inferred_physical_frames`，正式 `frames` 字段不冒充实测配置。
- 原始数据含部分图表的舍入值；自行计算的比值在 `derived_metrics` 标记。离线 break-even 表与另一次 timing session 不强行重算对应。
- 主 JSON 的 `web_refs` 是父任务的网页引用索引；入库正文应使用 `source_url` 稳定链接。

## 9. 主结果完整数值表

以下逐表转录主结果，方便人工审阅。辅助结果（Table27/28/30/35、盲评、kernel 与显存、matched-density、消融）全部保存在 JSON/CSV。百分比与 [0,1] 分数按原表保留，勿自动混合。

### DecoupAttn — Table 1+7

| 配置 | 方法 | psnr_db | ssim | lpips | vbench | speedup_dit |
|---|---|---:|---:|---:|---:|---:|
| decoup_cp1 | Dense-backend floor | 32.66 | 0.897 | 0.072 | 0.8375 | 1 |
| decoup_cp1 | calibatt | 19.35 | 0.668 | 0.397 | 0.8177 | 1.73 |
| decoup_cp1 | svoo | 21.27 | 0.717 | 0.297 | 0.8273 | 1.35 |
| decoup_cp1 | svg2 | 22.03 | 0.732 | 0.266 | 0.8331 | 1.34 |
| decoup_cp1 | svgear | 24.32 | 0.765 | 0.181 | 0.836 | 1.18 |
| decoup_cp1 | sol | 21.87 | 0.732 | 0.252 | 0.8342 | 1.47 |
| decoup_cp1 | pisa | 22.27 | 0.724 | 0.26 | 0.8339 | 1.43 |
| decoup_cp1 | sparsepr | 24.51 | 0.766 | 0.183 | 0.8364 | 1.06 |
| decoup_cp1 | DecoupAttn | 27.77 | 0.835 | 0.121 | 0.8313 | 1.48 |
| decoup_cp25 | Dense-backend floor | 27.78 | 0.921 | 0.054 | 0.8623 | 1 |
| decoup_cp25 | calibatt | 12.35 | 0.4 | 0.584 | 0.8407 | 2.44 |
| decoup_cp25 | svoo | 17.78 | 0.594 | 0.381 | 0.8633 | 1.08 |
| decoup_cp25 | svg2 | 19.74 | 0.693 | 0.225 | 0.86 | 0.98 |
| decoup_cp25 | svgear | 21.85 | 0.781 | 0.157 | 0.8621 | 0.9 |
| decoup_cp25 | sol | 17.95 | 0.6 | 0.314 | 0.8646 | 1.5 |
| decoup_cp25 | pisa | 17.68 | 0.615 | 0.313 | 0.8597 | 1.4 |
| decoup_cp25 | sparsepr | 20.97 | 0.744 | 0.186 | 0.8624 | 0.6 |
| decoup_cp25 | DecoupAttn | 24.7 | 0.855 | 0.102 | 0.8646 | 1.48 |
| decoup_wan21 | Dense-backend floor | 24.93 | 0.902 | 0.05 | 0.8668 | 1 |
| decoup_wan21 | calibatt | 10.56 | 0.312 | 0.589 | 0.8589 | 1.54 |
| decoup_wan21 | svoo | 19.27 | 0.726 | 0.15 | 0.8664 | 0.81 |
| decoup_wan21 | svg2 | 18.56 | 0.696 | 0.171 | 0.8655 | 0.72 |
| decoup_wan21 | svgear | 22.95 | 0.858 | 0.074 | 0.8675 | 0.67 |
| decoup_wan21 | sol | 18.32 | 0.685 | 0.175 | 0.8689 | 1.31 |
| decoup_wan21 | pisa | 17.87 | 0.669 | 0.191 | 0.8677 | 1.16 |
| decoup_wan21 | sparsepr | 20.29 | 0.773 | 0.122 | 0.8665 | 0.4 |
| decoup_wan21 | DecoupAttn | 24.7 | 0.889 | 0.057 | 0.8673 | 1.06 |
| decoup_wan22 | Dense-backend floor | 21.1 | 0.749 | 0.132 | 0.8636 | 1 |
| decoup_wan22 | calibatt | 11.73 | 0.304 | 0.576 | 0.8638 | 1.39 |
| decoup_wan22 | svoo | 16.53 | 0.521 | 0.296 | 0.8642 | 0.81 |
| decoup_wan22 | svg2 | 16.09 | 0.496 | 0.314 | 0.8622 | 0.71 |
| decoup_wan22 | svgear | 18.12 | 0.614 | 0.218 | 0.8634 | 0.66 |
| decoup_wan22 | sol | 15.03 | 0.452 | 0.361 | 0.8669 | 1.31 |
| decoup_wan22 | pisa | 15.38 | 0.468 | 0.34 | 0.8662 | 1.26 |
| decoup_wan22 | sparsepr | 17.09 | 0.559 | 0.26 | 0.8628 | 0.4 |
| decoup_wan22 | DecoupAttn | 18.43 | 0.634 | 0.202 | 0.8639 | 1.07 |
| decoup_hy | Dense-backend floor | 37.13 | 0.929 | 0.073 | 0.85 | 1 |
| decoup_hy | calibatt | 17.26 | 0.664 | 0.428 | 0.847 | 1.9 |
| decoup_hy | svoo | 20.14 | 0.755 | 0.287 | 0.8469 | 1.66 |
| decoup_hy | svg2 | 19.98 | 0.742 | 0.279 | 0.8445 | 1.6 |
| decoup_hy | svgear | 22.06 | 0.82 | 0.222 | 0.8499 | 1.37 |
| decoup_hy | sol | 17.44 | 0.698 | 0.356 | 0.8548 | 1.71 |
| decoup_hy | pisa | 17.24 | 0.685 | 0.375 | 0.8544 | 1.54 |
| decoup_hy | sparsepr | 23.68 | 0.82 | 0.183 | 0.8517 | 1.36 |
| decoup_hy | DecoupAttn | 27.47 | 0.881 | 0.13 | 0.8468 | 1.65 |
| decoup_nano | Dense-backend floor | 25.34 | 0.832 | 0.091 | 0.8612 | 1 |
| decoup_nano | calibatt | 15.46 | 0.494 | 0.398 | 0.8457 | 1.54 |
| decoup_nano | svoo | 14.58 | 0.423 | 0.498 | 0.7988 | 1.16 |
| decoup_nano | svg2 | 15.51 | 0.473 | 0.427 | 0.8273 | 1.12 |
| decoup_nano | svgear | 17.2 | 0.535 | 0.356 | 0.81 | 0.97 |
| decoup_nano | sol | 16.61 | 0.534 | 0.334 | 0.8456 | 1.28 |
| decoup_nano | pisa | 17.42 | 0.59 | 0.291 | 0.8585 | 1.28 |
| decoup_nano | sparsepr | 18.21 | 0.609 | 0.271 | 0.8499 | 0.94 |
| decoup_nano | DecoupAttn | 21.56 | 0.731 | 0.154 | 0.8616 | 1.21 |
| decoup_t25 | Dense-backend floor | 41.93 | 0.988 | 0.014 | 0.832 | 1 |
| decoup_t25 | calibatt | 23.27 | 0.808 | 0.281 | 0.8107 | 1.72 |
| decoup_t25 | svoo | 25.2 | 0.823 | 0.261 | 0.8173 | 1.08 |
| decoup_t25 | svg2 | 26.85 | 0.86 | 0.174 | 0.8208 | 0.99 |
| decoup_t25 | svgear | 32.34 | 0.942 | 0.067 | 0.8292 | 0.92 |
| decoup_t25 | sol | 26.99 | 0.874 | 0.161 | 0.8264 | 1.49 |
| decoup_t25 | pisa | 25.63 | 0.858 | 0.208 | 0.8179 | 1.4 |
| decoup_t25 | sparsepr | 30.94 | 0.929 | 0.082 | 0.831 | 0.6 |
| decoup_t25 | DecoupAttn | 33.81 | 0.958 | 0.05 | 0.8335 | 1.46 |
| decoup_dr | Dense-backend floor | 54.7 | 0.998 | 0.001 | 0.8342 | 1 |
| decoup_dr | calibatt | 31.95 | 0.968 | 0.033 | 0.8315 | 1.68 |
| decoup_dr | svoo | 32.91 | 0.973 | 0.038 | 0.8279 | 0.73 |
| decoup_dr | svg2 | 36.23 | 0.984 | 0.029 | 0.8306 | 0.72 |
| decoup_dr | svgear | 48.79 | 0.995 | 0.003 | 0.8341 | 0.71 |
| decoup_dr | sol | 38.58 | 0.989 | 0.011 | 0.8347 | 1.21 |
| decoup_dr | pisa | 43.11 | 0.994 | 0.005 | 0.8334 | 1.23 |
| decoup_dr | sparsepr | 45.4 | 0.995 | 0.004 | 0.8344 | 0.43 |
| decoup_dr | DecoupAttn | 50.87 | 0.997 | 0.002 | 0.8343 | 1.18 |
| decoup_alaya | Dense-backend floor | 39.13 | 0.969 | 0.012 | 0.8269 | 1 |
| decoup_alaya | calibatt | 18.87 | 0.636 | 0.433 | 0.8082 | 1.57 |
| decoup_alaya | svoo | 19.24 | 0.673 | 0.369 | 0.8136 | 1.05 |
| decoup_alaya | svg2 | 20.11 | 0.733 | 0.262 | 0.8161 | 0.98 |
| decoup_alaya | svgear | 26.36 | 0.871 | 0.096 | 0.8244 | 0.77 |
| decoup_alaya | sol | 18.64 | 0.705 | 0.302 | 0.8213 | 1.29 |
| decoup_alaya | pisa | 18.67 | 0.688 | 0.327 | 0.8232 | 1.31 |
| decoup_alaya | sparsepr | 20.45 | 0.728 | 0.274 | 0.8172 | 0.67 |
| decoup_alaya | DecoupAttn | 28.15 | 0.868 | 0.091 | 0.8268 | 1.24 |
| decoup_unirelight | Dense-backend floor | 55.49 | 0.998 | 0.001 | 0.833 | 1 |
| decoup_unirelight | calibatt | 30.99 | 0.956 | 0.069 | 0.8297 | 1.55 |
| decoup_unirelight | svoo | 28.76 | 0.954 | 0.055 | 0.8284 | 1.21 |
| decoup_unirelight | svg2 | 30.25 | 0.961 | 0.041 | 0.8309 | 1.16 |
| decoup_unirelight | svgear | 44.45 | 0.993 | 0.008 | 0.8331 | 0.99 |
| decoup_unirelight | sol | 33.47 | 0.967 | 0.042 | 0.8336 | 1.33 |
| decoup_unirelight | pisa | 33.93 | 0.973 | 0.036 | 0.833 | 1.33 |
| decoup_unirelight | sparsepr | 40.84 | 0.992 | 0.008 | 0.8325 | 0.9 |
| decoup_unirelight | DecoupAttn | 42.75 | 0.994 | 0.006 | 0.8333 | 1.31 |

### InstaGen — Table 1

| 配置 | 方法 | psnr_db | ssim | lpips | imaging_quality | aesthetic_quality | subject_consistency | background_consistency | density_pct | speedup_e2e |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| insta_wan13 | Dense | NR | NR | NR | 0.6689 | 0.6416 | 0.9569 | 0.9612 | 100 | 1 |
| insta_wan13 | SVG | 23.62 | 0.794 | 0.214 | 0.6837 | 0.6378 | 0.9489 | 0.9518 | 49.85 | 1.47 |
| insta_wan13 | SVG2 p=.95 | 26.11 | 0.834 | 0.122 | 0.6185 | 0.6091 | 0.942 | 0.9495 | 48.92 | 1.65 |
| insta_wan13 | SVG-EAR | 28.29 | 0.91 | 0.064 | 0.6625 | 0.6357 | 0.9497 | 0.9543 | 34.87 | 1.63 |
| insta_wan13 | InstaGen uniform 8+8 warm | 27.12 | 0.856 | 0.093 | 0.6331 | 0.5798 | 0.9411 | 0.9467 | 41.2 | 1.76 |
| insta_wan13 | InstaGen uniform 16+16 no warm | 26.54 | 0.876 | 0.088 | 0.6718 | 0.649 | 0.9521 | 0.9596 | 32 | 1.68 |
| insta_wan13 | InstaGen uniform 16+16 warm | 28.98 | 0.906 | 0.057 | 0.6434 | 0.5976 | 0.9528 | 0.9572 | 52.4 | 1.49 |
| insta_wan13 | InstaGen importance 8+8 warm | 27.69 | 0.869 | 0.071 | 0.6826 | 0.6272 | 0.9665 | 0.9591 | 41.2 | 1.72 |
| insta_wan13 | InstaGen importance 16+16 no warm | 27.72 | 0.891 | 0.061 | 0.6909 | 0.6312 | 0.9702 | 0.9673 | 32 | 1.63 |
| insta_wan13 | InstaGen importance 16+16 warm | 29.39 | 0.906 | 0.053 | 0.6864 | 0.6306 | 0.9701 | 0.9652 | 52.4 | 1.46 |
| insta_wan14 | Dense | NR | NR | NR | 0.6876 | 0.6676 | 0.9677 | 0.9715 | 100 | 1 |
| insta_wan14 | SVG | 21.01 | 0.742 | 0.202 | 0.6892 | 0.6742 | 0.9653 | 0.9728 | 51.11 | 1.41 |
| insta_wan14 | SVG2 p=.9 | 22.38 | 0.749 | 0.167 | 0.6927 | 0.6239 | 0.9661 | 0.9704 | 53.34 | 1.53 |
| insta_wan14 | SVG-EAR | 23.55 | 0.827 | 0.126 | 0.6848 | 0.67 | 0.9666 | 0.9677 | 42.19 | 1.48 |
| insta_wan14 | InstaGen uniform 8+8 warm | 22.91 | 0.771 | 0.136 | 0.6963 | 0.6345 | 0.9763 | 0.9693 | 42.67 | 1.67 |
| insta_wan14 | InstaGen uniform 16+16 no warm | 19.1 | 0.664 | 0.237 | 0.6792 | 0.6334 | 0.9736 | 0.9748 | 32 | 1.63 |
| insta_wan14 | InstaGen uniform 16+16 warm | 23.55 | 0.796 | 0.122 | 0.699 | 0.6361 | 0.9763 | 0.9711 | 53.59 | 1.45 |
| insta_wan14 | InstaGen importance 8+8 warm | 24.61 | 0.871 | 0.083 | 0.6877 | 0.6701 | 0.9701 | 0.9701 | 42.67 | 1.65 |
| insta_wan14 | InstaGen importance 16+16 no warm | 21.84 | 0.811 | 0.138 | 0.6858 | 0.6623 | 0.973 | 0.9753 | 32 | 1.58 |
| insta_wan14 | InstaGen importance 16+16 warm | 25.5 | 0.887 | 0.072 | 0.6857 | 0.6652 | 0.9699 | 0.9716 | 53.59 | 1.42 |

### Token2Tile — Table 1

| 配置 | 方法 | psnr_db | ssim | lpips | subject_consistency | background_consistency | motion_smoothness | aesthetic_quality | latency_s | speedup_e2e |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| token_h3_t2v | Dense FA3 | NR | NR | NR | 88.24 | 93.19 | 99.25 | 57.16 | 109 | 1 |
| token_h3_t2v | SOL | 21 | 0.722 | 0.206 | 88.25 | 93.37 | 99.21 | 57.32 | 73.5 | 1.483 |
| token_h3_t2v | SubBlock .75 | 21.55 | 0.741 | 0.19 | 88.26 | 93.31 | 99.26 | 57.2 | 74.1 | 1.471 |
| token_h3_t2v | Token2Tile b1.5% | 27.83 | 0.875 | 0.085 | 88.1 | 93.18 | 99.2 | 56.96 | 73 | 1.493 |
| token_h3_t2v | Token2Tile b5% | 30.94 | 0.918 | 0.055 | 88.2 | 93.08 | 99.23 | 57.19 | 84.1 | 1.296 |
| token_h3_i2v | Dense FA3 | NR | NR | NR | 91.23 | 93.84 | 99.27 | 60.93 | 114.5 | 1 |
| token_h3_i2v | SOL | 24.03 | 0.803 | 0.12 | 91.08 | 93.78 | 99.25 | 60.5 | 77 | 1.486 |
| token_h3_i2v | SubBlock .75 | 24.88 | 0.825 | 0.106 | 91.18 | 93.9 | 99.28 | 60.97 | 77.5 | 1.477 |
| token_h3_i2v | Token2Tile b1.25% | 30.37 | 0.914 | 0.052 | 91.14 | 93.84 | 99.24 | 60.44 | 77.5 | 1.476 |
| token_h3_i2v | Token2Tile b5% | 32.73 | 0.934 | 0.039 | 91.18 | 93.79 | 99.25 | 60.53 | 91.6 | 1.249 |
| token_wan_t2v | Dense FA3 | NR | NR | NR | 97.52 | 96.92 | 99.07 | 59.04 | 136 | 1 |
| token_wan_t2v | SOL | 22.7 | 0.8 | 0.137 | 97.46 | 96.86 | 99.1 | 58.99 | 96 | 1.417 |
| token_wan_t2v | SubBlock .75 | 18.04 | 0.641 | 0.328 | 89.71 | 92.01 | 98.95 | 56.89 | 94.9 | 1.433 |
| token_wan_t2v | SVG2 | 24.69 | 0.849 | 0.099 | 97.39 | 96.71 | 99.04 | 59.13 | 127.5 | 1.067 |
| token_wan_t2v | SVG-EAR | 26.78 | 0.886 | 0.071 | 97.46 | 96.76 | 99.06 | 59.08 | 142.2 | 0.957 |
| token_wan_t2v | Token2Tile b2.5% | 27.48 | 0.899 | 0.064 | 97.52 | 96.89 | 99.07 | 58.94 | 88.4 | 1.538 |
| token_wan_t2v | Token2Tile b5% | 28.57 | 0.913 | 0.053 | 97.51 | 96.89 | 99.07 | 58.96 | 96.9 | 1.404 |
| token_wan_i2v | Dense FA3 | NR | NR | NR | 94.41 | 95.59 | 98.53 | 59.98 | 137.9 | 1 |
| token_wan_i2v | SOL | 25.63 | 0.836 | 0.1 | 94.29 | 95.37 | 98.56 | 59.8 | 97.7 | 1.411 |
| token_wan_i2v | SubBlock .75 | 24.11 | 0.81 | 0.122 | 93.77 | 95.14 | 98.41 | 59.28 | 96.7 | 1.426 |
| token_wan_i2v | SVG2 | 28.64 | 0.884 | 0.069 | 94.28 | 95.41 | 98.5 | 59.55 | 129.9 | 1.061 |
| token_wan_i2v | SVG-EAR | 30.76 | 0.912 | 0.051 | 94.34 | 95.44 | 98.52 | 59.79 | 142 | 0.971 |
| token_wan_i2v | Token2Tile b2.5% | 30.26 | 0.91 | 0.054 | 94.39 | 95.48 | 98.54 | 59.84 | 90.9 | 1.516 |
| token_wan_i2v | Token2Tile b5% | 30.94 | 0.918 | 0.049 | 94.4 | 95.49 | 98.54 | 59.93 | 99.8 | 1.382 |

### Token2Tile — Table 2

| 配置 | 方法 | psnr_db | speedup_dit | speedup_e2e |
|---|---|---:|---:|---:|
| token_lightx2v_t2v | Token2Tile | 35.57 | 1.17 | 1.11 |
| token_lightx2v_i2v | Token2Tile | 35.02 | 1.14 | 1.09 |
| token_hyperflow_t2v | Token2Tile | 30.53 | 1.16 | 1.06 |
| token_hyperflow_i2v | Token2Tile | 30.71 | 1.13 | 1.03 |

### SparsePR — Table 1

| 配置 | 方法 | psnr_db | ssim | lpips | imaging_quality | subject_consistency | pbench_quality | density_pct | flops_pf | speedup_e2e |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| spr_hy | Dense | NR | NR | NR | 0.85 | 0.976 | NR | 100 | 612.38 | 1 |
| spr_hy | SpargeAttn | 25.31 | 0.832 | 0.217 | 0.763 | 0.928 | NR | 40.19 | 389.76 | 1.38 |
| spr_hy | SVG2 | 29.87 | 0.907 | 0.121 | 0.85 | 0.927 | NR | 25.45 | 299.02 | 2.3 |
| spr_hy | SVOO | 24.87 | 0.843 | 0.224 | 0.679 | 0.976 | NR | 33.26 | 345.81 | 2.17 |
| spr_hy | SVG-EAR | 30.54 | 0.918 | 0.098 | 0.845 | 0.903 | NR | 22.17 | 281.86 | 1.93 |
| spr_hy | SparsePR | 31.84 | 0.932 | 0.087 | 0.85 | 0.976 | NR | 21.92 | 255.95 | 2.61 |
| spr_wan22 | Dense | NR | NR | NR | 0.689 | 0.974 | NR | 100 | 658.46 | 1 |
| spr_wan22 | SpargeAttn | 26.74 | 0.871 | 0.116 | 0.68 | 0.953 | NR | 30.15 | 396.83 | 1.58 |
| spr_wan22 | SVG2 | 28.18 | 0.878 | 0.105 | 0.668 | 0.97 | NR | 31.28 | 393.95 | 1.59 |
| spr_wan22 | SVOO | 29.67 | 0.913 | 0.095 | 0.689 | 0.973 | NR | 31.67 | 389.62 | 1.61 |
| spr_wan22 | SVG-EAR | 29.75 | 0.921 | 0.086 | 0.68 | 0.97 | NR | 23.64 | 378.88 | 1.61 |
| spr_wan22 | SparsePR | 30.66 | 0.907 | 0.044 | 0.687 | 0.973 | NR | 21.97 | 336.55 | 1.8 |
| spr_cp25 | Dense | NR | NR | NR | 0.714 | 0.976 | 77.76 | 100 | 526.87 | 1 |
| spr_cp25 | SVG2 | 20.07 | 0.624 | 0.33 | 0.678 | 0.896 | 76.14 | 28.81 | 286.51 | 1.24 |
| spr_cp25 | SVOO | 22.06 | 0.685 | 0.289 | 0.701 | 0.909 | 76.03 | 37.63 | 315.38 | 1.03 |
| spr_cp25 | SVG-EAR | 25.54 | 0.908 | 0.062 | 0.71 | 0.976 | 77.76 | 29.75 | 289.69 | 1.1 |
| spr_cp25 | SparsePR | 26.33 | 0.942 | 0.068 | 0.714 | 0.976 | 77.75 | 22.14 | 253.61 | 1.51 |
| spr_nano | Dense | NR | NR | NR | 0.7 | 0.95 | 77.31 | 100 | 127.61 | 1 |
| spr_nano | SVG2 | 22.45 | 0.735 | 0.216 | 0.677 | 0.915 | 75.03 | 37.29 | 96.19 | 1.16 |
| spr_nano | SVOO | 16.64 | 0.573 | 0.381 | 0.707 | 0.962 | 77.59 | 67.32 | 108.01 | 1.02 |
| spr_nano | SVG-EAR | 21.16 | 0.709 | 0.261 | 0.658 | 0.872 | 72.85 | 37.18 | 96.14 | 1.1 |
| spr_nano | SparsePR | 24.42 | 0.801 | 0.176 | 0.699 | 0.949 | 77.3 | 25.96 | 81.79 | 1.48 |

### SVG2 — Table 1

| 配置 | 方法 | psnr_db | ssim | lpips | vbench | density_pct | flops_pf | speedup_e2e |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| svg2_wan_i2v | Dense | NR | NR | NR | 0.841 | 100 | 526.76 | 1 |
| svg2_wan_i2v | SpargeAttn | 21.181 | 0.665 | 0.333 | NR | 38.99 | 366.8 | 1.47 |
| svg2_wan_i2v | SVG | 24.059 | 0.813 | 0.174 | 0.836 | 30.25 | 343.88 | 1.56 |
| svg2_wan_i2v | SVG2 | 26.562 | 0.861 | 0.138 | 0.838 | 31.28 | 346.59 | 1.58 |
| svg2_wan_i2v | SVG2-Turbo | 24.51 | 0.812 | 0.179 | 0.836 | 14.13 | 301.62 | 1.84 |
| svg2_wan_t2v | Dense | NR | NR | NR | 0.846 | 100 | 658.46 | 1 |
| svg2_wan_t2v | SpargeAttn | 20.519 | 0.623 | 0.343 | 0.82 | 42.03 | 468.46 | 1.44 |
| svg2_wan_t2v | SVG | 22.989 | 0.785 | 0.199 | 0.837 | 30.25 | 429.86 | 1.58 |
| svg2_wan_t2v | SVG2 | 25.808 | 0.854 | 0.138 | 0.842 | 29.51 | 427.43 | 1.6 |
| svg2_wan_t2v | SVG2-Turbo | 23.682 | 0.789 | 0.196 | 0.838 | 12.87 | 372.89 | 1.89 |
| svg2_hy | Dense | NR | NR | NR | 0.85 | 100 | 612.38 | 1 |
| svg2_hy | SpargeAttn | 27.892 | 0.884 | 0.151 | NR | 42.62 | 399.16 | 1.53 |
| svg2_hy | XAttention | 28.892 | 0.898 | 0.12 | 0.839 | 39.32 | 386.9 | 1.56 |
| svg2_hy | SVG | 29.157 | 0.905 | 0.12 | 0.845 | 29.86 | 351.75 | 1.91 |
| svg2_hy | SVG + FP8 | 29.033 | 0.902 | 0.121 | 0.843 | 29.86 | 351.75 | 2.3 |
| svg2_hy | SVG2 | 30.452 | 0.91 | 0.117 | 0.852 | 25.45 | 335.36 | 2.3 |
| svg2_hy | SVG2 + FP8 | 30.389 | 0.908 | 0.118 | 0.851 | 25.45 | 335.36 | 2.55 |

### SVG-EAR — Table 1

| 配置 | 方法 | psnr_db | ssim | lpips | imaging_quality | subject_consistency | density_pct | flops_pf | speedup_e2e |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ear_wan_i2v | Dense | NR | NR | NR | 0.704 | 0.96 | 100 | 658.46 | 1 |
| ear_wan_i2v | SpargeAttn | 27.14 | 0.883 | 0.116 | 0.703 | 0.958 | 30.15 | 396.83 | 1.58 |
| ear_wan_i2v | SVG | 25.297 | 0.844 | 0.139 | 0.703 | 0.958 | 30.25 | 397.2 | 1.58 |
| ear_wan_i2v | SVG2 | 27.668 | 0.888 | 0.117 | 0.701 | 0.958 | 29.38 | 393.95 | 1.61 |
| ear_wan_i2v | SVG-EAR | 29.759 | 0.918 | 0.093 | 0.704 | 0.959 | 23.64 | 378.88 | 1.61 |
| ear_wan_i2v | SVG-EAR-Turbo | 28.344 | 0.9 | 0.108 | 0.702 | 0.958 | 20.42 | 363.85 | 1.77 |
| ear_wan_t2v | Dense | NR | NR | NR | 0.706 | 0.916 | 100 | 658.46 | 1 |
| ear_wan_t2v | SpargeAttn | 20.872 | 0.708 | 0.242 | 0.708 | 0.916 | 30.15 | 396.83 | 1.58 |
| ear_wan_t2v | SVG | 19.455 | 0.654 | 0.292 | 0.712 | 0.912 | 30.25 | 397.2 | 1.59 |
| ear_wan_t2v | SVG2 | 23.556 | 0.802 | 0.183 | 0.705 | 0.914 | 32.3 | 404.88 | 1.57 |
| ear_wan_t2v | SVG-EAR | 24.995 | 0.841 | 0.153 | 0.706 | 0.915 | 25.95 | 387.53 | 1.59 |
| ear_wan_t2v | SVG-EAR-Turbo | 23.94 | 0.814 | 0.174 | 0.705 | 0.915 | 22.25 | 370.71 | 1.75 |
| ear_hy | Dense | NR | NR | NR | 0.665 | 0.904 | 100 | 612.38 | 1 |
| ear_hy | SpargeAttn | 24.589 | 0.796 | 0.232 | 0.629 | 0.908 | 40.09 | 389.76 | 1.38 |
| ear_hy | SVG | 27.325 | 0.88 | 0.14 | 0.665 | 0.905 | 29.92 | 351.97 | 1.57 |
| ear_hy | SVG2 | 29.445 | 0.911 | 0.112 | 0.654 | 0.901 | 26.21 | 299.02 | 1.89 |
| ear_hy | SVG-EAR | 31.043 | 0.928 | 0.092 | 0.659 | 0.903 | 22.17 | 281.86 | 1.93 |

### PISA — Table 1

| 配置 | 方法 | psnr_db | ssim | lpips | subject_consistency | imaging_quality | aesthetic_quality | sparsity_pct | latency_s | speedup_e2e |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pisa_wan13 | Dense | NR | NR | NR | 94.96 | 66.09 | 60.79 | 0 | 98 | 1 |
| pisa_wan13 | Sparge | 20.75 | 0.761 | 0.138 | 93.76 | 64.89 | 58.66 | 87.5 | 51 | 1.92 |
| pisa_wan13 | SVG | 22.14 | 0.806 | 0.121 | 93.45 | 64.01 | 58.83 | 87.5 | 55 | 1.78 |
| pisa_wan13 | SVG2 | 22.85 | 0.809 | 0.104 | 93.79 | 64.51 | 59.09 | 87.1 | 62 | 1.58 |
| pisa_wan13 | PISA | 22.62 | 0.8 | 0.111 | 94.58 | 65.94 | 60.03 | 87.5 | 48 | 2.04 |
| pisa_wan14 | Dense | NR | NR | NR | 95.98 | 67.71 | 63.08 | 0 | 1564 | 1 |
| pisa_wan14 | Sparge | 21.47 | 0.766 | 0.144 | 95.69 | 67.11 | 62.72 | 87.5 | 844 | 1.85 |
| pisa_wan14 | SVG | 22.04 | 0.777 | 0.13 | 95.08 | 66.25 | 61.16 | 87.5 | 856 | 1.83 |
| pisa_wan14 | SVG2 | 22.92 | 0.796 | 0.121 | 95.39 | 66.97 | 61.92 | 87.1 | 882 | 1.77 |
| pisa_wan14 | PISA | 22.69 | 0.787 | 0.124 | 95.8 | 67.88 | 63.38 | 87.5 | 818 | 1.91 |
| pisa_hy | Dense | NR | NR | NR | 95.6 | 67.65 | 61.55 | 0 | 1651 | 1 |
| pisa_hy | Sparge | 24.85 | 0.837 | 0.107 | 95.38 | 67.37 | 61.35 | 87.5 | 658 | 2.51 |
| pisa_hy | SVG | 26.04 | 0.833 | 0.106 | 94.5 | 62.99 | 56.34 | 87.5 | 661 | 2.49 |
| pisa_hy | SVG2 | 26.4 | 0.848 | 0.109 | 94.88 | 63.1 | 58.58 | 87.1 | 649 | 2.54 |
| pisa_hy | PISA | 26.17 | 0.84 | 0.106 | 95.47 | 68.16 | 61.85 | 87.5 | 641 | 2.57 |

### PISA — Table 2

| 配置 | 方法 | fid | image_reward | mps_pct | hpsv2 | psnr_db | ssim | lpips | latency_s | speedup_e2e |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pisa_sd35 | Dense | 15.48 | 0.912 | NR | 30.13 | NR | NR | NR | 3.03 | 1 |
| pisa_sd35 | MInference | 17.3 | 0.678 | 39.87 | 27.03 | 16.44 | 0.69 | 0.191 | 2.88 | 1.0520833333333333 |
| pisa_sd35 | SpargeAttn | 19.52 | 0.465 | 32.32 | 26.3 | 14.6 | 0.627 | 0.269 | 2.69 | 1.1263940520446096 |
| pisa_sd35 | PISA | 14.78 | 0.883 | 49.71 | 30.4 | 19.55 | 0.79 | 0.158 | 2.15 | 1.4093023255813952 |
| pisa_flux | Dense | 16.35 | 0.965 | NR | 31.31 | NR | NR | NR | 8.32 | 1 |
| pisa_flux | MInference | 20.02 | 0.86 | 40.01 | 29.13 | 14.29 | 0.572 | 0.282 | 7.6 | 1.0947368421052632 |
| pisa_flux | SpargeAttn | 22.13 | 0.822 | 37.39 | 27.66 | 11.08 | 0.498 | 0.298 | 7.47 | 1.1137884872824633 |
| pisa_flux | PISA | 15.91 | 1.001 | 51.98 | 31.69 | 17.07 | 0.682 | 0.241 | 6.87 | 1.2110625909752548 |

### ALLOT — Table 1

| 配置 | 方法 | psnr_db | ssim | lpips | vbench | latency_s | speedup_e2e |
|---|---|---:|---:|---:|---:|---:|---:|
| allot_xattn_wan13_480_81 | Dense | NR | NR | NR | 72.35 | 183.8 | 1 |
| allot_xattn_wan13_480_81 | XAttention Default | 18.14 | 0.659 | 0.268 | 70.27 | 148.7 | 1.24 |
| allot_xattn_wan13_480_81 | CalibAtt-style | 19.67 | 0.7 | 0.222 | 70.79 | 149.6 | 1.23 |
| allot_xattn_wan13_480_81 | ALLOT matched default | 25.37 | 0.835 | 0.106 | 71.24 | 148.6 | 1.24 |
| allot_xattn_wan13_480_81 | HEART EBC | 19.43 | 0.699 | 0.221 | 72.02 | 151.7 | 1.21 |
| allot_xattn_wan13_480_81 | Efficient-vDiT | 19.08 | 0.702 | 0.225 | 72.32 | 151.1 | 1.22 |
| allot_xattn_wan13_480_81 | DiTFastAttn-style | 19.38 | 0.708 | 0.219 | 72.27 | 152.2 | 1.21 |
| allot_xattn_wan13_480_81 | ScalingAttention FAST | 22.75 | 0.79 | 0.141 | 71.09 | 152.9 | 1.2 |
| allot_xattn_wan13_480_81 | PASA | 21.91 | 0.768 | 0.163 | 71.25 | 151.8 | 1.21 |
| allot_xattn_wan13_480_81 | DFSAttn-style | 24.86 | 0.834 | 0.107 | 71.2 | 151.3 | 1.21 |
| allot_xattn_wan13_480_81 | ALLOT matched allocation baselines | 26.39 | 0.854 | 0.089 | 71.38 | 151.3 | 1.21 |
| allot_xattn_wan13_480_81 | HEART EBC+TMR | 19.54 | 0.706 | 0.214 | 71.62 | 145 | 1.27 |
| allot_xattn_wan13_480_81 | ALLOT+TMR | 26.13 | 0.847 | 0.094 | 71.34 | 146 | 1.26 |

### ALLOT — Table 2

| 配置 | 方法 | psnr_db | ssim | lpips | vbench | latency_s | speedup_e2e |
|---|---|---:|---:|---:|---:|---:|---:|
| allot_Sparge_wan13_480 | Sparge Default | 22.67 | 0.768 | 0.15 | 70.03 | 147.7 | 1.24 |
| allot_Sparge_wan13_480 | Sparge +ALLOT | 27.7 | 0.876 | 0.07 | 71.58 | 145.8 | 1.26 |
| allot_Radial_wan13_720 | Radial Default | 26.44 | 0.832 | 0.143 | 71.71 | 448.9 | 1.62 |
| allot_Radial_wan13_720 | Radial +ALLOT | 26.83 | 0.837 | 0.138 | 71.08 | 441.5 | 1.65 |
| allot_SVG2_wan13_720 | SVG2 Default | 24.25 | 0.808 | 0.151 | 71.09 | 410.9 | 1.66 |
| allot_SVG2_wan13_720 | SVG2 +ALLOT | 25.6 | 0.819 | 0.156 | 70.75 | 410.5 | 1.66 |
| allot_SVOO_wan13_720 | SVOO Default | 30.08 | 0.893 | 0.082 | 72.12 | 451.6 | 1.55 |
| allot_SVOO_wan13_720 | SVOO +ALLOT | 30.73 | 0.89 | 0.095 | 71.45 | 447.7 | 1.56 |
| allot_Radial_wan14_720 | Radial Default | 24.75 | 0.839 | 0.128 | 71.7 | 2296.9 | 1.56 |
| allot_Radial_wan14_720 | Radial +ALLOT | 25.28 | 0.85 | 0.115 | 71.65 | 2290.7 | 1.56 |
| allot_SVOO_wan14_720 | SVOO Default | 28.15 | 0.903 | 0.068 | 71.67 | 2603.5 | 1.31 |
| allot_SVOO_wan14_720 | SVOO +ALLOT | 31.7 | 0.93 | 0.044 | 71.59 | 2586.6 | 1.32 |
| allot_SVOO_wan22_720 | SVOO Default | 25.36 | 0.853 | 0.089 | 74.25 | 2735.8 | 1.23 |
| allot_SVOO_wan22_720 | SVOO +ALLOT | 30.23 | 0.911 | 0.044 | 73.93 | 2732.2 | 1.23 |
| allot_Radial_hy_720 | Radial Default | 28.08 | 0.893 | 0.112 | 70.96 | 1814.2 | 1.76 |
| allot_Radial_hy_720 | Radial +ALLOT | 27.53 | 0.892 | 0.121 | 70.55 | 1805.2 | 1.77 |
| allot_SVOO_hy_720 | SVOO Default | 27.55 | 0.884 | 0.118 | 71.71 | 1842.7 | 1.75 |
| allot_SVOO_hy_720 | SVOO +ALLOT | 30.93 | 0.923 | 0.071 | 71.46 | 1697 | 1.9 |

