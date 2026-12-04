# 四步视频注意力加速：论文说法、加速指标与质量指标核验

**后续研究层：**[从完整计算图延展研究谱系](computation_lineage/README.md)把本审计接到条件编码、attention、FFN、状态、采样/蒸馏、VAE与成片功能。当前主索引140项；下文135项及552条结果是本次原始审计的冻结规模。后续新增的56条选读结果另外保存，均同时带速度与质量字段。

审计日期：**2026-12-04**。输入为用户附件《四步蒸馏视频生成注意力加速：实证核验总账与推进蓝图（v2）》。本次按原始论文版本、正式会议记录、作者公开代码和表格核查；文献数值均为作者报告，不代表在FFNDS上复现。

**主要结论：附件中的多数方法可以对应到真实论文，但分类、版本、计时分母、目标函数和研究空白的表述需要实质修订。加速与质量必须共同记录，并保留它们能否关联到同一配置的证据。** 尤其不能把多步模型到三步学生的百倍提速，当成既有四步模型的注意力净收益；也不能把与Dense更接近，直接解释为运动或审美更好。

## 1. 交付范围与阅读入口

- **25项重点文献**逐篇核查；另补**6项支持文献**的书目、类别或指定表格，包括SageAttention、FlashAttention、TeaCache、MagCache、rCM和VBench。
- **552条整理后的结果行、106个配置记录、362条“论文—指标定义”记录**。同名指标在不同论文中的定义、单位或聚合可能不同，362不是362个互不相同的指标。
- 训练/低比特组另保存**114个数值表格容器**，包含嵌套父子表，不等于114个独立实验；系统组有**21张结构化表、141行**；补偿/路由组有**351条结果**。整理表、原表和重复基线之间不相加为样本量。
- 附件**106个含数值的原文行**全部保留，内部实验证据与外部论文结果分开登记。
- 总参考文献索引由110项增至**135项**：保留L26、L27、L35、L42并升级核读记录；新增21项重点论文与4项支持文献；L14和L29补充书目/指标入口。

| 要查什么 | 文件 |
|---|---|
| 逐篇身份、版本、训练要求、四步适用性与主要纠错 | [PAPER_AUDIT_INDEX.json](PAPER_AUDIT_INDEX.json)，以及下方25项总表 |
| SLA/SLA2、Turbo、Sparge2、Sage3、VSA、Spark、RoLA、CrossDistill、Jet、Monarch | [TRAINABLE_AND_LOWBIT_PAPER_AUDIT.md](TRAINABLE_AND_LOWBIT_PAPER_AUDIT.md) |
| FVAttn、DFSAttn、HEART、Veda、FIS-DiT | [SYSTEMS_PAPER_AUDIT.md](SYSTEMS_PAPER_AUDIT.md) |
| ALLOT、DecoupAttn、InstaGen、Token2Tile、SparsePR、SVG2、SVG-EAR、PISA、综述 | [COMPENSATION_AND_ROUTING_PAPER_AUDIT.md](COMPENSATION_AND_ROUTING_PAPER_AUDIT.md) |
| 加速与质量结果，含分项及原始来源 | [RESULT_ROWS.csv](RESULT_ROWS.csv)；[MEASUREMENTS_LONG.csv](MEASUREMENTS_LONG.csv) |
| GPU、步数、帧数、模型、计时边界、校准和配对依据 | [CONFIGURATIONS.json](CONFIGURATIONS.json) |
| 指标公式、方向、尺度、统计标准与实现依据 | [METRICS_AND_PROTOCOLS.md](METRICS_AND_PROTOCOLS.md)；[METRIC_REGISTRY.csv](METRIC_REGISTRY.csv)；[STANDARDS.json](STANDARDS.json) |
| 附件内部计数、数学条件、E1–E3推论强度 | [ATTACHMENT_CLAIMS_AND_INFERENCE.md](ATTACHMENT_CLAIMS_AND_INFERENCE.md)；[ATTACHMENT_NUMERIC_CLAIMS.csv](ATTACHMENT_NUMERIC_CLAIMS.csv) |
| 引用与追溯 | [references.bib](references.bib)；[SOURCE_MANIFEST.json](SOURCE_MANIFEST.json)；[数据字典](DATA_DICTIONARY.md) |

## 2. 会改变判断的纠错

### 2.1 方法类别不能仅按是否叫“稀疏”区分

**Veda需要训练。** Avg⊕Max⊕Min只是TripPool输入，后面有按头学习的估计器和KL监督；完整方法还有backbone微调。34.2%→66.4%的召回对比是AvgPool与完整Veda估计器，不能归因于“只加Max/Min就能免训练翻倍”。Veda还做了含Motion Quality的人评。来源：[Veda原文§4–5、Tables1–2](https://arxiv.org/html/2605.30325v1)、[ICML正式记录](https://proceedings.mlr.press/v306/han26y.html)。

**Token2Tile含逐query质心残差。** 它利用在线低秩空间保留logit信息，再用cluster并集组织GPU tile；并没有整体放弃质心补偿。**SparsePR v2**采用加权仿射岭回归，默认没有残差SVD或输出子空间截断；V不进入聚类特征，但进入路由评分。有限探针导致的预测张成空间与显式低秩输出截断也应区分。来源：[Token2Tile](https://arxiv.org/abs/2611.17930v1)、[SparsePR v2 §4、AppendixA–B](https://arxiv.org/html/2608.18484v2)。

**SageAttention3的正式会议是NeurIPS2025。** FP4推理本身免训练；SageBwd的8-bit前后向训练属于另一部分。MonarchRT同时报告训练与免训练结果，且95%有效因子稀疏不等于删除95%的attention元素。因此，已读文献不支持“90%–97%稀疏、四步几乎必然需要联合微调”的普遍结论。来源：[Sage3正式会议记录](https://proceedings.neurips.cc/paper_files/paper/2025/hash/4db397e0f760cc573c681e81a01a3dba-Abstract-Conference.html)、[MonarchRT原文](https://arxiv.org/abs/2602.12271v1)。

### 2.2 大倍数必须携带分母、硬件和计时范围

- SLA2 v2的**18.6×是attention kernel**。1.3B的整体报告为2.30×；14B整体报告4.35×明确排除CPU offloading。主表不能确认为固定四步实验。[SLA2 v2](https://arxiv.org/html/2602.12675v2)
- TurboDiffusion的100–200×和Spark的265×/220×计的是**去噪**，排除文本编码/VAE。两者同时改变采样评估数、稀疏结构和低比特执行。Turbo原报告量化质量指标NR，不能补造VBench。[Turbo](https://arxiv.org/html/2512.16093v1)、[Spark作者计时说明](https://pkumelon.com/blog/sparkdiffusion-high-sparsity-trap)
- Jet当前arXiv v1为**273×**；3177s的BF16基线是估算，11.64s使用TAEHV。保持Wan VAE时为15.64s、约203×。最高速度不能与Wan VAE的主质量表无条件拼接；附录对齐decoder和几何的质量/速度仍来自GB200/RTX5090两种设备。附件282×存在旧版内容来源线索，登记为版本未对齐，不武断认定为捏造。[Jet v1 Table8、AppendixA.15](https://arxiv.org/html/2611.33268v1)
- FVAttn的**4.41× attention、2.02–2.11× DiT**来自8×H20/NVLink；不是单卡13GiB的证据。[FVAttn §4、Tables1/4](https://arxiv.org/html/2607.16190v1)

### 2.3 目标函数需要写到实际测量对象

| 方法 | 实际优化或校准对象 | 不可替换成的说法 |
|---|---|---|
| HEART | 频率加权的单次完整去噪网络velocity输出误差；多个时间点校准 | 直接优化最终latent或运动方向 |
| ALLOT | 单cell velocity MSE × 由最终解码视频pixel MSE校准的轨迹gain；受实测latency约束 | 直接求解全轨迹精确latent L2最优 |
| DecoupAttn | 局部Wo投影失真 × 由最终latent误差标定的敏感度；可分预算代理 | 精确直接最小化最终视频全局误差 |
| InstaGen | 分别估计softmax分子和分母，尾部用逆包含概率加权 | 比值有限样本无偏，或最终运动方向无偏 |

来源：[HEART v2](https://arxiv.org/html/2605.14513v2)、[ALLOT §4与AppendixE](https://arxiv.org/html/2610.29441v1)、[DecoupAttn](https://arxiv.org/abs/2611.05917v1)、[InstaGen](https://arxiv.org/abs/2611.08610v1)。详细公式与假设在逐篇记录。

ALLOT的九项结果属于主试验50步的四个pipeline，按其定义为**六胜三平**。其win要求配对PSNR差的95% t区间下界大于零且平均LPIPS降低，VBench不参与该判定。FIS-DiT v2也不能概括成“只看Q与CLIP”：主表有Quality、Semantic/I2V和Total；MagCache默认fast的1.00×不是所有设置的上限，Force在四步Wan720p达到1.32×，同时质量有变化。来源：[ALLOT AppendixA、Table2](https://arxiv.org/html/2610.29441v1)、[FIS v2 Table1](https://arxiv.org/html/2605.11869v2)。

### 2.4 研究空白应缩到已读证据实际留下的范围

Spark已分析局部loss与终端漂移脱节；ALLOT已比较局部代理与最终视频敏感性；HEART已有逐头Q/K漂移刷新；RoLA包含运动合理性、运动次序等分项；Veda有人评Motion Quality；DecoupAttn有Dynamic Degree、fast-motion分组、worst-10%与失败样例。附件“代理失真尚未被揭穿”“前沿普遍未触及运动”的概括过强。

更具体、仍值得检验的命题是：**在相同四步权重、原生FFN和相同实际延迟预算下，终点保真改善是否与逐来源运动方向/时间曲线发生系统性冲突，以及哪个可控计算分支造成这种冲突。** 当前审计未发现与附件完全相同的逐片光流方向验收协议；这只是本次所读版本的检索结果，不是全领域不存在的证明。

## 3. 加速与质量共同记录：关键配置摘录

下表仅帮助阅读，不按跨论文速度排名。箭头为同文参照配置→方法配置；数值保留原分制。PSNR/SSIM/LPIPS列通常是方法相对Dense输出的距离。原文没给的字段保持NR。**同表或同方法关联不等于同GPU、同prompt/seed、同次运行同时测得**，配对强度见`pairing_evidence`。

| 方法与配置 | 加速记录及范围 | 同配置或明确关联的质量记录 | 来源与限制 |
|---|---|---|---|
| FIS-DiT Balanced，Wan2.2 T2V四步，720p×81，1×H20 | 269.1→127.6s；2.11× | Q .8846→.8845；Semantic .7678→.7610；Total .8612→.8598 | [v2 Table1](https://arxiv.org/html/2605.11869v2)；未证明全程原生FFN限制 |
| FIS-DiT Fast，同上 | 269.1→111.7s；2.41× | Q .8846→.8837；Semantic .7678→.7546；Total .8612→.8579 | 同表；更快配置的质量单列 |
| MagCache-Force，同一FIS复现配置 | 269.1→203.6s；1.32× | Q .8846→.8803；Semantic .7678→.7646；Total .8612→.8572 | 同表；不是MagCache原论文四步主张 |
| FVAttn p=.95，Wan2.2 I2V四步，720p×81，8×H20 | DiT38.59→19.10s；2.02× | VBench88.7→88.8；PSNR23.801；SSIM.8092；LPIPS.1045 | [Table1](https://arxiv.org/html/2607.16190v1)；排除编码/VAE，非单卡 |
| FVAttn p=.90，同上 | DiT38.59→18.30s；2.11× | VBench88.7→88.8；PSNR23.473；SSIM.8024；LPIPS.1091 | 同表；保留质量差异 |
| DFSAttn，Wan2.1四步 | 1.19×；该表绝对时间NR | AQ .3750→.3742；IQ .3618→.3580；MS .9804→.9810；SC .8540→.8523 | [Table6](https://arxiv.org/html/2605.23445v1)；BC等其余列见全表 |
| DecoupAttn，Wan2.1 T2V14B四步，480×832×81 | 主表DiT1.06×；独立完整计时16.399→15.658s≈1.047× | PSNR24.70；SSIM.889；LPIPS.057；主表六维VBench均值.8673 | [Tables1/7/27](https://arxiv.org/abs/2611.05917v1)；完整计时1×H800，质量与完整计时分表 |
| DecoupAttn，Wan2.2 T2V A14B四步 | 主表DiT1.07× | PSNR18.43；SSIM.634；LPIPS.202；六维VBench均值.8639 | 同文；不把其他模型1.65×移到Wan |
| MonarchRT微调95%，Wan1.3B DMD四步，RTX5090 | 作者整体7164.56→4866.97ms≈1.472× | Q .846→.842；Semantic .800→.788；Total .837→.832 | [Tables2/7](https://arxiv.org/abs/2602.12271v1)；因子稀疏，不是95%硬删 |
| MonarchRT免训练90%，Wan1.3B DMD四步 | 该配置延迟NR | 表中VBench列.846→.834；PSNR12.657；SSIM.364；LPIPS.585 | 同文Table4；不能接上一行的微调速度 |
| SLA2 v2，Wan1.3B，97% | attention97→7s；作者整体2.30×；18.6×另为kernel峰值 | IQ63.67→66.64；AQ64.41→64.62；MS98.95→98.04；SC95.40→94.83 | [Table1；§9.3/Fig5](https://arxiv.org/html/2602.12675v2)；主表步数NR，非逐项无损 |
| Spark，Wan2.1-14B，97%，RTX5090 | 去噪4769→18.0s≈265×；NFE100→3 | VBench83.69→83.15；VBench2 60.20→58.05 | [v2](https://arxiv.org/abs/2609.23153v2)；跨步数/训练组合，非四步净收益 |
| Jet与Turbo，77帧768×1280，3步TAEHV | 5090：Turbo27.33s，Jet11.60s | GB200：Turbo Q/S/T82.62/70.29/80.16；Jet85.00/78.88/83.78 | [AppendixA.15 Tables22/23](https://arxiv.org/html/2611.33268v1)；跨设备，非同运行配对 |
| Token2Tile b2.5%，Wan14B T2V，720p×81，8×H200 | 全请求136.0→88.4s；报告1.538× | PSNR27.48；SSIM.899；LPIPS.064；AQ59.04→58.94 | [Table1](https://arxiv.org/abs/2611.17930v1)；绝对时间舍入，主设置具体步数NR |
| InstaGen importance8+8+warmup，Wan14B，50步，1×H100 | 全请求1.65×；同表SVG-EAR1.48×、SVG2 1.53× | PSNR24.61；SSIM.871；LPIPS.083；IQ .6876→.6877；AQ .6676→.6701 | [Table1](https://arxiv.org/abs/2611.08610v1)；22个选择的运动prompt |
| Veda90%，Wan1.3B480p×81 | 58.5→37.6s≈1.556×；FLOPs5.82e16→2.46e16 | SC .940→.887；BC .969→.941；MS .977→.972；DD .844→.913；AQ .629→.543；IQ .670→.663 | [Table1](https://arxiv.org/html/2605.30325v1)；不能接Waver12B的5.1× |

Turbo原报告只有定性视频质量展示、CrossDistill墙钟NR、VSA各人评的参照臂不同、Sage3质量与速度表缺少严格配置绑定等情况，均在结果记录中明确保留。没有为了填满“速度—质量”表而补齐未报告值。

## 4. 指标和标准的提取原则

### 加速与资源

分别保存attention/kernel、单层、DiT、完整请求的绝对时间和speedup，理论FLOPs、有效/峰值TOPS、NFE、稀疏分支保留率、实际执行密度、帧/步骤选择率、路由/重排/通信开销、负载不均衡、校准GPU时、计划求解时间、摊销次数及峰值显存。**缓存容量不是完整进程峰值，理论FLOPs不是墙钟，稀疏比例没有跨算法统一分母。**

### 质量与保真

保存PSNR、SSIM、LPIPS、DISTS、MSE/相对L2、CLIP类指标、VBench总分与Quality/Semantic/I2V汇总、全部出现的逐维分数、VBench2、VQA-a/t、VisionReward、多seed特征距离、人评胜/平/负、失败分组和worst-tail。保持原0–1/0–100单位，保留均值、标准差/置信区间及样本单位。

本次指标定义与实现核对固定到[`Vchitect/VBench@fd18b3d`](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490），不表示各论文使用同一评价器版本，也未统一重算论文分数。Motion Smoothness由插帧误差构造；Dynamic Degree基于光流幅值门槛，聚合为达到动态条件的视频比例。二者都不直接测相对Dense的方向角保真。逐片IQ原始输出与数据集聚合还存在不同缩放层级。公式、实现与聚合细节见[指标标准](METRICS_AND_PROTOCOLS.md)和[机器定义](metric_definitions.json)。

### 实验标准与项目门槛

ALLOT的匹配时间容差和win规则、DecoupAttn的校准/验证/测试分离、全流程/DiT双计时与独立显存进程、CrossDistill的5 seed和bootstrap、Token2Tile的实际执行密度与nominal budget差别均已登记。**50源、>1.3×、约29s/13GiB、保护15%–25%头、刷新20%–30% query是附件的项目设定或待测超参数，不能写成社区公认标准。**

## 5. 全部25项重点文献的核验索引

| 稳定ID / 版本 | 文献 | 核验结论 | 四步适用范围 |
|---|---|---|---|
| L27 / 2版 | [SLA](https://arxiv.org/abs/2509.24006v2) | 方法分类基本正确；不得把稀疏核加速或多步微调结果当成四步免训练证据。 | 主表具体步数NR；非四步免训练不可行性证据 |
| L111 / 2版 | [SLA2](https://arxiv.org/abs/2602.12675v2) | v2的18.6×为attention kernel；14B整体时间排除CPU offload；训练SoftTop-k与推理hard Top-k分开。 | 主表四步身份未确证；不能移植组合分母 |
| L112 / 1版 | [TurboDiffusion](https://arxiv.org/abs/2512.16093v1) | 原组合为SLA + SageAttention2++ + rCM + INT8；大倍数是去噪时间，量化质量原报告NR。 | 多步teacher到通常3步student，不是固定四步增益 |
| L113 / 2版 | [SpargeAttention2](https://arxiv.org/abs/2602.13515v2) | Top-k+p与velocity蒸馏描述成立；已有人物倒退的可视化，不能说未观察运动问题。 | 训练稀疏算子；主表步数NR |
| L114 / 3版 | [SageAttention3](https://arxiv.org/abs/2505.11594v3) | 正式会议为NeurIPS2025；FP4推理免训练；与8-bit训练研究分开。 | Blackwell低比特稠密attention；未建立四步Wan完整配对 |
| L115 / 5版 | [VSA](https://arxiv.org/abs/2505.13389v5) | v5的粗分支既路由又补偿；Sparse-Distill50.9×与人评Distill-only的分母不同。 | v5有少步蒸馏；原微调与蒸馏结果分开 |
| L116 / 2版 | [SparkDiffusion](https://arxiv.org/abs/2609.23153v2) | 265×为50步CFG/NFE100到3步/NFE3的去噪提速；已有local-loss/terminal-drift代理失效分析。 | 训练与步数蒸馏组合；不能再当固定四步增益 |
| L117 / 3版 | [RoLA](https://arxiv.org/abs/2609.06712v3) | 非线性映射后施加RoPE；独立Wan2.2为40步，不能套用Spark三步；已有运动合理性与次序指标。 | 独立主表与三步Spark组合分开 |
| L118 / 2版 | [CrossDistill](https://arxiv.org/abs/2609.14725v2) | 高噪PCM/低噪DMD；有多seed多样性与bootstrap；NFE提速不能代替墙钟。 | 四步1+3明确；墙钟NR |
| L119 / 1版 | [JetDiffusion](https://arxiv.org/abs/2611.33268v1) | 当前v1为273×：估算BF16基线/实测TAEHV；同WanVAE约203×；主质量表不能接最高速度。 | 三步；decoder、估算分母及速度/质量不同GPU均显式记录 |
| L120 / 1版 | [MonarchRT](https://arxiv.org/abs/2602.12271v1) | 同时有免训练四步结果；95%是有效因子稀疏，不是删除95%attention元素。 | 四步有；免训练质量不能配微调95%速度 |
| L121 / 1版 | [FVAttn](https://arxiv.org/abs/2607.16190v1) | 1.34→1.08、4.41×、2.02–2.11×分别属于负载、attention、DiT；8卡条件不能推单卡显存。 | 4步LightX2V；8×H20/NVLink，非单卡 |
| L26 / 1版 | [DFSAttn](https://arxiv.org/abs/2605.23445v1) | 4步1.19×成立；与50步主表分开，4步禁用跨步mask复用并保留首步dense。 | 4步1.19×；v1 Table6 |
| L122 / 2版 | [HEART](https://arxiv.org/abs/2605.14513v2) | EBC是频率加权去噪velocity误差；已有逐头Q/K漂移刷新，不是末端latent目标。 | 本次核到50步；未见四步主表 |
| L42 / 1版 | [Veda](https://arxiv.org/abs/2605.30325v1) | 不是免训练：TripPool+可学MLP+KL、再微调backbone；34.2→66.4非Max/Min独立效应。 | 非固定四步免训练证据；有人评Motion Quality |
| L35 / 2版 | [FIS-DiT](https://arxiv.org/abs/2605.11869v2) | v2有4步2.11/2.41×及Q/S/Total；MagCache-Force可大于1×；末步dense。 | 4步T2V及8步I2V；未证全部主表在FFN全量保留下取得 |
| L123 / 1版 | [ALLOT](https://arxiv.org/abs/2610.29441v1) | 9项是六胜三平，按配对PSNR区间和LPIPS判；主实验50步；优化校准代理而非精确终点latent。 | 50步主实验；另30步鲁棒性，非四步验证 |
| L124 / 1版 | [DecoupAttn](https://arxiv.org/abs/2611.05917v1) | 有四步Wan与已公开代码；局部Wo投影误差×终点latent敏感性是可分代理；DiT和全流程速度分开。 | Wan2.1/2.2四步T2V明确；不是用户Wan2.2 I2V同配置 |
| L125 / 1版 | [InstaGen](https://arxiv.org/abs/2611.08610v1) | 1.65×对1.48×比较对象是SVG-EAR；分子分母无偏不代表比值或运动方向无偏。 | 主实验50步，未核到四步 |
| L126 / 1版 | [Token2Tile](https://arxiv.org/abs/2611.17930v1) | 含per-query centroid residual；1.48–1.54×在多模型多卡配置；8步另表。 | 8步H3有；未核到四步Wan |
| L127 / 2版 | [SparsePR](https://arxiv.org/abs/2608.18484v2) | v2为加权仿射岭回归，默认B为d×d无输出子空间截断；V只参与路由分数，不参与聚类特征。 | 未核到四步主结果；在线探针成本纳入密度 |
| L128 / 4版 | [SVG2](https://arxiv.org/abs/2505.18875v4) | 语义重排与变长块选择；质量、速度和实际密度应按同配置；不等于SVG原版。 | 最新v4多步主结果，未核到四步 |
| L129 / 2版 | [SVG-EAR](https://arxiv.org/abs/2603.08982v2) | 参数免训练centroid补偿与error-aware路由；目标近似有归一化等条件。 | 未核到四步主结果 |
| L130 / 5版 | [PISA](https://arxiv.org/abs/2602.01077v5) | v5为piecewise Taylor补偿，保留零阶尾部与全局一阶统计；不是硬删尾部。 | 未核到四步主结果 |
| L131 / 1版 | [Sparse Attention Survey](https://arxiv.org/abs/2611.21029v1) | 综述分类包含support construction、auxiliary机制和systems；不提供自己的实测速度质量主表。 | 综述，不能当单项性能实验证据 |

支持文献的SageAttention v6与正式会议目录作者名单不同，FlashAttention的Daniel Y. Fu/Dan Fu也有原站写法差异。[书目记录](supporting_bibliography.json)分别保留；BibTeX统一以明确arXiv版本为被引用对象，会议身份另注，避免合成不存在的版本。

## 6. 内部证据与后续研究结论

本次检查的仓库证据提交是`1df591bc756371c1807cc780d2bdeca5745cf535`，并对照main旧提交及可用文件检索。未定位到`FFNDS-eight-tests.html`和`FFNDS-evidence-v2.zip`。附件本身已经声明未直接读取两包，因此本次延续其“待原包核验”身份；**47/50、6/50、31/50、56/131、29.82s/13.07GiB均未升级为本次独立实测**。查找未命中也不证明包不存在。

数学上，固定P、探针目标与线性T时，底座变化C引起的读出变化是`(I−TP)C`；要进一步等于零还需C处在TP的不动子空间。调度系数比3不等于误差传播增益；传播Jacobian解释是局部线性化。门控后的内积是`Σg_i²e_i c_i`，是否翻转取决于坐标重加权。完整条件见[内部主张核验](ATTACHMENT_CLAIMS_AND_INFERENCE.md)。

E1去掉读出分支能检验该分支的净效应，但不足以单独证明“低秩必然抹平运动”，或把剩余退化唯一归于路由。E2可以检验3D路由、统计量和选择性刷新，但Veda的有训练收益不能直接移植，高/低噪专家同编号head也不保证功能对应。E3应分别保留作者完整算法与受其启发的目标函数消融。有限候选失败只能界定已测方法与预算，不能证明所有四步免训练方法都无法超过1.3×。

本次更新进入参考文献与研究导航；没有以文献核查改变项目默认方法，也没有生成新的GPU实验或人工视频判读。
