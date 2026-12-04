# 加速、质量与验收口径

核验日期：2026-12-04。本文与本目录逐篇核读记录和成对结果表共同使用。论文数值是作者报告；本次工作没有重新执行 GPU 生成。`NR` 表示在已核读来源中未报告，`UNVERIFIED` 表示尚无可独立复核的证据；二者都不填零。

## 1. 每一行结果必须同时绑定速度与质量

一个可比较的实验行至少包含：论文及版本、表号、方法配置、参照臂、模型与检查点、T2V/I2V/自回归任务、分辨率、帧数和播放帧率、采样步数与实际模型调用数 NFE、CFG、精度、GPU型号及卡数、batch、计时边界、速度和质量。缺项原样标记。

相同方法的最快配置与最高质量配置不能合并成一个结果。跨论文的加速比也不能相乘或直接排名；只有分母相同、系统范围相同的比较才有这个意义。单算子加速、DiT 去噪加速、完整请求加速分别存储。

配对证据也须分级：同表同配置；不同表但论文明确使用同一配置；只确认同模型/同方法；以及速度和质量采用不同参照。后两类保留各自数值与缺项，不宣称来自严格匹配的同一运行。`paired_results`是用于关联审阅的记录名，其`pairing_evidence`和备注限定实际可比范围。

| 加速或资源指标 | 定义与单位 | 记录要求 |
|---|---|---|
| 绝对延迟 | ms/attention call、s/DiT rollout 或 s/video request | 原始 baseline 和 candidate 均保留；区分 CUDA event 和同步墙钟 |
| 加速比 | `T_baseline / T_method` | 指明参照是 SDPA、FlashAttention-2/3/4、原生50步还是同一四步模型 |
| 耗时下降 | `1 - T_method/T_baseline` | 与加速倍数不同；1.3×对应23.08%耗时下降 |
| 完整请求 | 文本编码、模型/专家搬运、去噪、VAE、输出写出中实际包含的阶段 | 不因论文使用“end-to-end”一词就默认包含所有阶段 |
| NFE | 网络评估数；同时记录实际forward调用与条件/无条件样本等效评估 | CFG可分两次forward，也可合为一次batch forward；50步CFG常对应100次条件分支等效评估，未必100次API调用。自回归每块的上下文刷新另记 |
| 生成吞吐 | 生成帧数/实测时间，或视频数/时间 | 与视频文件的播放fps分开；batch、pipeline warm-up写明 |
| 稀疏度 | 明确定义为省略的token pairs、blocks、算术量或因子化有效操作比例 | 97%稀疏不等于97%总推理时间省略；Monarch的有效稀疏度不能当成删去同等比例注意力权重 |
| 保留密度 | `1 - sparsity`，仅在相同定义下成立 | Top-k的k、Top-p的概率质量阈值、实际平均density分别记录 |
| 实际FLOPs/MAC、TFLOP/s | 作者采用的运算计数与实测吞吐 | 包括路由、重排、补偿、采样、cache刷新；不可只记稀疏QK/PV |
| 峰值显存 | bytes/GiB或GB，allocated/reserved/驱动进程峰值 | `GiB=2^30 bytes`；记录VAE、offload、双专家是否驻留、多卡每卡或总和 |
| 历史状态 | 持久缓存的字节数和生命周期 | 与临时workspace、模型权重、运行整体峰值分开 |
| 负载不均衡 | 采用原论文的公式，例如每卡最大工作量/均值 | 算术负载、实际执行时间、通信负载不得混为一个指标 |
| 校准/训练成本 | 来源数、样本或clips、iterations、GPU-hours、模型调用数和计划文件大小 | “免训练”可以有离线校准和在线拟合；报告摊销次数 |
| 统计稳定性 | 配对重复的分布、CI、计时顺序 | 冷启动、编译、预热、CPU offload、I/O是否计入必须明确 |

## 2. 质量指标的对象与方向

### 2.1 Dense-reference 相似度

| 指标 | 数学对象或实现 | 方向与边界 |
|---|---|---|
| PSNR | `10 log10(MAX^2/MSE)`，单位dB；确认pixel范围、逐帧平均或先合并MSE | 越高越接近对应Dense输出；不能单独判断文本遵循、动作合理性和人类偏好 |
| SSIM | 局部亮度、对比度和结构相似度 | 通常越高越接近参照；记录window、range、逐帧/全视频聚合 |
| LPIPS | 指定感知网络的特征距离 | 越低越接近参照；Alex/VGG版本、resize和帧采样不可省略 |
| RGB MSE/RMSE | 解码像素配对误差；RMSE为MSE平方根 | 0–255与0–1表示下，RMSE相差255倍、MSE相差65025倍；PSNR的MAX同步缩放则不变 |
| 终点latent误差 | MSE、L2、relative L2、relative squared L2分别登记 | `||e||/||z||`和`||e||²/||z||²`不是同一个指标；明确参照轨迹 |
| 算子相对误差、cosine、RMSE | QK、attention输出、output projection后或门后张量 | 记录比较位置和归一化轴；不自动成为成片质量指标 |

PSNR/SSIM/LPIPS提供的是与所选参照一致性的证据。参照视频本身可能存在伪影或语义错误。与Dense更接近及对用户更好看，是可以同时报告的两个问题。

### 2.2 VBench 的细项与聚合

以下实现核对固定到 Vchitect/VBench 提交 `fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490`。论文可能使用更早版本；下列口径不反向替换作者原始评分。

| 指标 | 官方实现的测量对象 | 数值和聚合要点 |
|---|---|---|
| Subject consistency (SC) | DINO帧特征与首帧及邻帧的非负截断cosine均值 | 越高越一致；单进程按帧对加权，分布式汇总按视频平均；等长视频一致。与I2V输入图主体一致性不同 |
| Background consistency (BC) | CLIP帧特征与首帧及邻帧的非负截断cosine均值 | 越高越一致；官方按帧对聚合；不是背景光流方向 |
| Temporal flickering (TF) | 相邻图像绝对差的归一化统计 | 设计要求静态视频；该函数本身不自动筛除运动或运动补偿，不替代运动补偿后的闪烁测量 |
| Motion smoothness (MS) | 用隔帧插值预测中间帧，再与真实中间帧比较 | `1 - mean_absolute_pixel_error/255`；静止视频也可能高分，无通用合格阈值 |
| Dynamic degree (DD) | RAFT光流幅值与视频级移动判定 | 官方先取最快5%像素的幅值均值，再阈值化成每片布尔值，最终平均为动态视频比例；不是连续运动速度 |
| Aesthetic quality (AQ) | LAION aesthetic predictor对CLIP特征评分 | 官方除以10后逐视频平均；论文可再乘100。0.625、62.5和原始6.25需要分清 |
| Imaging quality (IQ) | MUSIQ逐帧图像质量预测 | 官方每片`video_results`保留原始均分，汇总`all_results`除以100；读逐片JSON时须特别检查尺度 |
| Object class / Multiple objects / Human action / Color | 对象、数量、动作、颜色的语义符合程度 | 不同检测/识别模型实现，不能把其中一项称完整语义分 |
| Spatial relationship / Scene / Appearance style / Temporal style / Overall consistency | 空间、场景、风格与整体文本一致性 | 原始分、归一化分和合成分须分别记录 |
| I2V subject / I2V background / Camera motion | 输入图主体与背景一致性、提示相机运动 | T2V质量项不能代替这三项；I2V与T2V总分权重不同 |
| VBench-2.0细项 | 如Motion Rationality、Motion Order Understanding、Dynamic Spatial Relationship等 | 属于另一评测套件；保留原名与版本，不能统一改成VBench MS |

官方归一化形式为 `(score-min)/(max-min)`。T2V质量组中SC、BC、TF、MS、AQ、IQ权重各1，DD权重0.5；总分按Quality:Semantic=4:1组合。I2V质量组不含TF，I2V分与Quality按1:1组合，camera motion在I2V组权重0.1、两个图像一致性项各1。原始归一化上下限已登记到 `metric_definitions.json`；它们是排行榜映射常数，**不是方法验收阈值**。

DD实现默认约8fps抽帧，幅值门槛为 `6 * min(H,W)/256`，超过门槛的帧对数须达到 `round(4 * sampled_frame_count/16)`。这一计数和连续的40点光流曲线应分别存储。49.76、62.5等美学分只有确认乘100后才能称为0–100分制。

来源：[官方指标源码](https://github.com/Vchitect/VBench/tree/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/vbench)、[聚合权重与归一化常数](https://github.com/Vchitect/VBench/blob/fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490/scripts/constant.py)。

### 2.3 其他质量和结构指标

| 类别 | 需要记录的内容 | 解释边界 |
|---|---|---|
| CLIP score / CLIPSIM / CLIP-temp / CLIP-IQA | 图文、帧间或图像质量所用编码器、输入、scale和聚合 | 名称包含CLIP不意味着同一指标；不可合并为一列 |
| FID / FVD | 特征网络、样本量、数据集和估计方法 | 分布距离越低越好；小样本偏差和参考分布必须写明 |
| 多样性 | 同prompt多seed在指定视频编码器上的距离/分散度 | 与不同prompt总体多样性分开；高多样性不保证高质量 |
| VQA-a / VQA-t、VisionReward | 指定视频美学/技术质量评估器和奖励模型 | VQA-a/t不是视觉问答准确率，也不等于VBench AQ/IQ；保留模型版本和原始尺度 |
| Flow score (FScore) | 论文采用的光流幅值或运动统计 | 不是检测任务的F1，也不自动表示运动正确性；按论文定义记录 |
| 人工SBS/偏好 | prompts、视频数、评审人数、盲化、胜/平/负、质量维度 | overall、motion quality、instruction following分开；胜率的平局处理不能省略 |
| Tile Recall@k | 预测重要块与oracle重要块的重合率 | 指明oracle、top-k、池化和块形状；34.2→66.4不等于最终运动质量提升 |
| Router KL、MSE、validation loss | 掩码估计或稀疏训练的代理目标 | 与成片质量并列报告；不可用其下降直接宣告终端改善 |
| 单次去噪网络末端velocity输出误差 | 完整网络输出v的误差，可能有频率加权；可在多个采样时间点校准 | 与单头误差、最后一个采样步、终点latent误差及像素误差区分 |

## 3. 附件自定义的运动指标尚需锁定实现

附件没有给出“方向偏移”的唯一公式。当前活跃研究分支 `1df591bc756371c1807cc780d2bdeca5745cf535` 中可定位的既有连续运动统计，使用832×480、81帧、16fps视频的40对间隔两帧图像：对每对取RAFT最快5%像素的平均位移，然后形成40点曲线。报告明确说明它只测幅度，不测运动语义和方向。

来源：[既有运动定义](https://github.com/Qesire/FFNDS/blob/1df591bc756371c1807cc780d2bdeca5745cf535/reports/20261201/unified-probe-calibration/MOTION_IN_FINISHED_VIDEOS.md)。本次未找到附件所称 `FFNDS-eight-tests.html`、`FFNDS-evidence-v2.zip` 的对应树路径，不能把既有三源定义自动套到附件新50源计数。

后续登记方向指标时，应直接给出实际代码函数、光流模型、坐标对应和有效运动掩码。逐像素夹角、全场平均向量夹角、主方向角差、latent帧差cosine分别衡量不同对象。静止像素方向不稳定；镜头平移、遮挡和多个反向运动区域也会改变解释。若使用Dense作参照，结论写作“方向保真”，动作是否符合提示和物理规律另行评估。

## 4. 哪些是论文标准，哪些只是附件提案

| 项目 | 当前身份 | 可采用的准确表述 |
|---|---|---|
| 50个来源全量 | 附件拟定的本项目样本规模 | 固定评测集设计，非行业充分性保证 |
| 三源只排错 | 附件研究纪律 | 合理限制探索性证据范围；不由文献推出唯一可用样本数 |
| 62.5美学门槛 | 附件既定目标，原始冻结协议未定位 | 保留为待核目标，不升级为VBench公认合格线 |
| 1.3×加速门槛 | 附件论文分支的建议条件 | 需要绑定同四步Dense和完整请求范围；不是理论极限 |
| 约29s/13GiB | 附件指定硬件配置的目标区间 | 硬件、模型、offload、VAE未知前不可跨配置使用 |
| Top15%–25%保护头 | 附件候选超参数 | 尚无来源证明是最优比例 |
| 其余75%–85%压预算 | 附件候选超参数 | 不能先验把这些头解释为静态/空间头 |
| Top20%–30% query重路由 | 附件候选超参数 | 需记录Q/K/V更新、缓存开销和等预算对照 |
| 联合通过率 | 本项目拟定评价函数 | 每个阈值、容许退化、配对参照、缺失值处理需预先定义 |
| 显著改善/无质量损失 | 统计结论 | 必须对应预先定义的效应/非劣界及不确定性；均值接近不等于统计非劣 |

如果同一50源已用来选头、定阈值和淘汰构造，它们就是开发数据。应保留这些结果，并在独立冻结来源上确认最终结论；或明确以来源为单位进行嵌套划分。层、头、帧、seed的重复观测不自动增加独立来源数。

本次只校正文献与评价口径，不将附件候选阈值写入运行配置，也不登记新GPU结果。
