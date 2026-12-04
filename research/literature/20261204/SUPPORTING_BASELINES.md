# 附件中的基础算子与缓存基线

这些来源补足附件E3和蒸馏组合中的简称，不与本目录25项重点文献的全文核读范围混计。

## SageAttention 与 FlashAttention 的类别

FlashAttention原始工作是通过IO组织、分块和在线softmax执行的**精确稠密注意力**。SageAttention是保留完整注意力支持、降低部分矩阵乘精度的**量化稠密注意力**。因此附件“稠密低比特基线：SageAttention / FlashAttention”的标题应拆开。使用FlashAttention的FP8特定实现时仍须明确版本；不能以整个家族名称代替dtype、GPU支持和误差口径。

SageAttention、SageAttention2/2++、SageAttention3并非可任意替换的同一个实验。TurboDiffusion的实际组合以及Sage3对Blackwell的要求见训练组核读记录。

### SageAttention v6 的原始视频质量与算子速度

来源：[arXiv:2410.02367v6](https://arxiv.org/html/2410.02367v6)，Tables7、8、11。作者Jintao Zhang、Jia Wei、Haofeng Huang、Pengle Zhang、Jun Zhu、Jianfei Chen；首发2024，ICLR2025版本。Table7测实际模型形状的attention吞吐，**不是完整CogVideoX视频延迟**。

| 配置 | 速度对象 | 速度值 | 质量来源 |
|---|---|---|---|
| CogVideoX，RTX4090，Q/K/V=(2,30,17776,64)，FlashAttention2 | attention吞吐 | 163.37 TOPS | Table8 full precision |
| 同形状SageAttention | attention吞吐 | 327.57 TOPS，2.01× | Table8 SageAttention |

| CogVideoX Table8方法 | CLIPSIM↑ | CLIP-T↑ | VQA-a↑ | VQA-t↑ | FScore↑ |
|---|---:|---:|---:|---:|---:|
| Full precision | 0.1837 | 0.9976 | 68.962 | 75.925 | 3.7684 |
| SageAttention | 0.1836 | 0.9976 | 68.839 | 75.037 | 3.8339 |

两张表记录同一模型家族的不同测量对象；论文没有给出这里的完整视频延迟/峰值显存，不能把2.01×写成四步Wan成片提速。Table11另有明确的同模型消融：固定per-token方案SAGEAttn-T为292.17 TOPS/CLIPSIM0.1827，自适应方案为327.57 TOPS/0.1835。以上原始质量指标与VBench AQ/IQ不是同一列。

来源：[FlashAttention NeurIPS2022正式记录](https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract.html)、[作者FlashAttention实现](https://github.com/Dao-AILab/flash-attention)、[作者SageAttention实现](https://github.com/thu-ml/SageAttention)。本节核读FlashAttention正式摘要与作者仓库类别，没有把其LLM训练性能数字移作视频实验结果。

## TeaCache / MagCache 的“1.00×”属于具体四步配置

TeaCache原题为 *Timestep Embedding Tells: It's Time to Cache for Video Diffusion Model*，CVPR2025；利用时间调制输入差异估计输出变化以决定缓存。MagCache原题为 *MagCache: Fast Video Generation with Magnitude-Aware Cache*，NeurIPS2025；以残差幅值规律和误差模型控制跳算。

附件1.00×可追溯到FIS-DiT对默认/fast缓存设置的实验；它不是这两个方法在所有视频生成模型上的速度上限。FIS v2的Wan四步720p中，同一Dense为269.1s；MagCache-Fast269.1s（1.00×，Q/S/Total=.8846/.7678/.8612），MagCache-Force203.6s（1.32×，.8803/.7646/.8572）。完整主表在系统组核读记录。

原工作身份来源：[TeaCache CVPR原文](https://openaccess.thecvf.com/content/CVPR2025/papers/Liu_Timestep_Embedding_Tells_Its_Time_to_Cache_for_Video_Diffusion_CVPR_2025_paper.pdf)、[MagCache正式记录](https://proceedings.neurips.cc/paper_files/paper/2025/hash/311207bb626e36a8f1d3eb92aa67af22-Abstract-Conference.html)。本节未重跑它们原始多步主表；四步比较来自FIS的复现配置。

## rCM 的身份与组合分母

rCM在这里是 *score-regularized continuous-time consistency model*，对应 *Large Scale Diffusion Distillation via Score-Regularized Continuous-Time Consistency*，arXiv:2510.08431，ICLR2026。它通过蒸馏降低采样调用数，本身不等于SLA稀疏核。论文摘要报告1–4步与15–50×采样提速，是原模型到少步学生的比较；在已经四步的FFNDS模型上不能再次计入这个倍数。

来源：[ICLR2026原文记录](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0534abc9e6db91683d82186ef0d68202-Abstract-Conference.html)、[官方代码](https://github.com/NVlabs/rcm)。本节身份与定义核对到正式摘要，具体速度/质量配对以TurboDiffusion和相关蒸馏论文实际表格为准，不补造四步Wan指标。
