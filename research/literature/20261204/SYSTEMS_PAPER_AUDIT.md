# 五篇稀疏系统文献核验与指标原表

核验日期：2026-12-04。附件中 FVAttn、DFSAttn、HEART、Veda、FIS-DiT；读原始论文正文与附录，未运行复现实验。

论文报告值不等于本项目复测；未写明的batch、精度、重复计时次数、置信区间、峰值显存均保留unknown。数字表为事实摘录。

**关键修订**：Veda须归入有训练方法；HEART已实现按头QK漂移刷新与频率加权去噪输出预算；FIS-DiT应按v1/v2锁定指标，且默认最后一步dense；FVAttn是8卡系统结果；DFSAttn四步1.19倍确有原表依据。

以下表格保存成对速度与质量。`NR`为未报告，不填0。模型/硬件/范围由各篇“实验协议”约束。所有主表数值均为作者报告，尚未在FFNDS重跑。

## 待索引分配 · FVAttn

**FVAttn: Adaptive Sparse Attention with Runtime Load Balancing for Video Generation**。arXiv:2607.16190v1，2026-07-17。arXiv preprint；本次未发现会议录用声明。

作者：Hao Liu, Chenghuan Huang, Ye Huang, Zhiying Wen, Hao Liu, Mohan Zhang, Chen Li, Ziyang Ma, Jing Lyu, Jiangsu Du。

**训练分类**：免训练；基于现成4步LightX2V LoRA模型

**机制**：Top-p+Top-k下限、Hilbert分块前端；当前mask物化后统计每头工作量，RLB按头P2P迁移修复多卡关键路径；SASA把非关键rank空闲时间转为补充块；异步重叠调度/迁移。

### 来源与阅读范围

- [https://arxiv.org/abs/2607.16190](https://arxiv.org/abs/2607.16190)：身份、日期、摘要。
- [https://arxiv.org/html/2607.16190v1](https://arxiv.org/html/2607.16190v1)：全文、方法、§4设置、Tables1–5。
- [https://arxiv.org/pdf/2607.16190](https://arxiv.org/pdf/2607.16190)：PDF共14页；实验页8–12核对。

### 附件说法核查

| 附件说法 | 判断 | 校正/范围 |
|---|---|---|
| Wan2.2蒸馏模型、1.34→1.08、4.41×、2.02–2.11× | 数值正确但需带上多卡与计时范围 | 8×H20/NVLink，4步I2V 720p81帧。1.34→1.08是RLB阶段；4.41×为加RLB+SASA+Overlap后的attention段；2.02/2.11×为DiT段。 |
| 运行时P2P重头迁移和空闲块填充 | 正确 | 每rank至多迁移一个本地头，约20%；并非任意跨节点通信方案。 |
| 可作为单卡~13GiB/端到端基线 | 不支持该延伸 | 论文没有相应单卡峰值显存数据，且DiT计时排除文本编码和VAE。 |

### 实验协议

```json
{
  "models": [
    "Wan2.2-I2V-14B",
    "Wan2.2-Animate-14B",
    "Wan2.1-T2V-14B"
  ],
  "distillation": "LightX2V 4-step distilled LoRA",
  "steps": 4,
  "resolution": "720p",
  "frames": 81,
  "latent_frames": 21,
  "tokens_per_latent_frame": 3600,
  "hardware": "8×NVIDIA H20；NVLink；Ulysses SP=8；CUDA13.1",
  "evaluation_cases": {
    "T2V": 946,
    "I2V": 1118,
    "Animate": 20
  },
  "paired_reference": "same prompt and seed，FlashAttention output",
  "dense_warmup": "首25%去噪步dense，即4步中的首步",
  "attention_timing": "sequence-to-head All-to-All到reverse All-to-All，含路由/调度/稀疏执行",
  "dit_timing": "全部采样步的denoising transformer；排除text encoding与VAE encoding/decoding",
  "main_top_p": [
    0.95,
    0.9
  ],
  "thresholds": {
    "imbalance_sasa": 1.05,
    "imbalance_rlb": 1.1,
    "augmentation_coefficient": 0.8,
    "relative_slack_trigger": 0.07,
    "max_migrated_heads_per_rank": 1
  },
  "batch": null,
  "precision": null,
  "peak_vram": null
}
```

### 指标与标准

| 指标 | 方向 | 单位 | 测量对象/公式 |
|---|---|---|---|
| VBench | up | percent | 官方T2V/I2V评价协议的汇总质量分；不同任务口径需保留 |
| PSNR | up | dB | 相对同prompt/seed FlashAttention视频；data range及帧聚合细节未在§4.1明确 |
| SSIM | up | dimensionless | 对dense参考视频的结构相似性；窗口实现未明示 |
| LPIPS | down | dimensionless | 对dense参考视频的感知距离；backbone未在该节明示 |
| CLIP-Sim | up | dimensionless | 与dense输出的CLIP相似性；不同于文本-视频CLIP-Score |
| DiT latency | down | s | 全采样DiT，排除编码/VAE |
| Attention latency | down | ms | 含SP通信、路由、调度的attention阶段 |
| Speedup | up | x | 同计时范围dense latency / method latency |
| Load imbalance rho | down_toward_1 | ratio | max_r L_r / mean_r L_r；L_h为每query平均保留key块数，L_r为本地头之和；rho=max_r(L_r)/(sum_r(L_r)/R) |
| Standalone overhead / visible overhead | down | ms; percent | 单独执行成本/重叠后仍位于关键路径的增量成本 |
| Net runtime gain | up | time | 关键路径工作量节省减通信、调度、补块成本；G=K-P-C-A |

### 成对结果与关键消融

#### Table1-I2V

| method | top_p | VBench_percent | PSNR | SSIM | LPIPS | CLIP_Sim | DiT_s | speedup |
|---|---|---|---|---|---|---|---|---|
| FlashAttention | NR | 88.7 | NR | NR | NR | NR | 38.59 | 1 |
| SageAttention | NR | 88.7 | 25.414 | 0.842 | 0.0868 | 0.9922 | 21.2 | 1.82 |
| SVG2 | 0.8 | 88.7 | 22.967 | 0.7947 | 0.116 | 0.9889 | 29.96 | 1.29 |
| SpargeAttention | 0.95 | 88.3 | 22.4 | 0.7728 | 0.1261 | 0.988 | 19.92 | 1.94 |
| SpargeAttention | 0.9 | 88.2 | 21.477 | 0.7425 | 0.1472 | 0.9857 | 19.23 | 2.01 |
| SpargeAttention+db-SP | 0.9 | 88.2 | 21.477 | 0.7425 | 0.1472 | 0.9857 | 19.09 | 2.02 |
| SpargeAttention+RLB+SASA | 0.9 | 88.3 | 21.807 | 0.7513 | 0.1381 | 0.9865 | 18.84 | 2.05 |
| FVAttn | 0.95 | 88.8 | 23.801 | 0.8092 | 0.1045 | 0.9906 | 19.1 | 2.02 |
| FVAttn | 0.9 | 88.8 | 23.473 | 0.8024 | 0.1091 | 0.9903 | 18.3 | 2.11 |

#### Table1-T2V

| method | VBench_percent | PSNR | SSIM | LPIPS | CLIP_Sim | DiT_s | speedup |
|---|---|---|---|---|---|---|---|
| FlashAttention | 81.3 | NR | NR | NR | NR | 34.7 | 1 |
| FVAttn p=.90 | 81.6 | 19.585 | 0.7454 | 0.1411 | 0.9849 | 14.96 | 2.32 |
| SpargeAttention p=.90 | 80.9 | 17.161 | 0.6438 | 0.2119 | 0.9746 | 15.69 | 2.21 |
| SpargeAttention+db-SP | 80.9 | 17.161 | 0.6438 | 0.2119 | 0.9746 | 15.47 | 2.24 |
| SpargeAttention+RLB+SASA | 81 | 18.571 | 0.6999 | 0.17 | 0.9812 | 15.31 | 2.27 |

#### Table2-Animate

| method | PSNR | SSIM | LPIPS | CLIP_Sim | DiT_s | speedup |
|---|---|---|---|---|---|---|
| FlashAttention | NR | NR | NR | NR | 36.95 | 1 |
| SageAttention | 22.259 | 0.8386 | 0.1131 | 0.9871 | 17.96 | 2.06 |
| FVAttn-Base p=.95 | 22.182 | 0.8343 | 0.1239 | 0.9848 | 16.4 | 2.25 |
| FVAttn p=.95 | 22.64 | 0.8488 | 0.1066 | 0.9873 | 15.21 | 2.43 |
| FVAttn-Base+db-SP | 22.182 | 0.8343 | 0.1239 | 0.9848 | 15.51 | 2.38 |
| Jenga | 21.534 | 0.8256 | 0.1314 | 0.9831 | 22.24 | 1.66 |
| FVAttn p=.90 | 21.512 | 0.8257 | 0.1291 | 0.9851 | 14.79 | 2.5 |
| SpargeAttention Top-k=.60 | 21.188 | 0.8169 | 0.14 | 0.9824 | 15.71 | 2.35 |
| SVG2 p=.95 | 21.002 | 0.8167 | 0.1389 | 0.9817 | 29.14 | 1.27 |

#### Table4-runtime

| method | attention_ms | rho | attention_speedup |
|---|---|---|---|
| FlashAttention | 165.6 | 1 | 1 |
| FVAttn-Base p=.95 | 45.91 | 1.34 | 3.61 |
| +RLB | 41.32 | 1.08 | 4.01 |
| +RLB+SASA | 41.33 | 1.01 | 4 |
| +RLB+SASA+Overlap | 37.54 | 1.01 | 4.41 |
| +db-SP | 44.17 | 1.22 | 3.75 |

#### Table5-overheads

| component | standalone_ms_approx | standalone_percent | visible_ms_approx | visible_percent |
|---|---|---|---|---|
| density_exchange | 0.3 | 0.72 | 0.1 | 0.27 |
| balance_plan | 0.5 | 1.21 | 0.1 | 0.27 |
| P2P | 0.6 | 1.45 | 0.1 | 0.27 |
| augmentation | 0.5 | 1.21 | 0.2 | 0.53 |
| head_order | 0.1 | 0.24 | 0.1 | 0.27 |
| other | 0.6 | 1.45 | 0.1 | 0.27 |
| total | 2.6 | 6.28 | 0.7 | 1.87 |

### 解释边界

- 这些速度适用8卡H20 NVLink，不能外推单卡A100或PCIe多卡。
- 无本文所需峰值显存实测；不支持~13GiB边界结论。
- 未提供逐片光流方向误差指标。

## L26 · DFSAttn

**DFSAttn: Dynamic Fine-grained Sparse Attention for Efficient Video Generation**。arXiv:2605.23445v1，2026-05-22。ICML 2026; PMLR 306:44976–44992。

作者：Jie Hu, Zixiang Gao, Yutong He, Kun Yuan。

**训练分类**：免训练

**机制**：全局3D Hilbert token重排；block128与subblock16分层打分；mask缓存与随步递减的保留预算；cross-attention保持dense。

### 来源与阅读范围

- [https://proceedings.mlr.press/v306/hu26p.html](https://proceedings.mlr.press/v306/hu26p.html)：正式会议与作者记录。
- [https://arxiv.org/html/2605.23445v1](https://arxiv.org/html/2605.23445v1)：全文；§6；AppendixB/C；Tables2/5/6。
- [https://github.com/jessica-hujie/DFSAttn](https://github.com/jessica-hujie/DFSAttn)：作者README默认参数，未审计运行代码。

### 附件说法核查

| 附件说法 | 判断 | 校正/范围 |
|---|---|---|
| 附录有4步Wan2.1、1.19×，MS近似dense | 正确 | LightX2V 4步蒸馏Wan2.1；首步dense；明确禁用mask reuse；Table6是5个VBench分项，不是总分。 |
| 因少步限制复用收益，1.19×是四步免训练参考线 | 作为该配置观测正确，不能作为通用上界 | 论文文字同时出现禁用复用与recomputed every three subsequent steps，表述有歧义；复现须确认实际剩余3步逐步重建，而不是照搬默认cache interval12。 |
| 3D Hilbert+层次块打分+缓存 | 正确 |  |
| 仅汇总指标 | 需修正 | 其报告AQ/BC/IQ/MS/SC分项及PSNR/SSIM/LPIPS；4步表未报告PSNR等。 |

### 实验协议

```json
{
  "main_models": [
    "Wan2.1-T2V-14B, 720p81f",
    "HunyuanVideo-T2V-13B, 720p129f"
  ],
  "main_steps": 50,
  "hardware": "H100；CUDA12.4；FlashAttention-2 dense基线；MIT Block-Sparse-Attention稀疏核",
  "dataset": "Penguin Benchmark prompts；本次读到段落未明确prompt数",
  "sparse_warmup": "首25%步dense；Wan首Transformer block也dense",
  "gamma_note": "gamma=K/M为保留比例（论文称sparsity budget）；与移除率1-gamma分开",
  "keep_budget_schedule": [
    0.3,
    0.2,
    0.1
  ],
  "block_tokens": 128,
  "subblock_tokens": 16,
  "main_mask_refresh_interval": 12,
  "system_optimizations": "E2E还整合Sparse-VideoGen快速QK-Norm/RoPE核",
  "distilled": "LightX2V Wan2.1-Distill-Models，4步，mask复用禁用，首步dense；Table6未逐项重复GPU/frames/参数规模，因此不应补造独立确认",
  "scalability_hardware": "AppendixC.1 A100，与主表H100不同",
  "peak_vram": null,
  "batch": null,
  "precision": null
}
```

### 指标与标准

| 指标 | 方向 | 单位 | 测量对象/公式 |
|---|---|---|---|
| PSNR | up | dB | 对dense生成视频的保真度；实现细节需跟评测代码 |
| SSIM | up | dimensionless | 对dense生成视频的结构相似性 |
| LPIPS | down | dimensionless | 对dense生成视频的感知距离 |
| AQ | up | Table2:0–100; Table6:0–1 | VBench aesthetic quality |
| BC | up | Table2:0–100; Table6:0–1 | VBench background consistency |
| IQ | up | Table2:0–100; Table6:0–1 | VBench imaging quality |
| MS | up | Table2:0–100; Table6:0–1 | VBench motion smoothness |
| SC | up | Table2:0–100; Table6:0–1 | VBench subject consistency |
| Attention score recall | up | ratio | 原始dense softmax注意力总质量的保留比例；不是Veda的tile Recall@k；\|\|A⊙M\|\|_1 / \|\|A\|\|_1 |
| Sparsity | resource tradeoff | percent | 被省略的attention计算比例；与保留预算gamma含义相反 |
| Latency / speedup | down / up | s / x | 同配置wall-clock延迟与dense/method比 |
| Intra-block variance | down_proxy | feature variance | Q/K块内方差，检验重排局部同质性 |
| Block top-K recovery probability lower bound | up | probability | 高斯token表示假设下的理论界；不是端到端质量保证 |

### 成对结果与关键消融

#### Table6-4step

| method | AQ | BC | IQ | MS | SC | speedup |
|---|---|---|---|---|---|---|
| Full | 0.375 | 0.9228 | 0.3618 | 0.9804 | 0.854 | 1 |
| DFSAttn | 0.3742 | 0.9187 | 0.358 | 0.981 | 0.8523 | 1.19 |

#### Table2-main

| model | method | PSNR | SSIM | LPIPS | AQ_100 | BC_100 | IQ_100 | MS_100 | SC_100 | sparsity_percent | latency_s | speedup |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Wan2.1 | Full | NR | NR | NR | 59.77 | 95.09 | 65.49 | 98.72 | 94.35 | 0 | 1884 | 1 |
| Wan2.1 | Radial | 17.405 | 0.624 | 0.357 | 59.29 | 95.23 | 64.27 | 98.79 | 94.01 | 73.78 | 1098 | 1.72 |
| Wan2.1 | SVG | 17.393 | 0.612 | 0.362 | 57.92 | 95.42 | 65.24 | 98.85 | 93.79 | 65.71 | 1079 | 1.75 |
| Wan2.1 | SVG2 | 18.034 | 0.64 | 0.338 | 57.71 | 95.2 | 63.28 | 98.78 | 93.75 | 68.19 | 992 | 1.9 |
| Wan2.1 | DFSAttn | 22.37 | 0.764 | 0.183 | 58.61 | 94.86 | 64.97 | 98.72 | 93.91 | 78.51 | 1050 | 1.79 |
| Hunyuan | Full | NR | NR | NR | 57.75 | 96.75 | 65.95 | 99.34 | 96.87 | 0 | 1752 | 1 |
| Hunyuan | Radial | 20.897 | 0.75 | 0.285 | 57.21 | 97.01 | 67.16 | 99.39 | 96.72 | 72.67 | 1006 | 1.74 |
| Hunyuan | SVG | 26.825 | 0.853 | 0.141 | 56.86 | 97.1 | 65.89 | 99.41 | 96.64 | 75.24 | 911 | 1.92 |
| Hunyuan | SVG2 | 28.577 | 0.864 | 0.139 | 55.1 | 96.77 | 63.13 | 99.36 | 96.42 | 71.88 | 796 | 2.2 |
| Hunyuan | DFSAttn | 29.381 | 0.898 | 0.087 | 57.18 | 96.47 | 66.06 | 99.32 | 96.73 | 80.53 | 836 | 2.1 |

#### Table5-A100-scalability

| height | width | frames | PSNR | SSIM | LPIPS | speedup |
|---|---|---|---|---|---|---|
| 544 | 960 | 129 | 28.3176 | 0.9059 | 0.0784 | 1.61 |
| 720 | 1280 | 65 | 29.7371 | 0.9174 | 0.0786 | 1.57 |
| 720 | 1280 | 129 | 28.6809 | 0.8952 | 0.0804 | 1.81 |
| 720 | 1280 | 193 | 29.6944 | 0.8906 | 0.0862 | 1.95 |

### 解释边界

- 4步Table6数值支持兼容性，不支持普遍1.19×上限。
- Table2的0–100与Table6的0–1不能不换标度直接比较。
- mask每三步一句与禁用复用不一致，复现需定位官方4步脚本。

## 待索引分配 · HEART

**HEART: Exploiting Head Heterogeneity in Sparse Attention for Video Diffusion**。arXiv:2605.14513v2，2026-08-09。arXiv preprint；未核到会议声明。

作者：Xuzhe Zheng, Yuexiao Ma, Jing Xu, Xiawu Zheng, Rongrong Ji, Fei Chao。

**训练分类**：免训练，离线校准+在线每头刷新

**机制**：TMR使用mean-pooled Q/K相对最近刷新锚点的L1漂移控制每头mask复用；EBC用单头干预测得的频率加权denoising-velocity误差，离线ILP分配Top-p阈值。

### 来源与阅读范围

- [https://arxiv.org/abs/2605.14513](https://arxiv.org/abs/2605.14513)：版本/作者。
- [https://arxiv.org/html/2605.14513v2](https://arxiv.org/html/2605.14513v2)：全文§3–8、Tables1–4、Eq3–7。

### 附件说法核查

| 附件说法 | 判断 | 校正/范围 |
|---|---|---|
| HEART五月提出异质预算 | 需锁版本 | 首版2026-05-14；本文核验的HEART v2为2026-08-09。 |
| HEART主要只优化最终输出/速度误差 | 不够精确 | 这里velocity是单次DiT输出的去噪向量场，不是runtime速度或采样终点latent；目标是频率加权3D-FFT误差。 |
| 按方向敏感度分头、Q漂移重路由属于当前前沿未触及空白 | 已有近邻机制，需做明确差异对照 | HEART已做head-wise预算与QK漂移刷新；其主要验证50步，未验证本项目4步运动方向目标。 |

### 实验协议

```json
{
  "models": [
    "Wan2.1-1.3B 81f 832×480或1280×720",
    "Wan2.1-14B 81f 832×480",
    "HunyuanVideo-13B 129f 720×480"
  ],
  "steps": 50,
  "hardware": "NVIDIA A800",
  "first_dense_steps": 5,
  "backbones": [
    "XAttention",
    "SVG2"
  ],
  "XAttention": {
    "block": 128,
    "anti_diagonal_stride": 16,
    "p": 0.9
  },
  "SVG2": {
    "query_centroids": 300,
    "key_centroids": 1000,
    "p": 0.9,
    "min_key_cluster_keep": 0.1,
    "kmeans_first": 50,
    "kmeans_next": 2
  },
  "TMR": {
    "delta_XAttention_Wan": 30,
    "delta_SVG2": 8,
    "delta_Hunyuan_SVG2": 30,
    "layer_refreshed_head_ratio_gates": [
      0.4,
      0.8
    ]
  },
  "EBC": {
    "prompts": 10,
    "prompt_pool": "VBench shared set",
    "threshold_candidates": [
      0.85,
      0.9,
      0.95
    ],
    "step_intervals": [
      [
        0,
        11
      ],
      [
        12,
        24
      ],
      [
        25,
        36
      ],
      [
        37,
        49
      ]
    ],
    "samples_per_head": 4,
    "probes_per_head": 12,
    "total_probes": "12LH",
    "other_heads_p": 1,
    "solver": "PuLP/CBC binary ILP",
    "frequency_weights": {
      "LL": 1,
      "LH": 0.5,
      "HL": 0.01,
      "HH": 0.01
    },
    "normalizer_epsilon": 1e-10,
    "frequency_split": "fftshift后每轴中心半径floor(n/4)为低频"
  },
  "attention_timing": "所有attention相关操作，含mask预测和复用/刷新决策",
  "e2e_timing": "DiT denoising model，不是完整编码/解码管线",
  "peak_vram": null,
  "cache_example": "FP16 Q/K token缓存约11.2GB→pooled0.35MB；是特定L30H12D128N32760+CFG的缓存估算，不是峰值显存。",
  "four_step_evidence": false
}
```

### 指标与标准

| 指标 | 方向 | 单位 | 测量对象/公式 |
|---|---|---|---|
| VBench | up | percent | 该文称按官方权重聚合SC、MS、DD、AQ、IQ、Overall Consistency六项；不得无条件视作所有16维全套总分 |
| VisionReward / VReward | up | reward | 感知质量奖励；论文未给统一合格阈值 |
| PSNR / SSIM / LPIPS | up / up / down | dB / ratio / distance | 相对dense视频 |
| Attention latency / speedup | down / up | s / x | 所有attention路径操作含mask控制 |
| E2E latency / speedup | down / up | s / x | DiT denoising模型整体 |
| Adjacent-step mask IoU | up_stability | ratio | diagnostic masks用累计attention mass=.95定义；\|M_t intersect M_(t+1)\|/\|M_t union M_(t+1)\| |
| QK drift | up_triggers_refresh | L1 feature magnitude | 最近刷新锚点的头级漂移；\|\|mean(Q_a)-mean(Q_b)\|\|_1+\|\|mean(K_a)-mean(K_b)\|\|_1 |
| Spearman drift-IoU correlation | diagnostic | correlation | full-token -0.7914; mean-pooled -0.7568 |
| Frequency-weighted velocity error | down | normalized spectral energy | 每次单头干预，经下游完整网络后的去噪速度误差；不是最终视频latent L2；sum_band w_band sum_band \|FFT(y_sparse-y_dense)\|²/(sum_all \|FFT(y_dense)\|²+1e-10) |
| Realized sparsity / threshold budget | resource constraint | ratio | ILP最小整体移除率或最大平均阈值，匹配共享p=.9基线 |

### 成对结果与关键消融

#### Table2-main

| model | method | VBench_percent | VReward | PSNR | SSIM | LPIPS | attn_s | attn_speedup | dit_s | dit_speedup |
|---|---|---|---|---|---|---|---|---|---|---|
| Wan1.3B480p | Dense | 77.15 | 0.0862 | NR | NR | NR | 107 | 1 | 195 | 1 |
| Wan1.3B480p | XAttention | 76.99 | 0.0535 | 21.04 | 0.6481 | 0.2527 | 69 | 1.55 | 154 | 1.27 |
| Wan1.3B480p | XAttention+HEART | 77.04 | 0.0585 | 21.61 | 0.6833 | 0.2337 | 48 | 2.23 | 135 | 1.44 |
| Wan1.3B480p | SVG2 | 76.85 | 0.0678 | 23.84 | 0.7569 | 0.1678 | 88 | 1.22 | 156 | 1.25 |
| Wan1.3B480p | SVG2+HEART | 76.89 | 0.0698 | 24.78 | 0.7775 | 0.146 | 72 | 1.49 | 140 | 1.39 |
| Wan1.3B720p | Dense | 75.52 | 0.0821 | NR | NR | NR | 542 | 1 | 740 | 1 |
| Wan1.3B720p | XAttention | 75.08 | 0.0622 | 22.24 | 0.7076 | 0.2876 | 243 | 2.23 | 442 | 1.67 |
| Wan1.3B720p | XAttention+HEART | 75.19 | 0.0673 | 22.69 | 0.732 | 0.2547 | 202 | 2.68 | 401 | 1.85 |
| Wan1.3B720p | SVG2 | 74.93 | 0.071 | 26 | 0.8414 | 0.1184 | 272 | 1.99 | 442 | 1.67 |
| Wan1.3B720p | SVG2+HEART | 74.87 | 0.0729 | 26.07 | 0.8442 | 0.1134 | 240 | 2.26 | 406 | 1.82 |
| Wan14B480p | Dense | 79.31 | 0.0927 | NR | NR | NR | 461 | 1 | 1030 | 1 |
| Wan14B480p | XAttention | 78.74 | 0.0857 | 21.07 | 0.6959 | 0.2236 | 302 | 1.53 | 838 | 1.23 |
| Wan14B480p | XAttention+HEART | 78.88 | 0.0863 | 24.63 | 0.8002 | 0.1369 | 264 | 1.75 | 799 | 1.29 |
| Wan14B480p | SVG2 | 77.9 | 0.083 | 21.8 | 0.7426 | 0.1707 | 411 | 1.12 | 883 | 1.17 |
| Wan14B480p | SVG2+HEART | 78.22 | 0.0877 | 24.61 | 0.8178 | 0.1234 | 355 | 1.3 | 826 | 1.25 |
| Hunyuan13B480p | Dense | 71.18 | 0.0686 | NR | NR | NR | 385 | 1 | 630 | 1 |
| Hunyuan13B480p | XAttention | 71.55 | 0.044 | 26.06 | 0.8874 | 0.1348 | 249 | 1.55 | 497 | 1.27 |
| Hunyuan13B480p | XAttention+HEART | 71.89 | 0.0592 | 28.92 | 0.9181 | 0.0743 | 225 | 1.71 | 479 | 1.32 |
| Hunyuan13B480p | SVG2 | 69.89 | 0.053 | 30.21 | 0.9059 | 0.1237 | 305 | 1.26 | 539 | 1.17 |
| Hunyuan13B480p | SVG2+HEART | 70.02 | 0.0587 | 31.09 | 0.9125 | 0.1203 | 284 | 1.36 | 510 | 1.24 |

#### Table4-objective

| objective | PSNR | SSIM | LPIPS | dit_speedup |
|---|---|---|---|---|
| velocity_MSE | 21.54 | 0.6773 | 0.2369 | 1.44 |
| weighted_3D_FFT | 21.61 | 0.6833 | 0.2337 | 1.44 |

### 解释边界

- 以50步结果证明4步可用不成立。
- 频率加权velocity已有因果频段扰动实验；不能把所有代理目标简化为同一个终点L2。
- 观察到局部/最终输出误差不等价，相关生态位已有先行研究。

## L42 · Veda

**Veda: Scalable Video Diffusion via Distilled Sparse Attention**。arXiv:2605.30325v1，2026-05-28。ICML2026（arXiv comments与官方项目均声明；本次未单独核PMLR条目）。

作者：Shihao Han, Hao Yang, Xinting Hu, Xiaofeng Mei, Yi Jiang, Xiaojuan Qi。

**训练分类**：需要训练。Stage1冻结backbone训练projector1000步；Stage2解冻所有参数做稀疏微调。不是免训练。

**机制**：TripPool(Avg⊕Max⊕Min)→每头可学习MLP projector→tile scores；teacher为dense attention tile最大值；row-wise KL蒸馏，top-k执行。每层每头3D tiling离线最小化attention-output误差。

### 来源与阅读范围

- [https://arxiv.org/abs/2605.30325](https://arxiv.org/abs/2605.30325)：身份/会议comment。
- [https://arxiv.org/html/2605.30325v1](https://arxiv.org/html/2605.30325v1)：全文§3–5；Eq3–9；Tables1/2。
- [https://veda-sparse.github.io/](https://veda-sparse.github.io/)：作者项目；图中34.2%/66.4%与人工评价。
- [https://arxiv.org/pdf/2605.30325](https://arxiv.org/pdf/2605.30325)：PDF全文；第8页Table1与HTML数值一致；第1页Figure1给19.4→3.8min整视频时间。

### 附件说法核查

| 附件说法 | 判断 | 校正/范围 |
|---|---|---|
| 列在免训练去质心/细粒度 | 错误 | 需要训练与backbone微调；应移入可训练稀疏。 |
| 三统计量使召回34.2%→66.4% | 数值真实，归因过强 | 图5/官方项目是AvgPool mask对完整Veda mask的tile Recall@k，不是TripPool单组件因果增益。真正统计量消融Table2: MSE .965→.912（都带learned projector）。 |
| 均值漏峰/头级3D tiling | 机制描述正确 | Avg+Max/Min在原方法中是拼接而非数值相加，随后有可学习投影。 |
| 90%稀疏下质量无损可推广Wan | 条件不足 | 人工parity主要Waver；Table1 Wan1.3B的AQ/SC在90%和95%稀疏均下降。 |
| 现有工作仅VBench汇总、未审运动 | Veda是反例 | 304 prompts人工SBS单报Motion Quality等；仍未等于逐片光流方向角保真。 |

### 实验协议

```json
{
  "models": [
    "Waver-T2V-1B/12B",
    "Wan2.1-T2V-1.3B/14B"
  ],
  "geometry": [
    "1B/1.3B:480p81f34020tokens",
    "Wan14B:720p81f75600tokens",
    "Waver12B:720p241f219600tokens(§5设置)"
  ],
  "inconsistent_geometry_note": "§5.2长序列例又给245760tokens，需按原实验逐行保留；不要自动与219600合并。",
  "train_dataset": "internal general-scenes dataset",
  "training": {
    "projector_stage1_steps": 1000,
    "projector_lr": 0.0006,
    "stage2_backbone_lr": 6e-05,
    "stage2_projector_lr": 0.0006,
    "small_model_training_steps": 23000,
    "EMA_decay": 0.9999,
    "mask_backprop_stop_gradient": true
  },
  "human_eval": {
    "dataset": "Waver-bench1.0",
    "prompts": 304,
    "protocol": "blinded side-by-side",
    "dimensions": [
      "Overall Quality",
      "Motion Quality",
      "Visual Quality",
      "Prompt Following"
    ]
  },
  "hardware": "NVIDIA Hopper；§5未明确具体SKU，不能自动写H100",
  "baseline": "FlashAttention-3；稀疏对照共用同tile-skipping kernel；等数据、步数和学习率预算",
  "timing": "摘要称E2E；§5.2明确主要效率图为单Transformer层wall time，含mask predictor+attention+MLP；逐项锁scope。",
  "mask_tile_budget": 128,
  "peak_vram": null,
  "four_step_evidence": false
}
```

### 指标与标准

| 指标 | 方向 | 单位 | 测量对象/公式 |
|---|---|---|---|
| Tile Recall@k | up | ratio | oracle由dense softmax attention在tile内max-pool后Top-k得到；不是保留attention质量比例；mean_i \|S_pred_i ∩ S_dense_topk_i\|/k |
| KL distillation loss | down | loss | row normalized target与softmax predictor，按query/head平均；D_KL(A_tgt \|\| A_pred) |
| Estimator MSE | down | loss | Table2冻结backbone后对oracle tile-score的MSE；不可与主训练KL混为同一指标 |
| Head-aware tiling reconstruction error | down | squared Frobenius | 固定top-k预算搜索3D块形状；E \|\|O_full-O_sparse(pi)\|\|_F² |
| Subject consistency / Background consistency / Motion smoothness / Dynamic degree / Aesthetic quality / Imaging quality | up as reported | 0–1 | Table1六个VBench分项；Dynamic degree高不自动等于更忠实dense运动 |
| Human preference | up | win/loss/tie percent | Waver304 prompts，OQ/MQ/VQ/PF各自报，不合并成视频相似度 |
| Sparsity / FLOPs / Wall Time | resource / down / down | percent / count / s | 注意力计算移除率、报告全模型算量、时间需分层级 |
| Attention / per-layer / end-to-end speedup | up | x | 三种范围分开；5.1×与2.64×不能混入同一未标scope行 |
| MFU relative to FA3 | up | ratio | 稀疏kernel约dense FA3 MFU的80%，不是端到端GPU利用率 |

### 成对结果与关键消融

#### Figure5

| method | tile_recall_percent |
|---|---|
| Average pooling | 34.2 |
| Veda | 66.4 |

#### Table2-estimator

| pooling_with_projector | MSE |
|---|---|
| MaxMin | 0.982 |
| Avg | 0.965 |
| Triplet | 0.912 |

#### Table1-quality

| model | method | SC | BC | MS | DD | AQ | IQ | sparsity_percent | FLOPs | wall_s |
|---|---|---|---|---|---|---|---|---|---|---|
| Waver1B480p81f | Full | 0.938 | 0.955 | 0.979 | 0.969 | 0.655 | 0.693 | 0 | 48300000000000000 | 69.3 |
| Waver1B480p81f | Oracle | 0.907 | 0.95 | 0.974 | 0.993 | 0.639 | 0.685 | 90 | NR | 126.3 |
| Waver1B480p81f | VSA | 0.933 | 0.949 | 0.978 | 0.983 | 0.648 | 0.692 | 87.5 | 15600000000000000 | 34.3 |
| Waver1B480p81f | Veda90 | 0.94 | 0.954 | 0.98 | 0.963 | 0.65 | 0.699 | 90 | 14700000000000000 | 31.9 |
| Waver1B480p81f | Veda95 | 0.934 | 0.951 | 0.978 | 0.979 | 0.649 | 0.698 | 95 | 12800000000000000 | 30.6 |
| Wan1.3B480p81f | Full | 0.94 | 0.969 | 0.977 | 0.844 | 0.629 | 0.67 | 0 | 58200000000000000 | 58.5 |
| Wan1.3B480p81f | Oracle | 0.957 | 0.968 | 0.931 | 0.861 | 0.325 | 0.642 | 90 | NR | 94.6 |
| Wan1.3B480p81f | VSA | 0.911 | 0.95 | 0.975 | 0.795 | 0.549 | 0.661 | 87.5 | 25500000000000000 | 42.5 |
| Wan1.3B480p81f | Veda90 | 0.887 | 0.941 | 0.972 | 0.913 | 0.543 | 0.663 | 90 | 24600000000000000 | 37.6 |
| Wan1.3B480p81f | Veda95 | 0.79 | 0.926 | 0.928 | 0.733 | 0.394 | 0.661 | 95 | 22700000000000000 | 35.8 |

#### Section5.2-per-layer

| configuration | dense_ms | Veda_ms | speedup | scope |
|---|---|---|---|---|
| Waver12B720p121f | 315.3 | 78.3 | 4.03 | single transformer layer |
| Wan14B720p81f | 583.7 | 220.7 | 2.64 | single transformer layer |
| 50220tokens480p121f | 65.6 | 25.5 | 2.57 | single transformer layer |
| 245760tokens720p241fSP8 | 1576.5 | 309.1 | 5.1 | single transformer layer |

#### Figure1-E2E-Waver12B720p241f

| method | sparsity_percent | sample_time_min | speedup | paired_quality |
|---|---|---|---|---|
| FlashAttention3 | 0 | 19.4 | 1 | 图示定性比较；该大模型配置未在Table1列数值质量 |
| Veda | 95 | 3.8 | 5.1 | 图示定性比较；不可拼入小模型Table1质量分 |

### 解释边界

- 未核到4步蒸馏实验。
- 论文/项目在作者顺序、token数、2.63/2.64倍、OQ+9.6/+9.5处有版本差异，必须保留原locators。
- 论文较强的摘要质量表述需要按模型表分解；不能用Waver的良好人评替代Wan结果。

## L35 · FIS-DiT

**FIS-DiT: Breaking the Few-Step Video Inference Barrier via Training-Free Frame Interleaved Sparsity**。arXiv:2605.11869v2，2026-09-26。arXiv preprint；本次未核会议。

作者：Jian Tang, Jiawei Fan, Qingbin Liu, Zheng Wei, Jiang Bian, Zang Li。

**训练分类**：免训练；一次独立校准，非每prompt调参

**机制**：层内只执行交错anchor帧；未算帧在latent features上做线性插值；每n个稀疏block覆盖所有内部帧；保护敏感头尾block和最后去噪步。operator-agnostic模块包括attention/FFN语境，不是固定原生FFN的attention-only方案。

### 来源与阅读范围

- [https://arxiv.org/abs/2605.11869](https://arxiv.org/abs/2605.11869)：v1/v2日期与v2六作者。
- [https://arxiv.org/html/2605.11869v2](https://arxiv.org/html/2605.11869v2)：全文与AppendixA-C、Tables1–6。
- [https://arxiv.org/html/2605.11869v1](https://arxiv.org/html/2605.11869v1)：v1 §4与Table1，TeaCache声明出处。
- [https://github.com/Tencent/KsanaDiT/blob/main/README.md](https://github.com/Tencent/KsanaDiT/blob/main/README.md)：作者仓库README称FIS推理代码开源进行中；未逐文件审计。

### 附件说法核查

| 附件说法 | 判断 | 校正/范围 |
|---|---|---|
| 4步Wan2.2 720p加速2.11–2.41× | 正确 | 单H20，T2V-A14B+Lightning LoRA，81帧，100prompts；Balanced/Fast两个配置。 |
| TeaCache/MagCache在4步下1.00× | v1有此声明但范围需保留 | default/fast不触发缓存；MagCache-Force同v1已为1.31–1.57×；v2主表用MagCache-Fast/Force并增加SeaCache等。 |
| 仅用VBench-Q与CLIP汇总 | v1基本符合、v2已变化 | v2主表增VBench Semantic/I2V/Total，CLIP留在消融；另外有中间特征曲线/CV/帧插值误差诊断。没有逐片光流方向角指标。 |
| 保留原生FFN、零FFN缓存下可直接同台视作注意力方法 | 需另加模块限制对照 | 原算法对模块框架作用，正文以attention与FFNs举例；原表不是已证明FFN全量保留的结果。 |
| 低噪末步重点稀疏 | 与FIS实际策略相反 | 末步完全dense；4步稀疏区为0–2。 |

### 实验协议

```json
{
  "Wan": {
    "model": "Wan2.2-T2V-A14B+Lightning LoRA",
    "steps": 4,
    "frames": 81,
    "resolutions": [
      "480p",
      "720p"
    ],
    "hardware": "single H20",
    "sparse_blocks_zero_based": [
      1,
      37
    ],
    "sparse_steps_zero_based": [
      0,
      2
    ]
  },
  "Hunyuan": {
    "model": "HunyuanVideo1.5-8B+Step Distilled",
    "task": "I2V",
    "steps": 8,
    "frames": 81,
    "resolution": "480p",
    "hardware": "single L20",
    "sparse_blocks_zero_based": [
      6,
      50
    ],
    "sparse_steps_zero_based": [
      0,
      6
    ]
  },
  "prompts": 100,
  "prompts_source": "VBench",
  "matching": "same prompt/seed；I2V same reference image；calibration/evaluation prompts separate",
  "dense_backend": "FlashAttention",
  "strides": {
    "balanced": 3,
    "fast": 5,
    "ablation": [
      2,
      3,
      4,
      5
    ]
  },
  "dense_tail_steps": 1,
  "CV_thresholds": {
    "block": 10,
    "step": 0.95
  },
  "calibration_excluded_from_latency": true,
  "timing": "报告measured E2E latency；未像FVAttn明确列所有外部阶段边界，需复现时统一",
  "FLOPs_note": "标‡的SeaCache/TaylorSeer/ToMe/SLA算量为C_base/speedup理想估计，并非独立traces；FIS和MagCache原表非‡。",
  "peak_vram": null,
  "batch": null,
  "precision": null
}
```

### 指标与标准

| 指标 | 方向 | 单位 | 测量对象/公式 |
|---|---|---|---|
| FLOPs | down | P=10^15 operations | 区分trace/mechanism计算与‡由speedup倒推的idealized估计 |
| Latency / speedup | down / up | s / x | 同配置dense时间/方法时间；一次校准不计入 |
| VBench Quality | up | 0–1 | Wan标准Quality；Hunyuan v2用VBench-I2V Quality |
| VBench Semantic | up | 0–1 | Wan T2V语义分 |
| VBench I2V | up | 0–1 | Hunyuan I2V输入图像一致性分 |
| VBench Total | up | 0–1 | 跨任务Total公式不同；Wan:0.8*Quality+0.2*Semantic; Hunyuan:0.5*Quality+0.5*I2V |
| CLIP-Score | up | paper scale around28–31 | text-video语义匹配；不同于FVAttn dense-video CLIP-Sim |
| Negligible change | display rule only | score difference | v2 Table1颜色/文字分类：\|Δ\|≤0.001；不是统计显著性或项目通用验收标准 |
| Adjacent-frame magnitude-map relative change | diagnostic | ratio | 压缩latent特征幅值图；不是光流或运动方向；\|\|V_(i+1)-V_i\|\|_2/(\|\|V_i\|\|_2+1e-8), V_i(h,w)=\|\|X_i(h,w)\|\|_2 |
| Temporal CV | low_enables_sparse | ratio | 先每block/step/样本算帧间曲线CV，再跨prompt均值；std_i(Delta_rel_i)/(mean_i(Delta_rel_i)+epsilon) |
| Relative interpolation deviation | down | ratio | 中间特征幅值图差；n=2锚帧<1%，插值帧均值Wan9.8%、Hunyuan2.0%；非最终视频误差；\|\|Vhat_i-V_i\|\|_2/(\|\|V_i\|\|_2+1e-8) |
| Depth-wise relative magnitude-map deviation | diagnostic | percent | AppendixC在3个prompt跨稀疏steps平均，分别entry/middle/exit |

### 成对结果与关键消融

#### v2-Table1-Wan720p

| method | FLOPs_P | latency_s | speedup | quality | semantic | total | FLOPs_idealized |
|---|---|---|---|---|---|---|---|
| Dense | 26.09 | 269.1 | 1 | 0.8846 | 0.7678 | 0.8612 | no |
| MagCache-Fast | 26.09 | 269.1 | 1 | 0.8846 | 0.7678 | 0.8612 | no |
| MagCache-Force | 19.57 | 203.6 | 1.32 | 0.8803 | 0.7646 | 0.8572 | no |
| SeaCache-Relaxed | 19.33 | 199.3 | 1.35 | 0.8673 | 0.7468 | 0.8432 | yes |
| TaylorSeer-Relaxed | 12.92 | 133.2 | 2.02 | 0.8692 | 0.748 | 0.845 | yes |
| ToMe r=.3 | 15.17 | 156.5 | 1.72 | 0.8525 | 0.6888 | 0.8198 | yes |
| SLA | 11.91 | 122.9 | 2.19 | 0.866 | 0.7115 | 0.8351 | yes |
| FIS-Balanced | 11.55 | 127.6 | 2.11 | 0.8845 | 0.761 | 0.8598 | no |
| FIS-Fast | 10.39 | 111.7 | 2.41 | 0.8837 | 0.7546 | 0.8579 | no |
| FIS-Balanced+MagCache-Force | 9.87 | 108.7 | 2.48 | 0.8844 | 0.7663 | 0.8608 | no |

#### v2-Table1-Wan480p

| method | FLOPs_P | latency_s | speedup | quality | semantic | total | FLOPs_idealized |
|---|---|---|---|---|---|---|---|
| Dense | 6.71 | 66.8 | 1 | 0.8778 | 0.734 | 0.849 | no |
| MagCache-Fast | 6.71 | 66.8 | 1 | 0.8778 | 0.734 | 0.849 | no |
| MagCache-Force | 5.03 | 51.1 | 1.31 | 0.8732 | 0.734 | 0.8454 | no |
| SeaCache-Relaxed | 4.76 | 47.4 | 1.41 | 0.864 | 0.7212 | 0.8354 | yes |
| TaylorSeer-Relaxed | 3.21 | 32 | 2.09 | 0.8596 | 0.6935 | 0.8264 | yes |
| ToMe r=.3 | 4.25 | 42.3 | 1.58 | 0.837 | 0.6672 | 0.803 | yes |
| SLA | 5.05 | 50.2 | 1.33 | 0.8361 | 0.7115 | 0.8112 | yes |
| FIS-Balanced | 3.17 | 36 | 1.86 | 0.878 | 0.7299 | 0.8484 | no |
| FIS-Fast | 2.83 | 32 | 2.09 | 0.8753 | 0.7257 | 0.8454 | no |
| FIS-Balanced+MagCache-Force | 2.67 | 30.7 | 2.18 | 0.8766 | 0.7371 | 0.8487 | no |

#### v2-Table1-Hunyuan480p8steps

| method | FLOPs_P | latency_s | speedup | quality | i2v | total | FLOPs_idealized |
|---|---|---|---|---|---|---|---|
| Dense | 5.47 | 51.1 | 1 | 0.7955 | 0.9184 | 0.857 | no |
| MagCache-Fast | 5.47 | 51.1 | 1 | 0.7955 | 0.9184 | 0.857 | no |
| MagCache-Force | 3.42 | 32.6 | 1.57 | 0.7914 | 0.9012 | 0.8463 | no |
| SeaCache-Relaxed | 2.72 | 25.4 | 2.01 | 0.7925 | 0.92 | 0.8563 | yes |
| TaylorSeer-Relaxed | 3.3 | 30.8 | 1.66 | 0.7928 | 0.9137 | 0.8533 | yes |
| ToMe r=.3 | 2.29 | 21.4 | 2.39 | 0.6929 | 0.8219 | 0.7574 | yes |
| SLA | 3.72 | 34.8 | 1.47 | 0.8039 | 0.9176 | 0.8608 | yes |
| FIS-Balanced | 2.33 | 24.9 | 2.05 | 0.8058 | 0.9188 | 0.8623 | no |
| FIS-Fast | 2.06 | 21.3 | 2.4 | 0.8041 | 0.9179 | 0.861 | no |
| FIS-Balanced+MagCache-Force | 2.14 | 21.8 | 2.34 | 0.8049 | 0.9183 | 0.8616 | no |

#### v2-Table2-interleaving

| method | stride | latency_s | speedup | CLIP | VBenchQ |
|---|---|---|---|---|---|
| Dense | NR | 66.8 | 1 | 28.56 | 0.8778 |
| no_interleave | 3 | 35.7 | 1.87 | 27.42 | 0.8621 |
| interleave | 3 | 36 | 1.86 | 28.53 | 0.878 |
| no_interleave | 4 | 33.4 | 2 | 26.61 | 0.8558 |
| interleave | 4 | 33.8 | 1.98 | 28.51 | 0.8777 |
| no_interleave | 5 | 31.6 | 2.11 | 26.08 | 0.8497 |
| interleave | 5 | 32 | 2.09 | 28.5 | 0.8753 |

#### v2-Table3-risk

| configuration | speedup | latency_s | CLIP | VBenchQ |
|---|---|---|---|---|
| Dense | 1 | 66.8 | 28.56 | 0.8778 |
| no_block_protection | 2.04 | 32.8 | 28.35 | 0.8731 |
| no_step_protection | 2.36 | 28.3 | 27.94 | 0.8586 |
| no_protection | 2.72 | 24.6 | 27.35 | 0.8427 |
| FIS-Balanced | 1.86 | 36 | 28.53 | 0.878 |

#### v2-Table6-depth

| prompt | entry_percent | middle_percent | exit_percent |
|---|---|---|---|
| shark | 4.1 | 12.6 | 5.3 |
| cat | 4.3 | 12.2 | 4.4 |
| boat | 4 | 12.4 | 3.7 |
| mean | 4.1 | 12.4 | 4.4 |

### 解释边界

- v1与v2的Hunyuan质量协议不同：旧Q基线.8065，新VBench-I2V Q=.7955，不能合并成同指标重复值。
- 原生FFN限制下需另设模块限定版本，并单报原论文完整版本。
- 末步保护和块CV阈值是作者方案，不是新方向的独立新颖性证据。

## 跨文献应固定的标准

- 训练类别按实际参数更新判断：冻结backbone训练外部predictor仍属于有训练；Veda二阶段还解冻backbone。
- 速度比较必须固定模型/权重、task、steps/CFG、frames/resolution、GPU数量/互联、precision/backend、batch与计时范围。
- Attention speedup、per-layer speedup、DiT speedup、完整pipeline speedup分列，不能选择性拼接。
- Top-p阈值、Top-k保留率、实际被移除计算比例、FLOPs降低率各有不同分母。
- 参考密集视频的PSNR/SSIM/LPIPS/CLIP-Sim衡量同源保真；无参考质量与文本CLIP-Score衡量别的对象。
- VBench各文选维度和归一化不同，保留原0–1/0–100与T2V/I2V聚合规则。
- 论文未报告峰值显存不能填0或将cache容量估计当peak VRAM。
- 50源不是上述论文的通用公认验收标准；附件的50源、多seed、联合通过率属于项目设计，需要定义独立校准/验证/测试。
- 本次所读五篇没有建立可推广的'任何4步免训练稀疏不可能>1.3×且保运动'定理。
- HEART已有QK漂移刷新、频率加权velocity预算；Veda已有Motion Quality人工评测；这些使'前沿无人触及'需要收窄。
- 峰值显存、统计显著性、多种子方差和逐片光流方向指标在这些主表中未齐备；应明确补测，而不把未报告等同失败。
