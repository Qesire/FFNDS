# 可训练、稀疏低秩与低比特注意力：原文核查

核查日期：2026-12-04。11篇独立论文，按最新可访问arXiv全文记录；全文版本及正式会议来源见JSON。

## 改变结论的纠错

- SageAttention3属于NeurIPS 2025；其FP4推理为免训练稠密低比特注意力，SageBwd才是训练探索。
- JetDiffusion当前arXiv为273×，该比值包含估算BF16基线与轻量TAEHV解码器；同Wan VAE为203×。282×不能不带旧稿版本地引用。
- TurboDiffusion与SparkDiffusion的大倍数是去噪阶段，均排除text encoding及VAE decoding。SLA2的18.6×则是attention kernel。
- MonarchRT同时给出训练与免训练结果；有效参数稀疏不是attention元素稀疏。“四步90–97%几乎必须联合微调”不是这些论文证明的普遍结论。
- VSA最新v5与首版质量数值已变；SLA2 v2收紧了首版的“全部指标胜出”表述。
- 现有工作已有误差代理失效、运动倒退、运动合理性/次序及多样性评估，尚可研究的是具体光流方向保真和配置匹配后的机制，而不是泛称该主题从未研究。

## 逐篇核查与成对指标

### SLA

**身份**：SLA: Beyond Sparsity in Diffusion Transformers via Fine-Tunable Sparse-Linear Attention；2509.24006v2；ICLR 2026（正式会议记录已核）。
**原文**：https://arxiv.org/html/2509.24006v2

均值池化分块路由；关键块稀疏softmax，边缘块线性注意力，极小块跳过；训练输出投影并微调整体模型。

- **正确**：SLA为可训练稀疏+线性注意力。原始预印本2025-09；不应与SLA2及Turbo当成一个方法版本。（§4–6）
- **超出证据**：共同支持四步90–97%几乎必须联合微调。SLA单篇不是四步免训练不可行性检验。（§6）

**质量与加速关联记录**（区分同表配置、跨表方法关联、跨硬件与缺项）：

1. 设置：model=Wan2.1-T2V-1.3B；resolution=480p；hardware=RTX5090；sampling_steps=NR；source=Table1; §6.3 Fig6；frames=NR；CFG=NR；quality_hardware=NR；latency_hardware=RTX5090；prompt_seed_pairing=NR；timing_scope=作者报告E2E/attention分项；text/VAE边界NR。
   - 基线：VA=76.78；VT=82.88；IQ=62.5；OC=23.3；AQ=56.1；SC=93.0；VR=0.059；attention_FLOPs_T=52.75；attention_latency_s=97。
   - 方法：VA=76.96；VT=83.92；IQ=62.2；OC=23.6；AQ=55.9；SC=93.1；VR=0.048；attention_FLOPs_T=2.74；sparsity=0.95；attention_latency_s=11；E2E_speedup=2.2。
   - 口径：13.7×是kernel最高值；完整生成的attention97→11为8.8×。两者分开记录。
   - 关联强度：paper_variant_linkage；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。

**指标全集**：VQA-a / Aesthetic Video Quality, VQA-t / Technical Video Quality, Imaging Quality, Overall Consistency, Aesthetic Quality, Subject Consistency, Vision Reward, Frechet Inception Distance, Operation count, Trillion operations per second, Wall-clock latency, Latency ratio, Sparsity。各指标方向、定义、无统一通过阈值等已入JSON。

- 已核论文未给固定4步专门主表；主表采样步数NR。

### SLA2

**身份**：SLA2: Sparse-Linear Attention with Learnable Routing and Quantization-aware Training；2602.12675v2；NeurIPS 2026（作者公开发表列表已核）。
**原文**：https://arxiv.org/html/2602.12675v2

可学习块路由：训练初始化用SoftTop-k，部署hard Top-k；逐query混合系数alpha校正稀疏归一化；稀疏支路QAT低比特。

- **正确但需计时口径**：97%稀疏/18.6×。v2为RTX5090 attention-kernel速度；不等于四步端到端18.6×。额外线性支路计入后FLOPs节省96.5%–96.8%。（摘要/§9.3）
- **部分正确**：SoftTop-k路由。SoftTop-k用于第一阶段学习；推理使用hard Top-k。（§4/6）

**质量与加速关联记录**（区分同表配置、跨表方法关联、跨硬件与缺项）：

1. 设置：model=Wan2.1-T2V-1.3B；resolution=480p；hardware=RTX5090；source=Table1; Fig5; §9.3；frames=NR；sampling_steps=NR；CFG=NR；quality_hardware=NR；latency_hardware=RTX5090；prompt_seed_pairing=NR；timing_scope=作者报告E2E/attention分项；text/VAE边界NR。
   - 基线：IQ=63.67；OC=20.27；AQ=64.41；MS=98.95；SC=95.4；VR=0.1084；FLOPs_T=52.75；attention_latency_s=97。
   - 方法：IQ=66.64；OC=21.42；AQ=64.62；MS=98.04；SC=94.83；VR=0.1039；FLOPs_T=1.82；sparsity=0.97；E2E_speedup=2.3；attention_latency_s=7。
   - 口径：该97%行保留自身质量；90%行更高质量不与此速度拼接。14B offload时间排除。
   - 关联强度：paper_variant_linkage；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。
2. 设置：model=Wan2.1-T2V-14B；resolution=720p；hardware=RTX5090；source=Table1; Fig5; §9.3；frames=NR；sampling_steps=NR；CFG=NR；quality_hardware=NR；latency_hardware=RTX5090；prompt_seed_pairing=NR；timing_scope=作者E2E，明确排除CPU offload overhead；text/VAE边界NR。
   - 基线：IQ=68.01；OC=22.44；AQ=64.66；MS=99.14；SC=95.93；VR=0.1238；FLOPs_T=292.6。
   - 方法：IQ=66.93；OC=21.12；AQ=65.14；MS=98.71；SC=94.42；VR=0.1149；FLOPs_T=9.26；sparsity=0.97；E2E_speedup=4.35。
   - 口径：该97%行保留自身质量；90%行更高质量不与此速度拼接。14B offload时间排除。
   - 关联强度：paper_variant_linkage；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。

**指标全集**：Imaging Quality, Overall Consistency, Aesthetic Quality, Motion Smoothness, Subject Consistency, Vision Reward, Operation count, Trillion operations per second, Wall-clock latency, Latency ratio, Sparsity。各指标方向、定义、无统一通过阈值等已入JSON。

- sampling_steps/frames：正文未清楚给出，NR；禁止默认4步。
- 14B所谓端到端延迟排除了CPU offloading开销。
- v1正文18.7×及“所有质量指标胜出”已在v2改为18.6×和指标依赖比较。

### TurboDiffusion

**身份**：TurboDiffusion: Accelerating Video Diffusion Models by 100-200 Times；2512.16093v1；arXiv technical report 2025-12-18。
**原文**：https://arxiv.org/html/2512.16093v1

SageAttention2++叠加SLA得到SageSLA；rCM蒸馏权重增量合并；INT8 W8A8 128×128块线性层量化及系统优化。

- **正确但边界需改写**：Wan系列百倍级端到端。100–200×是diffusion去噪阶段；排除text encoding和VAE decoding；主要测试3步，作者推荐4步+topk0.1–0.15。（§1.1–2.2）
- **版本混合风险**：把SLA/SLA2+Turbo列同一条。原文用SLA和SageAttention2++，没有用SLA2或SageAttention3。（§1.1）

**质量与加速关联记录**（区分同表配置、跨表方法关联、跨硬件与缺项）：

1. 设置：model=Wan2.1-T2V-1.3B；resolution=480p；duration_s=5；hardware=RTX5090；source=Fig1; §2.1–2.2；frames=NR；sampling_steps=NR；CFG=NR；quality_hardware=NR；latency_hardware=RTX5090；prompt_seed_pairing=NR；timing_scope=DiT denoising；排除text/VAE。
   - 基线：denoising_latency_s=184；quality_numeric=NR。
   - 方法：steps=3；sparsity=0.9；denoising_latency_s=1.9；quality_numeric=NR。
   - 口径：质量依据为同prompt可视化；184/1.9=96.84×为算术复算，不捏造量化质量。
   - 关联强度：numeric_speed_qualitative_quality_only；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。
2. 设置：model=Wan2.2-I2V-A14B；resolution=720p；duration_s=5；hardware=RTX5090；source=Fig2；frames=NR；sampling_steps=NR；CFG=NR；quality_hardware=NR；latency_hardware=RTX5090；prompt_seed_pairing=NR；timing_scope=DiT denoising；排除text/VAE。
   - 基线：denoising_latency_s=4549；quality_numeric=NR。
   - 方法：steps=3；sparsity=0.9；denoising_latency_s=38；quality_numeric=NR。
   - 口径：含专家切换；排除text/VAE。
   - 关联强度：numeric_speed_qualitative_quality_only；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。

**指标全集**：Wall-clock latency, Latency ratio, Network function evaluations, Sparsity。各指标方向、定义、无统一通过阈值等已入JSON。

- 原始报告只有定性图像对照，无主表VBench/PSNR等数值质量指标：NR。
- Wan2.2低噪/高噪切换计时包含，但text/VAE排除。

### SpargeAttention2

**身份**：SpargeAttention2: Trainable Sparse Attention via Hybrid Top-k+Top-p Masking and Distillation Fine-Tuning；2602.13515v2；NeurIPS 2026（作者发表列表已核）。
**原文**：https://arxiv.org/html/2602.13515v2

Top-k保底与Top-p覆盖联合掩码；可训练稀疏算子；以dense teacher速度场作蒸馏目标。

- **正确**：trainable hybrid top-k+top-p与distillation fine-tuning。velocity distillation是同t速度对齐，不等于把采样压缩成4步。（§4）
- **超出证据**：支撑四步统一微调必要性。论文并非全部4步方法不可能性结论。（§5）

**质量与加速关联记录**（区分同表配置、跨表方法关联、跨硬件与缺项）：

1. 设置：model=Wan2.1-1.3B；resolution=480p；hardware=RTX5090；source=Table4/5；frames=NR；sampling_steps=NR；CFG=NR；quality_hardware=NR；latency_hardware=RTX5090；prompt_seed_pairing=NR；timing_scope=作者报告E2E/attention分项；text/VAE边界NR。
   - 基线：IQ=63.67；OC=20.27；AQ=64.41；VR=0.1084；VQA-a=81.28；VQA-t=85.8；attention_latency_s=97；E2E_latency_s=159。
   - 方法：IQ=67.68；OC=21.57；AQ=65.05；VR=0.101；VQA-a=83.86；VQA-t=87.73；attention_latency_s=6；E2E_latency_s=68；sparsity=0.95。
   - 口径：本文质量分项并非全部高于dense，例如VR下降。
   - 关联强度：same_main_table_configuration；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。
2. 设置：model=Wan2.1-14B；resolution=720p；hardware=RTX5090；source=Table4/5；frames=NR；sampling_steps=NR；CFG=NR；quality_hardware=NR；latency_hardware=RTX5090；prompt_seed_pairing=NR；timing_scope=作者报告E2E/attention分项；text/VAE边界NR。
   - 基线：IQ=68.01；OC=22.44；AQ=64.66；VR=0.1238；VQA-a=86.15；VQA-t=87.0；attention_latency_s=2550；E2E_latency_s=3043。
   - 方法：IQ=69.08；OC=21.62；AQ=64.92；VR=0.1149；VQA-a=85.21；VQA-t=87.48；attention_latency_s=157；E2E_latency_s=650；sparsity=0.95。
   - 口径：本文质量分项并非全部高于dense，例如VR下降。
   - 关联强度：same_main_table_configuration；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。

**指标全集**：Imaging Quality, Overall Consistency, Aesthetic Quality, Vision Reward, VQA-a / Aesthetic Video Quality, VQA-t / Technical Video Quality, L1 error, Sparsity, Wall-clock latency, Latency ratio, Combined VQA score。各指标方向、定义、无统一通过阈值等已入JSON。

- 主表采样步数/帧数未充分明确，NR；500训练步不可写成500采样步。
- Figure4确实呈现基线运动方向倒退，说明已有运动失真定性诊断。

### SageAttention3

**身份**：SageAttention3: Microscaling FP4 Attention for Inference and An Exploration of 8-Bit Training；2505.11594v3；NeurIPS 2025（正式会议记录已核；附件2026错误）。
**原文**：https://arxiv.org/html/2505.11594v3

推理采用FP4 microscaling及P的两级缩放；另一部分SageBwd探索INT8前后向训练。推理FP4本身为即插即用低比特稠密注意力。

- **错误**：NeurIPS2026。正式会议是NeurIPS2025；最新arXiv v3发表于2026-01-14。（会议记录）
- **分类需拆分**：放在可微调/联合蒸馏整组。SageAttention3推理方法是免训练；SageBwd为另一个训练研究分支。（§3/4）

**质量与加速关联记录**（区分同表配置、跨表方法关联、跨硬件与缺项）：

1. 设置：model=CogVideoX-2B；latency_hardware=RTX5090；quality_hardware=NR；frames=NR；resolution=NR；sampling_steps=NR；source=Table2 and Table4; evaluator definitions AppendixA.3；CFG=NR；prompt_seed_pairing=NR；timing_scope=作者报告E2E/attention分项；text/VAE边界NR。
   - 基线：CLIPSIM=0.1865；CLIP-T=0.9968；VQA-a=70.476；VQA-t=69.875；FScore=4.78；E2E_latency_s=64。
   - 方法：CLIPSIM=0.1881；CLIP-T=0.9969；VQA-a=69.86；VQA-t=70.364；FScore=4.035；E2E_latency_s=27。
   - 口径：按同模型、同Sage3 FP4方法关联两表；原文未完整提供相同几何/步数的验证链，不能视为严格同run质量与速度。定量分项出现升降。
   - 关联强度：cross_table_model_method_only；Table2与Table4同模型方法，但采样几何/步数/质量设备未充分明确；严格速度-质量配对不可证。
2. 设置：model=HunyuanVideo；latency_hardware=RTX5090；quality_hardware=NR；frames=NR；resolution=NR；sampling_steps=NR；source=Table2 and Table4; evaluator definitions AppendixA.3；CFG=NR；prompt_seed_pairing=NR；timing_scope=作者报告E2E/attention分项；text/VAE边界NR。
   - 基线：CLIPSIM=0.1838；CLIP-T=0.9993；VQA-a=68.998；VQA-t=78.891；FScore=1.4793；E2E_latency_s=489。
   - 方法：CLIPSIM=0.1866；CLIP-T=0.9993；VQA-a=70.552；VQA-t=75.44；FScore=1.232；E2E_latency_s=164。
   - 口径：按同模型、同Sage3 FP4方法关联两表；原文未完整提供相同几何/步数的验证链，不能视为严格同run质量与速度。定量分项出现升降。
   - 关联强度：cross_table_model_method_only；Table2与Table4同模型方法，但采样几何/步数/质量设备未充分明确；严格速度-质量配对不可证。

**指标全集**：Cosine similarity, L1 error, Root mean square error, Trillion operations per second, Wall-clock latency, Latency ratio, CLIP text-video similarity, CLIP temporal consistency, VQA-a / Aesthetic Video Quality, VQA-t / Technical Video Quality, Flow score, Frechet Inception Distance, Spatial FID, CLIP score, ImageReward, GSM8K accuracy, DROP F1, MMLU accuracy, HellaSwag accuracy。各指标方向、定义、无统一通过阈值等已入JSON。

- 作者代码明确不保证所有视频模型无损；4步Wan2.2质量验证NR。
- Table17理论峰值与Table18/图4实测有效吞吐分开。
- AppendixA.3提供评价集/指标和LLM训练超参，未给完整视频采样几何；两表关联只到模型+方法层级。

### VSA

**身份**：VSA: Faster Video Diffusion with Trainable Sparse Attention；2505.13389v5；NeurIPS 2025（正式会议记录已核）。
**原文**：https://arxiv.org/html/2505.13389v5

3D cube粗粒度注意力选块+细粒度块稀疏；粗分支输出通过门控参与最终输出。v5补Sparse-Distill，将VSA放入DMD2学生。

- **基本正确但遗漏**：两阶段可训练块稀疏。两个stage是粗/细attention计算；不仅仅粗stage做路由，粗输出也补偿。v5还有Sparse-Distill。（§2/3.3）
- **正确**：2025.05。首发2025-05-19，最新v5=2025-10-28，NeurIPS2025。（版本历史）

**质量与加速关联记录**（区分同表配置、跨表方法关联、跨硬件与缺项）：

1. 设置：model=Wan2.1-1.3B；latent_shape=[16, 28, 52]；hardware=H100；sparsity=0.912；source=v5 Fig3(a); §3.3；frames=NR；resolution=NR；sampling_steps=NR；CFG=NR；quality_hardware=NR；latency_hardware=H100；prompt_seed_pairing=NR；timing_scope=NR。
   - 基线：original_quality=83.71；original_semantic=77.98；original_total=82.56；matched_dense_finetune_quality=84.07；matched_dense_finetune_semantic=81.85；matched_dense_finetune_total=83.63；DiT_latency_s=31。
   - 方法：VBench_Quality=83.6；VBench_Semantic=79.47；VBench_Total=82.77；DiT_latency_s=18。
   - 口径：v1旧数80.18/81.57/80.95已被v5数值替代；保留对照身份original与matched fine-tune。
   - 关联强度：paper_variant_linkage；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。
2. 设置：model=Wan2.1-14B；resolution=720p；latent_shape=[20, 48, 80]；latency_hardware=NR；quality_hardware=NR；prompts=200 MovieGen prompts；source=摘要; §3.3/Fig3(b)；frames=NR；sampling_steps=NR；CFG=NR；prompt_seed_pairing=NR；timing_scope=NR。
   - 基线：author_reported_E2E_latency_s=1274；human_win_pct=26；human_tie_pct=47。
   - 方法：author_reported_E2E_latency_s=576；sparsity=0.9；human_win_pct=27；human_tie_pct=47。
   - 口径：Fig3b原图已直接核读；1274→576仅摘要明确报告，硬件/计时边界/采样步数不足，不以1.3B的H100设置推定。人评不说明与计时为同一运行。
   - 关联强度：paper_variant_linkage；人评为相对给定baseline的胜平负，不是独立绝对质量；与速度实验若分开报告则保留该限制。
3. 设置：model=Wan2.1-1.3B Sparse-Distill；hardware=H200；source=§3.3/C.6；frames=NR；resolution=NR；sampling_steps=NR；CFG=NR；quality_hardware=NR；latency_hardware=H200；prompt_seed_pairing=NR；timing_scope=NR。
   - 基线：name=原多步baseline；quality_numeric=NR；latency_s=NR。
   - 方法：name=Sparse-Distill；sampling_steps=3；sparsity=0.8；denoising_speedup=50.9；approx_generation_s=5；duration_s=5；quality_numeric=NR: 对该多步baseline的配对人评未报。
   - 口径：此速度对照是原多步baseline，Fig3b底部质量对照却是Distill-only；不得把两者合成同一paired实验。
   - 关联强度：paper_variant_linkage；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。
4. 设置：model=Wan2.1-1.3B Sparse-Distill；source=Fig3(b) bottom; C.6；frames=NR；resolution=NR；sampling_steps=NR；CFG=NR；quality_hardware=NR；latency_hardware=NR；prompt_seed_pairing=NR；timing_scope=NR。
   - 基线：name=Distill-only；human_win_pct=23；human_tie_pct=50；latency_s=NR。
   - 方法：name=Sparse-Distill；human_win_pct=27；human_tie_pct=50；latency_s=NR。
   - 口径：胜/平/负=27/50/23%；此baseline是Distill-only，50.9×不是相对它的加速。
   - 关联强度：paper_variant_linkage；人评为相对给定baseline的胜平负，不是独立绝对质量；与速度实验若分开报告则保留该限制。
5. 设置：model=Wan2.1-1.3B；source=Fig3(b) top；frames=NR；resolution=NR；sampling_steps=NR；CFG=NR；quality_hardware=NR；latency_hardware=NR；prompt_seed_pairing=NR；timing_scope=NR。
   - 基线：name=SVG；sparsity=0.825；human_win_pct=19.5；human_tie_pct=25；latency_s=NR。
   - 方法：name=VSA；sparsity=0.912；human_win_pct=55.5；human_tie_pct=25；latency_s=NR。
   - 口径：胜/平/负=55.5/25/19.5%；SVG超参fp0.03,fl0.025,s0.1。此处未配SVG速度。
   - 关联强度：paper_variant_linkage；人评为相对给定baseline的胜平负，不是独立绝对质量；与速度实验若分开报告则保留该限制。

**指标全集**：VBench Quality, VBench Semantic, VBench Total, Human preference share, Validation flow-matching loss, Operation count, Trillion operations per second, Model FLOPs Utilization, Wall-clock latency, Latency ratio, Sparsity, Captured attention probability mass。各指标方向、定义、无统一通过阈值等已入JSON。

- VSA mean pooling优于max的观察来自可训练预训练设置；不能直接当免训练路由普适结论。
- 50.9×Sparse-Distill与31→18s普通VSA不是同一设置。

### SparkDiffusion

**身份**：SparkDiffusion: Mitigating the High-Sparsity Trap --- A Unified Framework for up to $265\times$ Single-GPU Acceleration of Visual Generation；2609.23153v2；arXiv 2026-09-19；最新v2 2026-10-08。
**原文**：https://arxiv.org/html/2609.23153v2

RoLA补偿稀疏短预热、按噪声轴划分PCM/DMD的CrossDistill、FP8 W8A8和融合核。

- **正确但计时边界欠缺**：265×5090 /220×H100。Wan2.1-T2V-14B 720×1280 81帧，dense50步CFG=NFE100→3步无CFG=NFE3；数字为去噪时间，排除text/VAE。（Table2; §1 footnote1; §5.1）
- **正确**：已发现High-Sparsity Trap。step-local损失下降而终端漂移持续；不是用户terminal latent L2改善仍损伤运动的同一命题。（§3）
- **基本正确需逐权重**：3–4步90–97%权重。官方checkpoint表确有3/4步及不同模型稀疏度；265×配3步97%，不能配4步90%质量。（官方README）

**质量与加速关联记录**（区分同表配置、跨表方法关联、跨硬件与缺项）：

1. 设置：model=Wan2.1-T2V-1.3B；resolution=480×832；frames=81；source=Table2；sampling_steps=NR；CFG=baseline50步CFG(NFE100)；method无CFG(NFE3)；quality_hardware=NR；latency_hardware=RTX5090 and H100；prompt_seed_pairing=NR；timing_scope=DiT denoising；排除text/VAE。
   - 基线：NFE=100；VBench_Total=83.21；VB2_Total=56.02；denoising_5090_s=182；denoising_H100_s=92。
   - 方法：NFE=3；sparsity=0.9；VBench_Total=82.64；VB2_Total=55.85；denoising_5090_s=1.3；denoising_H100_s=0.6。
   - 口径：同Table2的能力细分在main_tables完整保留；text/VAE排除，5090专家切换包含，H100双专家常驻。
   - 关联强度：same_main_table_configuration；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。
2. 设置：model=Wan2.1-T2V-14B；resolution=720×1280；frames=81；source=Table2；sampling_steps=NR；CFG=baseline50步CFG(NFE100)；method无CFG(NFE3)；quality_hardware=NR；latency_hardware=RTX5090 and H100；prompt_seed_pairing=NR；timing_scope=DiT denoising；排除text/VAE。
   - 基线：NFE=100；VBench_Total=83.69；VB2_Total=60.2；denoising_5090_s=4769；denoising_H100_s=1757。
   - 方法：NFE=3；sparsity=0.9；VBench_Total=83.42；VB2_Total=59.36；denoising_5090_s=23.7；denoising_H100_s=10.5。
   - 口径：同Table2的能力细分在main_tables完整保留；text/VAE排除，5090专家切换包含，H100双专家常驻。
   - 关联强度：same_main_table_configuration；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。
3. 设置：model=Wan2.1-T2V-14B；resolution=720×1280；frames=81；source=Table2；sampling_steps=NR；CFG=baseline50步CFG(NFE100)；method无CFG(NFE3)；quality_hardware=NR；latency_hardware=RTX5090 and H100；prompt_seed_pairing=NR；timing_scope=DiT denoising；排除text/VAE。
   - 基线：NFE=100；VBench_Total=83.69；VB2_Total=60.2；denoising_5090_s=4769；denoising_H100_s=1757。
   - 方法：NFE=3；sparsity=0.97；VBench_Total=83.15；VB2_Total=58.05；denoising_5090_s=18.0；denoising_H100_s=8.0。
   - 口径：同Table2的能力细分在main_tables完整保留；text/VAE排除，5090专家切换包含，H100双专家常驻。
   - 关联强度：same_main_table_configuration；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。
4. 设置：model=Wan2.2-T2V-A14B；resolution=720×1280；frames=81；source=Table2；sampling_steps=NR；CFG=baseline50步CFG(NFE100)；method无CFG(NFE3)；quality_hardware=NR；latency_hardware=RTX5090 and H100；prompt_seed_pairing=NR；timing_scope=DiT denoising；排除text/VAE。
   - 基线：NFE=100；VBench_Total=84.21；VB2_Total=60.36；denoising_5090_s=4545；denoising_H100_s=1508。
   - 方法：NFE=3；sparsity=0.9；VBench_Total=83.75；VB2_Total=59.77；denoising_5090_s=32.4；denoising_H100_s=10.5。
   - 口径：同Table2的能力细分在main_tables完整保留；text/VAE排除，5090专家切换包含，H100双专家常驻。
   - 关联强度：same_main_table_configuration；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。
5. 设置：model=Wan2.2-T2V-A14B；resolution=720×1280；frames=81；source=Table2；sampling_steps=NR；CFG=baseline50步CFG(NFE100)；method无CFG(NFE3)；quality_hardware=NR；latency_hardware=RTX5090 and H100；prompt_seed_pairing=NR；timing_scope=DiT denoising；排除text/VAE。
   - 基线：NFE=100；VBench_Total=84.21；VB2_Total=60.36；denoising_5090_s=4545；denoising_H100_s=1508。
   - 方法：NFE=3；sparsity=0.97；VBench_Total=83.36；VB2_Total=58.46；denoising_5090_s=25.1；denoising_H100_s=8.0。
   - 口径：同Table2的能力细分在main_tables完整保留；text/VAE排除，5090专家切换包含，H100双专家常驻。
   - 关联强度：same_main_table_configuration；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。

**指标全集**：VBench Total, VBench-2.0 total, Creativity, Common Sense, Controllability, Human Fidelity, Physics, Within-prompt video embedding cosine distance, Within-prompt video embedding L2 distance, Paired terminal latent MSE, Validation flow-matching loss, Wall-clock latency, Latency ratio, Sparsity, Network function evaluations。各指标方向、定义、无统一通过阈值等已入JSON。

- 50步匹配CFG的oracle干预用32 prompts×4 seeds，不能写为四步同一实验。
- 本工作已经讨论局部误差代理失真；“只有我们发现代理失真”过宽。

### RoLA

**身份**：RoLA: Rotary-Positioned Low-Rank Linear Attention for Efficient Diffusion Transformers；2609.06712v3；arXiv 2026-09-06；最新v3 2026-09-21。
**原文**：https://arxiv.org/html/2609.06712v3

先非线性低秩映射，再在低秩特征外施加截断预训练RoPE；可复用全局K^TV摘要，RMSNorm和门控融合稀疏支路。

- **基本正确**：旋转位置对齐低秩线性补偿。精确关系是RoPE位于非线性特征映射之后；RoPE/非线性一般不交换。（§4）
- **遗漏**：运动方向普遍未涉及。附录10含MR/MOU/DSR等VBench2细分，虽不等于逐片光流方向。（Table8）

**质量与加速关联记录**（区分同表配置、跨表方法关联、跨硬件与缺项）：

1. 设置：model=Wan2.1-1.3B；resolution=480p；frames=NR；steps=NR；hardware=H100 80G；source=Table4/7；sampling_steps=NR；CFG=NR；quality_hardware=H100 80G；latency_hardware=H100 80G；prompt_seed_pairing=NR；timing_scope=DiT denoising；排除text/VAE；Wan2.2另排除expert切换。
   - 基线：SC=0.9403；MS=0.9557；BC=0.9498；IQ=0.651；AQ=0.6088；denoising_s=50.9。
   - 方法：SC=0.9521；MS=0.9812；BC=0.949；IQ=0.6492；AQ=0.6068；PSNR_dB=25.67；SSIM=0.86；LPIPS=0.121；denoising_s=21.7；sparsity=0.9。
   - 口径：五质量分项仍会下降，不能把competitive写成逐项无损。
   - 关联强度：same_main_table_configuration；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。
2. 设置：model=Wan2.1-14B；resolution=720p；frames=81；steps=NR；hardware=H100 80G；source=Table4/7；sampling_steps=NR；CFG=NR；quality_hardware=H100 80G；latency_hardware=H100 80G；prompt_seed_pairing=NR；timing_scope=DiT denoising；排除text/VAE；Wan2.2另排除expert切换。
   - 基线：SC=0.9698；MS=0.985；BC=0.9681；IQ=0.6996；AQ=0.6319；denoising_s=1075.7。
   - 方法：SC=0.9629；MS=0.9853；BC=0.9537；IQ=0.6783；AQ=0.6294；PSNR_dB=28.65；SSIM=0.891；LPIPS=0.108；denoising_s=409.3；sparsity=0.9。
   - 口径：五质量分项仍会下降，不能把competitive写成逐项无损。
   - 关联强度：same_main_table_configuration；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。
3. 设置：model=Wan2.2-A14B-T2V；resolution=720p；frames=81；steps=40；hardware=H100 80G；source=Table4/7；sampling_steps=40；CFG=NR；quality_hardware=H100 80G；latency_hardware=H100 80G；prompt_seed_pairing=NR；timing_scope=DiT denoising；排除text/VAE；Wan2.2另排除expert切换。
   - 基线：SC=0.9701；MS=0.9866；BC=0.9629；IQ=0.7102；AQ=0.6518；denoising_s=1584.6。
   - 方法：SC=0.9645；MS=0.9856；BC=0.9589；IQ=0.6915；AQ=0.6401；denoising_s=548.0；sparsity=0.9。
   - 口径：五质量分项仍会下降，不能把competitive写成逐项无损。
   - 关联强度：same_main_table_configuration；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。

**指标全集**：Subject Consistency, Motion Smoothness, Background Consistency, Imaging Quality, Aesthetic Quality, Peak Signal-to-Noise Ratio, Structural Similarity, Learned Perceptual Image Patch Similarity, Dynamic Spatial Relationship, Instance Preservation, Multi-View Consistency, Motion Rationality, Motion Order Understanding, Complex Landscape, Shift invariance residual, Normalized L2 error, Cosine similarity, Wall-clock latency, Latency ratio, Sparsity, Operation count。各指标方向、定义、无统一通过阈值等已入JSON。

- RoLA standalone主表是多步适配；Wan2.2附录明确40步，不是Spark的3步模型。
- latency仅DiT，排除text/VAE，Wan2.2还排除专家切换。

### CrossDistill

**身份**：CrossDistill: Balancing Quality and Diversity via Trajectory-Level Hybrid Few-Step Distillation；2609.14725v2；arXiv 2026-09-13；最新v2 2026-09-20。
**原文**：https://arxiv.org/html/2609.14725v2

高噪段轨迹保持PCM，低噪段分布匹配DMD；在crosspoint耦合，而非简单全时间混合两种loss。

- **正确**：轨迹混合蒸馏。默认4步为1高噪PCM+3低噪DMD，crosspoint0.94；Spark3步是1+2。（§3.1）

**质量与加速关联记录**（区分同表配置、跨表方法关联、跨硬件与缺项）：

1. 设置：model=Wan2.1-T2V-1.3B；resolution=480×832；seeds_per_prompt=5；source=Table1；frames=NR；sampling_steps=baseline50+CFG→NFE100；method4无CFG→NFE4；CFG=NR；quality_hardware=NR；latency_hardware=NR；prompt_seed_pairing=NR；timing_scope=NR。
   - 基线：VBench_Quality=85.09；VBench_Semantic=75.73；VBench_Total=83.22；VJEPA2_CosDistance=0.124；VJEPA2_L2Distance=27.09；VideoMAEv2_CosDistance=0.0271；VideoMAEv2_L2Distance=2.91；NFE=100；latency_s=NR。
   - 方法：VBench_Quality=85.41；VBench_Semantic=77.21；VBench_Total=83.77；VJEPA2_CosDistance=0.106；VJEPA2_L2Distance=24.7；VideoMAEv2_CosDistance=0.0195；VideoMAEv2_L2Distance=2.64；NFE=4；latency_s=NR。
   - 关联强度：same_table_NFE_and_quality_wallclock_NR；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。
2. 设置：model=Wan2.1-T2V-14B；resolution=480×832；seeds_per_prompt=5；source=Table1；frames=NR；sampling_steps=baseline50+CFG→NFE100；method4无CFG→NFE4；CFG=NR；quality_hardware=NR；latency_hardware=NR；prompt_seed_pairing=NR；timing_scope=NR。
   - 基线：VBench_Quality=85.97；VBench_Semantic=76.68；VBench_Total=84.11；VJEPA2_CosDistance=0.125；VJEPA2_L2Distance=27.15；VideoMAEv2_CosDistance=0.0252；VideoMAEv2_L2Distance=2.83；NFE=100；latency_s=NR。
   - 方法：VBench_Quality=85.96；VBench_Semantic=78.44；VBench_Total=84.46；VJEPA2_CosDistance=0.095；VJEPA2_L2Distance=23.88；VideoMAEv2_CosDistance=0.0154；VideoMAEv2_L2Distance=2.57；NFE=4；latency_s=NR。
   - 关联强度：same_table_NFE_and_quality_wallclock_NR；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。

**指标全集**：VBench Quality, VBench Semantic, VBench Total, Within-prompt video embedding cosine distance, Within-prompt video embedding L2 distance, Student-teacher trajectory cosine similarity, Normalized L2 error, Network function evaluations, Wall-clock latency。各指标方向、定义、无统一通过阈值等已入JSON。

- 独立论文未报告可配对wall-clock主表，秒数NR，NFE与质量仍完整记录。
- 同prompt5 seeds，paired bootstrap over prompts10000重采样；多样性越高不代表运动更贴近dense。

### JetDiffusion

**身份**：JetDiffusion: Pushing the Speed Limits of Video Generation with NVFP4 Sparse Attention；2611.33268v1；arXiv v1 2026-11-24；ICLR2027投稿状态不作为已录用。
**原文**：https://arxiv.org/html/2611.33268v1

VSA式cube选择+NVFP4 sparse attention；重建预热、ODE初始化并加重建正则、DMD；NVFP4线性层与3步采样。

- **版本不一致**：282×。附件引用arXiv2611.33268v1实际为273×；282×在第三方转录OpenReview旧稿有迹象，但该源不替代当前原文。应引用273×并注明估算基线与TAEHV。（摘要/Table8/A.13）
- **正确需分组**：90%时8–29×attention。RTX5090与GB300采用不同PV精度及dense后端；主表与controlled benchmark是两套计时，不可混算。（Table2/7/A.10）

**质量与加速关联记录**（区分同表配置、跨表方法关联、跨硬件与缺项）：

1. 设置：model_family=14B；frames=77；resolution=768×1280；steps=3；decoder=TAEHV；quality_seed=42；latency_hardware=RTX5090；quality_hardware=GB200；source=AppendixA.15 Table22/23；sampling_steps=3；CFG=NR；prompt_seed_pairing=NR；timing_scope=作者E2E含所列decoder；dense14B baseline估计与method实测分开。
   - 基线：name=TurboDiffusion-14B；E2E_latency_s=27.33；Quality=82.62；Semantic=70.29；Total=80.16。
   - 方法：name=JetDiffusion-14B；E2E_latency_s=11.6；Quality=85.0；Semantic=78.88；Total=83.78。
   - 口径：计时一轮warmup后3次生成取中位数；质量946 prompts×16 dimensions；各系统保留发布pipeline，LightWan骨干2.2。
   - 关联强度：matched_geometry_steps_decoder_but_cross_hardware；质量GB200，速度RTX5090；不是同硬件同运行质量-速度联合测量，且主表dense基线延迟系估算。各平台具体PV精度须依实现分开。
2. 设置：model_family=14B；frames=77；resolution=768×1280；steps=3；decoder=TAEHV；quality_seed=42；latency_hardware=RTX5090；quality_hardware=GB200；source=AppendixA.15 Table22/23；sampling_steps=3；CFG=NR；prompt_seed_pairing=NR；timing_scope=作者E2E含所列decoder；dense14B baseline估计与method实测分开。
   - 基线：name=LightWan2.2-A14B；E2E_latency_s=12.28；Quality=84.32；Semantic=80.87；Total=83.63。
   - 方法：name=JetDiffusion-14B；E2E_latency_s=11.6；Quality=85.0；Semantic=78.88；Total=83.78。
   - 口径：计时一轮warmup后3次生成取中位数；质量946 prompts×16 dimensions；各系统保留发布pipeline，LightWan骨干2.2。
   - 关联强度：matched_geometry_steps_decoder_but_cross_hardware；质量GB200，速度RTX5090；不是同硬件同运行质量-速度联合测量，且主表dense基线延迟系估算。各平台具体PV精度须依实现分开。
3. 设置：model=Wan2.1-14B；frames=77；resolution=768×1280；decoder=Wan VAE；source=Table1; Table20；sampling_steps=NR；CFG=NR；quality_hardware=GB200；latency_hardware=RTX5090；prompt_seed_pairing=NR；timing_scope=作者E2E含所列decoder；dense14B baseline估计与method实测分开。
   - 基线：NFE=100；E2E_latency_s=3177；latency_estimated=True；VBench_Total=81.82。
   - 方法：NFE=3；E2E_latency_s=15.64；latency_estimated=False；VBench_Total=84.06。
   - 口径：五seed pooled质量；同WanVAE203×；计时/质量平台如论文所述。
   - 关联强度：matched_geometry_steps_decoder_but_cross_hardware；质量GB200，速度RTX5090；不是同硬件同运行质量-速度联合测量，且主表dense基线延迟系估算。各平台具体PV精度须依实现分开。

**补充质量实验**：[{"source": "A.17 Fig8", "metric": "human preference share", "ties": "half a vote", "comparisons": [{"comparator": "TurboDiffusion-14B", "JetDiffusion_share_pct": 67.5}, {"comparator": "Wan2.1-14B", "JetDiffusion_share_pct": 49.0}, {"comparator": "LightWan2.2-A14B", "JetDiffusion_share_pct": 48.5}]}]


**指标全集**：VBench all 16 dimensions, VBench Quality, VBench Semantic, VBench Total, Human preference share, Wall-clock latency, Latency ratio, Sparsity, Network function evaluations, Validation flow-matching loss。各指标方向、定义、无统一通过阈值等已入JSON。

- 273×用估算BF163177s对实测TAEHV11.64s；同Wan VAE为203×。
- 主要质量Table1采用Wan VAE，不能配TAEHV最高速度当作完全同设置；Table22/23提供匹配几何/步数/解码器的独立比较。
- Table1各方法仍保留自身默认分辨率帧数与步数；不是严格同配置公平排行榜。

### MonarchRT

**身份**：MonarchRT: Efficient Attention for Real-Time Video Generation；2602.12271v1；NeurIPS 2026（作者/实验室主页已核）。
**原文**：https://arxiv.org/html/2602.12271v1

按3D轴对齐的Monarch因子分解，tiled细化；既有免训练迭代拟合，也有训练后1次迭代。完整attention可保持稠密。

- **基本正确但严重遗漏**：3D Monarch+微调；oracle top-k少步失败。§5.2 Table3/4还专门评测免训练Self-Forcing与4步双向Wan；不能全归为必须训练。（§5.1–5.2）
- **需定义**：95%稀疏。有效因子参数稀疏，非真实attention95%元素置零；不可直接与block-drop率同列。（§4; author project note）
- **证据不支持普遍结论**：证明90–97%+4步几乎必须联合微调。免训练90%有效稀疏仍有竞争结果；模型/算子范围都必须限制。（Table3/4）

**质量与加速关联记录**（区分同表配置、跨表方法关联、跨硬件与缺项）：

1. 设置：model=Self-Forcing；resolution=480p；frames=81；hardware=RTX5090；source=Table1/8; author project；training=fine-tuned；sparsity=0.95；sampling_steps=NR；CFG=NR；quality_hardware=NR；latency_hardware=RTX5090；prompt_seed_pairing=NR；timing_scope=作者报告E2E/attention分项；text/VAE边界NR。
   - 基线：VBench_Quality=0.844；VBench_Semantic=0.804；VBench_Total=0.836；E2E_latency_ms=8309.06。
   - 方法：VBench_Quality=0.846；VBench_Semantic=0.805；VBench_Total=0.838；E2E_latency_ms=6094.45。
   - 口径：16FPS另启torch.compile；不可用16FPS替换未compile表8延迟。
   - 关联强度：paper_variant_linkage；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。
2. 设置：model=Wan2.1-T2V-1.3B DMD4step；resolution=480p；frames=81；hardware=RTX5090；source=Table2/7；training=fine-tuned；sparsity=0.95；sampling_steps=NR；CFG=NR；quality_hardware=NR；latency_hardware=RTX5090；prompt_seed_pairing=NR；timing_scope=作者报告E2E/attention分项；text/VAE边界NR。
   - 基线：VBench_Quality=0.846；VBench_Semantic=0.8；VBench_Total=0.837；E2E_latency_ms=7164.56。
   - 方法：VBench_Quality=0.842；VBench_Semantic=0.788；VBench_Total=0.832；E2E_latency_ms=4866.97。
   - 口径：97%更快速度不能配95%质量。
   - 关联强度：paper_variant_linkage；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。
3. 设置：model=Wan2.1-T2V-1.3B DMD4step；source=Table4；training=training-free；sparsity=0.9；frames=NR；resolution=NR；sampling_steps=NR；CFG=NR；quality_hardware=NR；latency_hardware=NR；prompt_seed_pairing=NR；timing_scope=作者报告E2E/attention分项；text/VAE边界NR。
   - 基线：name=Dense；VBench_column=0.846。
   - 方法：name=MonarchRT；VBench_column=0.834；PSNR_dB=12.657；SSIM=0.364；LPIPS=0.585；latency_s=NR。
   - 口径：此免训练90%质量不能配训练95%/97%时间。
   - 关联强度：paper_variant_linkage；按原文同模型/同方法配置关联质量与速度；性能计时与质量benchmark通常是独立实验，不据此推定同prompt/seed。

**指标全集**：VBench all 16 dimensions, VBench Quality, VBench Semantic, VBench Total, Peak Signal-to-Noise Ratio, Structural Similarity, Learned Perceptual Image Patch Similarity, Wall-clock latency, Latency ratio, Sparsity, Generated frames per second, Attention-map reconstruction MSE。各指标方向、定义、无统一通过阈值等已入JSON。

- Table2正文VSA85%，附录Table10列VSA90%，原文存在标注不一致，引用时各自按表标注并登记。
- Table4 VBench列0.846 dense与附录Quality一致，不能擅称Total；保留列名VBench。

## 通用验收口径

同一行至少固定：骨干与权重、T2V/I2V/自回归、分辨率与帧数、NFE与CFG、硬件/卡数、attention后端与精度、稀疏定义、训练预算、计时边界、prompt/seed、评价器版本。没有报告的字段填NR。

质量表中的no degradation通常是作者对所选指标/可视化的判断，没有统一的数值合格线。不能把VBench总分、MS、PSNR或latent MSE中的任一个直接解释为逐片运动方向保真。多seed统计须区分pooled scores与per-seed mean±SD；CrossDistill的paired bootstrap单位为prompt；Jet主表明确946 prompts、16维、5 seeds。

完整数值表格按论文版本保存在[raw_tables/trainable](raw_tables/trainable)；逐篇身份、claims、指标与配置关联见[trainable_papers.json](trainable_papers.json)。汇总[RESULT_ROWS.csv](RESULT_ROWS.csv)保留配对强度，不据此声称同一次运行。
