# Wan2.1 T2V 四步蒸馏版的 Chipmunk 对照

学校单张 A100-80GB，生成作业 `223215`、评分作业 `223256`。使用 Wan2.1-T2V-14B LightX2V 官方 DMD2 BF16 权重，四步、无 CFG、832×480、81 帧、16 fps。两臂使用作者 VBench 提示词清单第 258 行，原题为 “a person swimming in ocean”，种子 0。两边公开源码未发现对应的四步集成，本次把官方 Chipmunk Triton 路径接到 LightX2V 的 RoPE 后自注意力，保留原 FFN、cross-attention 和求解器。Chipmunk 不跳任何去噪步，前两步全量刷新，后两步每步 38 层走稀疏，缓存驻留 GPU。

| 指标 | Dense FA2 | Chipmunk Triton |
|---|---:|---:|
| 首条端到端（秒，模型加载另计） | 51.390060 | 83.500354 |
| 第 1 步去噪（秒） | 15.236494 | 21.657594 |
| 第 2 步去噪（秒） | 8.003093 | 43.170855 |
| 第 3 步去噪（秒） | 8.016921 | 6.199124 |
| 第 4 步去噪（秒） | 8.046558 | 6.003053 |
| CUDA 峰值已分配显存（GiB） | 33.30 | 48.30 |
| VBench v1 主体一致性 | 0.94577295 | 0.94825333 |
| VBench v1 运动平滑度 | 0.97463573 | 0.97457146 |
| VBench v1 动态程度 | 1 | 1 |

Chipmunk 后两步去噪时间少 24.04%，首条完整请求多 62.48%。计时从文本编码到 MP4 保存，包含首次触发的内核编译。编译、完整注意力和逐视频缓存构建尚无各自的分项时间。VBench 使用论文版本及官方题集为本提示词指定的三个维度，样本数为 1 对。

## 跨视频的复用边界

第 1 步保留当前视频的 log-sum-exp 统计。第 2 步从当前视频注意力计算动态选键，并保存完整注意力输出与同输入稀疏输出的差。第 3、4 步把各自当前稀疏输出加到该差值上。动态索引和输出差都依赖当前视频轨迹，换提示词或初噪后重建。固定网格的 voxel 排列、逆排列、几何局部窗口和兼容的已编译内核可跨视频共享。逐视频刷新成本保留在热态时间内。

- 权重 SHA256 `6b1bb6f418ad21f6f1b4787b6537e9892d7b9f8b5b900f99471d533707cf6ef9`
- Dense 原片 SHA256 `f665cfbccb7075651c2431e87e28dc1dfc87d63fe09f23ff22903f9eb590230d`
- Chipmunk 原片 SHA256 `2e37193bc718a3bbf81dba46548fa02da1cf6af33741b7cca2ac818083301633`

[Chipmunk 官方实现](https://github.com/sandyresearch/chipmunk/blob/b5e8d1c3da6bddc7ca9007c48e91b82087c11490/src/chipmunk/modules/attn.py) · [LightX2V 官方调度配置](https://github.com/ModelTC/LightX2V/blob/acc30da4434bdbf6f3fc825a6ad68d53382d7c70/configs/distill/wan21/wan_t2v_distill_model_4step_cfg.json) · [VBench 论文版本](https://github.com/Vchitect/VBench/tree/d2c30cab5497472af4798bc86f6eb47659381cb4/vbench)
