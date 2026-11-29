# 原始 40 步 latent 交接验收

学校作业 213211 运行完首条的 40 步推理和视频写出，随后我们的轨迹连续性断言失败。该断言直接比较上一步 UniPC 产物和下一个 denoiser 入口，忽略了原生调度器的数值边界。

本次运行启动时为 DTYPE=BF16、SENSITIVE_LAYER_DTYPE=None。哈希绑定的 LightX2V 环境代码将 None 解释为沿用模型 dtype。原版 UniPC 在 step_post 以 FP32 更新。BaseScheduler.step_pre 在两个 dtype 相同且 keep_latents_dtype_in_scheduler 为 false 时将 latent 转为 BF16。使用学校源码中通过哈希校验的两个 dtype 函数和 BaseScheduler 做最小 CPU 复现，观察到 FP32 → BF16，结果精确等于原张量转换为 BF16。

新采集器记录真实模型入口和 solver 输出的 dtype。在审计副本上验证原生转换后与入口逐位一致，记录发生舍入的步号。生成仍调用原版 scheduler、CFG 和模型，归档保留 40 个实际模型入口、末步 solver latent 以及 40 个 guided flow。

- Dense 五源替换作业为 214160，S18 四族作业 214161 依赖该 Dense 成功，Native40 评分作业 214162 依赖 S18 完成。
- 四步四族的 20 条视频、末端 latent 与同 codec 配对码字已全部验签，四步评分作业为 214157。
