# 旧方法与已结束的实验分支

截至 2026-12-01。下表给出旧名称、停止或更替的实测理由，以及接续时应使用的对照。各日期的源码、运行合同与原始回执仍位于当时的路径。[当前方法表](../../../research/20261201/methods/README.md) · [完整归档索引](../../../ARCHIVE.md)

## 已被后续版本替代

| 场景与旧名称 | 更替依据 | 保留的后继与证据 |
|---|---|---|
| Wan2.2 I2V 四步 FFN 的 `fast512` | 512 行分块是旧执行实现。定型后的 8,192 行分块沿用逐位置锚点和 64 个真实探针。三源六次正式运行逐一复现已封存预测、latent 和解码 RGB。相对同轮 Dense，热整片均值从 41.532 降到 39.440 秒。 | FFN 单模块复现从 [BF16 wide8192 检查点](../../../reports/20261122/fourstep-wide8192-185220/README.md)进入。完整联合方法从 [I2V J11 主对照](../../../research/20261130/partial_int8_joint/school_execution/MAIN_COMPARISON_RESULTS.md)进入。 |
| I2V 早期 attention 的 B（high OUT-ABS、low FIN-C0）与 C（high OUT-ABS、low OUT-D） | 两个开发源上 B 比 A 的整片时间增加 3.07%，C 减少 12.01%。后续沿 C 的 OUT-D 路线发展了低噪阶段历史的中心化编码。早期 A 指 BF16 wide8192 加原生 attention。 | 历史复算用 [B/C 原比较](../../../research/20261124/attention_wide8192/results/joint39/ONLINE_TIMING_REPORT.md)。现在比较联合缓存配置用 [M00 与 J11 的 50 源结果](../../../research/20261130/partial_int8_joint/school_execution/MAIN_COMPARISON_RESULTS.md)。 |
| I2V 四步仅压缩 attention 历史的 C64 / C128 INT8，各带精确 P 副本或在 P 解码 | 四种配置各有五片，均通过当轮数值筛查。C128 INT8 的精确 P / 解码 P 两版对冻结参考的终端 latent 相对 L2 分别为 0.752% / 0.732%。后继选用 C128 INT8、在 P 解码，组合只量化 FFN 输入锚的实现。 | 其余三种保留为 [codec 与探针接口的配对对照](../../../research/20261128/five_video_experiment_families/runtime_v1/D4_RESULTS.md)。完整路径见 [J11 配置与方法合同](../../../research/20261130/partial_int8_joint/README.md)。 |
| Wan2.1 T2V 四步的首版 J11 移植 | 按 I2V 流程在 T2V 的三个来源同时重校 FFN 与 attention 后，游泳 / 演讲两片主体一致性从 0.92601 / 0.96848 升至 0.93293 / 0.97450，终端 latent 相对 Dense 的误差略增。旧数据可复算首次移植和联合重校的差异。 | T2V 默认对照采用重校双锚 J11。[首次移植](../../../research/20261130/wan21_t2v_distill/J11_TRANSFER.md) · [重校与后续原片](../../../reports/20261201/wan21-fourstep-methods/README.md) |

## 有实测依据结束的固定构造

| 固定分支 | 停止依据及范围 | 后继或对照 |
|---|---|---|
| I2V C0、C0-phase0CAL，将第一个采样步也替换为全层近似 | 0392 的 C / C0 / C0-phase0CAL 光流幅度代理为 0.4418 / 0.0385 / 0.0389。单独重校首步使局部误差微降，人工复核仍无动作，触发原方案停止条件。 | 保留原生首步及其锚点。[首条成片与停止记录](../../../research/20261124/attention_wide8192/results/joint39/PHASE0_CAL_FIRST_0392.md) |
| I2V low attention 用完整 128×128 同位置 value 配对替代对角运输 | 在三个开发来源与一个留出来源上，相比对角运输，最终 latent 误差只在 1/4 源下降，对 Dense 的全片 RGB RMSE 在 0/4 源下降。结束这个全矩阵替换方案。 | 后继保留中心化的逐通道历史运输。[同输入机制与四源端到端复核](../../../research/20261124/attention_wide8192/results/joint39/analysis_20261127/paired_value_transport/experiments/E2E_REPORT.md) |
| I2V 五源计算图试验的 09「组合计算图」与 10「组合状态」作为整片加速方案 | 两者相对同卡 BF16 冻结参考的完整请求速度比分别为 0.816×、0.794×。10 将峰值降至 40.56 GiB，但成像平均下降 6.435 个百分点。 | 继续使用已做 50 源比较的 M00 / J11。各个组件的独立结果保留在[五源成片、评分及计时表](../../../research/20261128/graph_state_implementation/five_source_pilot/RESULTS.md)。 |
| Wan2.1 T2V 固定首锚，FFN 与 attention 都直接沿用到末步 | 三源四层、同一末步输入上，FFN 门后相对 L2 的配对中位数是短锚的 2.016 倍，attention 固定 OUT-D 读出的门后**平方误差**是短锚的 6.73 倍，两项均在 12/12 个面板变差。该判断的范围是固定复用方案的局部恢复。 | 保留重校双锚。改变第三步路由和历史写入的两个 31 列版本另有自身轨迹与稳态计时。[单锚与 31 列成片对照](../../../reports/20261201/wan21-fourstep-methods/README.md) |
| Wan2.1 T2V 将第三步预测 FFN 残差按单一系数传给末步 | 扣除末步联合读出已能解释的部分后，该传递方向与剩余误差的门后余弦中位数为 0.029。即使在各面板事后选择最优标量，可消去的剩余平方误差比例中位数也只有 0.130%。 | 结束该标量传递方向，保留第三步 FFN 真锚。端点 16 维修正、用预激活删减锚点坐标另有局部验证。[FFN 读出与容量实验](../../../reports/20261201/wan21-fourstep-methods/README.md) |
| 原生 40 步模型的固定 S18 跳步预算下，Hold、VGen、Scalar、MS-r2 四个配置 | 每臂五条完整视频，原生 CFG 分支调用从每片 80 次降到 36 次。四臂均未通过成像质量预设门槛，平均成像损失最小的 VGen 仍下降 2.54 个百分点。 | Dense40 保留为原始模型参照。Hold 仍用于机制回放，S18 跳步质量结论仅适用于本组固定配置。[五源质量判定](../../../research/20261128/five_video_experiment_families/runtime_v1/N40_RESULTS.md) · [同窗口教师回放](../../../research/20261129/native40_synthesis/school_execution/SKIP_SHADOW_RESULTS.md) |

## 暂停项、诊断与现行对照

- **F10、A01 消融已暂停。** I2V 的 50 源主对照仅包含 Dense4、M00、J11。首批 F10 个别原片留存，统计中未计入这些消融。M00 是完整 BF16 联合方法，仍用于测量量化的成片代价。[三臂评测范围与收据](../../../research/20261130/partial_int8_joint/school_execution/MAIN_COMPARISON.md)
- **原生 40 步的 S14、rank-3 和 S18 正式计时未启动。** 五源成片未过 S18 质量门，仅同窗教师回放及求解器坐标诊断继续。W4/W8 层缓存另有运行依赖，S18 的成片结论不覆盖这两个配置。[40 步评测](../../../research/20261128/five_video_experiment_families/runtime_v1/N40_RESULTS.md) · [求解器坐标回放](../../../research/20261129/native40_synthesis/next_analysis/coordinate_execution/RESULTS.md)
- **FFN-only 的 `wide8192_all_int8_joined` 与完整 J11 的分组及字段不同。** 全锚 INT8 版本作为 FFN 容量备选。FFN-only 默认保留 BF16 wide8192。完整 J11 的 FFN 仅压缩 (u_0)，并使用精确历史探针副本。[全锚 INT8/BF16 十片同卡对照](../../../reports/20261123/wide8192-cache/README.md) · [J11 组成](../../../research/20261130/partial_int8_joint/README.md)
- **Chipmunk 保留为外部基线。** 原始模型复核与 Wan2.1 四步蒸馏移植分别记录。阅读四步对照时使用相同模型与提示词的评分、稳态时间和显存。[T2V 四步 Dense、原移植 J11 与 Chipmunk 对照](../../../research/20261130/wan21_t2v_distill/STEADY_COMPARISON.md)
- **两种 T2V 31 列方案均保留。** 两者都使用双锚 FFN。快速版在第三步跳过全行 attention，真残差版在第三步保留原生 attention，分别适合吞吐和显存约束。三源原片、逐片质量与各自同卡 J11 配对计时见[当前方法与证据](../../../reports/20261201/wan21-fourstep-methods/README.md)。
