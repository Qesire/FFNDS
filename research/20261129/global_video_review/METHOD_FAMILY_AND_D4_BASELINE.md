# 方法族与四步基线：固定1095，恢复已有主实验的地位

## 结论

1. **完整视频来源已按用户指定改为 vbi_1095 / C00012、seed42。** 生成入口、打包器、输出文件名和原生40三路原片身份均同步更新。新增预算仍为一条 m-Hold，复用同源 Dense40、Hold、VGen。当前尚无这条新视频。
2. **四步FFNDS与已执行的40步S18属于同一跨步复用研究方向，但已经分成两个算法族。** 四步保留当前探针，近似模块；S18在跳步时近似整个guided denoiser输出。此前规划的“原生40步模块恢复”才是四步方法的同族迁移，这一迁移尚未完成。
3. **四步已经有可认可、可固定使用的主研究基线：完整 centered＋wide8192，C128 BF16、固定P64。** 它已有50源三臂完整视频、七项评分、12源重复配对计时及用户正面反馈。上一轮只突出新codec五源实验，没有把这组主实验带回整体总结，低估了四步基线的成熟程度。

本轮认可的是一个有完整质量与速度证据的研究起点。下面保留它相对Dense4的具体取舍，以及新压缩版本各自的证据层级。

## 1. 步数不定义方法族，计算对象和当前观测定义方法族

| 层级 | 四步FFNDS与原生40步S18的关系 |
|---|---|
| 研究目标 | 都利用跨步复用减少视频生成计算，要求完整视频与资源成本可接受 |
| 宽泛范式 | 保存原生锚点，根据当前可用输入与历史构造近似，在原生观测时更新 |
| 实际算法族 | 四步是“当前探针支持的模块恢复”；S18是“整网输出的跨步预测” |
| 族内变体 | 前者包括C64/INT8、exact/decoded-P；后者包括Hold/VGen/Scalar/MS/m-Hold |

### 四步：当前输入上的模块恢复

固定步s、层ℓ及模块，真实输出为 \(y=F(U)\)。行轴为空间—视频位置，通道轴为模块输出通道。令P抽取64个当前原生输出行，B为历史与当前便宜计算形成的底座，\(H_P=I-P^\top P\)。共同信息接口可写成

\[
\boxed{\widehat y=H_P\left[B+\mathcal R_\phi(Py-PB)\right]+P^\top Py.}
\]

这个接口的关键是确实取得当前 \(Py\)。attention仍执行当前Q/K/V、selected响应及P对全K/V的原生查询；low attention还读取当前V均值与尺度。P经当前块尾算子得到真实FFN输入，FFN再查询自己的P教师。\(\mathcal R_\phi\)在attention与FFN中具体实现不同，此式不将两者误写为同一个ridge回归。

C64/INT8改变历史表示；exact-C_P/decoded-P改变拟合使用的历史底座。两种P接口的最终P行都由**当前原生教师**覆写。“exact-C_P”指未压缩的历史缓存P行，并非只有这一臂取得精确当前教师。[D4执行与张量审计](../d4_recovery_and_conditional_cache/runtime/RUNTIME_AUDIT.md)

### S18：整网guided输出预测

令G为原生整网与双CFG合成的函数，\(\mathcal N\)为18个原生时点，则

\[
\boxed{
\widehat v_s=
\begin{cases}
G_e(z_s,\tau_s,c), &s\in\mathcal N,\\
\Psi(z_s,\tau_s,\sigma_s;\mathcal H^{native}_{e,<s}),&s\notin\mathcal N.
\end{cases}}
\]

其余22步仍执行UniPC更新，但没有当步self-attention、cross-attention、FFN或P64输出。Hold、VGen、MS改变的是预测器\(\Psi\)。m-Hold使用

\[
m_a=z_a-\sigma_a v_a,\qquad \widehat v_s=(z_s-m_a)/\sigma_s,
\]

仍属于这一族。它改变保持的对象，并使用当前latent；当前模块教师并未因此恢复。[Native40执行审计](../native40_synthesis/runtime/AUDIT.md)

### 原生40步的两条路线分别登记

| 研究组 | 对象与核心机制 | 当前地位 |
|---|---|---|
| 模块恢复／蒸馏四步 | 当前模块输入、历史底座、当前P64恢复 | 已有完整主实验与四步基线 |
| 模块恢复／原生40步 | 保留相同核心接口，适配原权重、双CFG、长复用、锚点与状态成本 | 与四步同族，实际迁移尚未完成 |
| 整网预测／原生40步 | S18原生时点查询，跳步仅用历史预测guided输出 | 已执行的另一族；旧四臂有整片，新m-Hold目前为局部回放与在线入口 |

原生40与蒸馏四步的权重、CFG配置、专家时序和求解器状态不同，同族迁移也需要真实适配。**现有S18的成片失败不能登记为“四步方法延长到40步失败”，因为该模块迁移尚未实际执行。** 原始两路线见[功能拓扑与40步重设计](https://github.com/Qesire/FFNDS/blob/9cb1894a435aab5cc197837192b61d090995e216/research/20261128/topology_geometry_40step/CORE_TOPOLOGY_AND_REDESIGN.md)。

## 2. 四步可认可的基线具体是哪一个

以三臂主实验的名称为准：

| 角色 | 具体配置 | 用途 |
|---|---|---|
| D：Dense4 | 同一个四步蒸馏模型，原生attention＋原生FFN | 任务质量和完整请求时间的原生参照 |
| W：FFN-only | 原生attention＋BF16 wide8192 FFN、固定P64 | 仓库当前默认入口；分离attention扩展增益的对照 |
| **M：完整四步主研究基线** | **BF16 wide8192＋high OUT-ABS＋low mass-centered OUT-D，固定P64、C128 BF16、HHLL** | **后续方法与状态表示改进的冻结起点** |

M的完整身份为 `wide8192_high_OUT-ABS_low_mass-centered_OUT-D_P64_HHLL`，方法绑定版本 `4ca6b1b14b90965269a7b480f4fd5bfc75f64f37`。[固定方法与源码身份](../d4_recovery_and_conditional_cache/runtime/source/FROZEN_METHOD_BINDING.json)

W与M分别保留其角色：根入口的默认W不等于当前研究只做到FFN；M已经完成后来的完整系统主实验。认可M为本研究基线，也不把Dense4参照删除或改成Dense40。

### 50源完整质量与正式计时

学校作业206224完成50个独立图像簇、seed42、D/W/M共**150条质量原片**、**1050个逐视频评分**。预选12源，每源三轮三臂，共**108次正式计时**，方法、输入与运行身份已绑定。后续独立分析复算了评分、配对倍率和区间。[50源主实验](https://github.com/Qesire/FFNDS/blob/592e0fcbd3865e567270d119f67067b60b6ab6bf/research/20261127/centered_medium_eval/QUALITY_REPORT_206224.md)

| 比较 | 完整请求速度 | 质量结论 |
|---|---|---|
| **M相对W** | **1.13639×**，95% CI **1.10224–1.16272×**；时间节省约12% | **七项全部通过预设−0.5pp非劣检验**；主体一致性、I2V背景保持均值提高 |
| **M相对Dense4** | **1.16721×**，95% CI **1.13521–1.19948×**；时间节省约14.33% | 五项非劣通过；美学与成像质量保留INCONCLUSIVE |

完整请求算术均值为Dense4 **40.78523s**、W **39.70311s**、M **34.95769s**；倍率先对每源三轮求均值，再对来源时间比取几何平均。M/D在12/12来源平均请求中更快。计时包括在线锚点、当前教师、缓存、解码与保存；冷初始化、首次编译和预热单列。[正式速度与资源复核](https://github.com/Qesire/FFNDS/blob/592e0fcbd3865e567270d119f67067b60b6ab6bf/research/20261127/centered_medium_eval/analysis_20261128/SPEED_AND_MEMORY_ANALYSIS.md)

质量最强的增量结论是：**加入当前attention近似后，完整系统在已有FFN-only基础上进一步加速，并保持七维相对W的非劣。** M/W主体一致性均值提高0.33331pp，I2V背景保持提高0.06984pp，二者配对区间均高于零。[逐项质量区间](https://github.com/Qesire/FFNDS/blob/592e0fcbd3865e567270d119f67067b60b6ab6bf/research/20261127/centered_medium_eval/analysis_20261128/QUALITY_ANALYSIS.md)

相对Dense4，M的成像均值差为−1.04212pp，95% CI为[−1.97672,−0.28272]：平均分下降已有证据，超过0.5pp容差的幅度仍未确定。美学差−0.22781pp，区间[−0.73448,+0.27470]。因此“可认可的四步基线”表示已有可复用的完整质量—速度取舍，不将原七维总判定改写为全部PASS。

用户已经对已有片的实际表现给出正面反馈，11月28日的[竞争力复核](https://github.com/Qesire/FFNDS/blob/592e0fcbd3865e567270d119f67067b60b6ab6bf/research/20261127/centered_medium_eval/analysis_20261128/COMPETITIVENESS_REVIEW.md)也明确记录了这一判断。预选24源逐项盲审尚未填写，只限制“已完成这24源正式盲审”的声明，不取消已有观看反馈与主实验证据。

### 基线的成本已经测到哪里

完整BF16 M实测最大allocated为**64.19879GiB**，主要FFN历史30.20096GiB、low-attention历史及恢复字段15.19486GiB，合计45.39582GiB。64.20GiB来自三臂共进程配置；同进程D/W的47.57GiB带有常驻wide端口，不能用作独立纯Dense峰值。

这使后续问题具体化为：在已成立的四步质量—速度起点上压缩状态，或改变组件组合。基线本身不需要再被一轮局部回归实验重新证明存在。

## 3. 新INT8结果的位置：已实测低状态变体，主基线继续冻结

五源codec实验复用job206224中的五条M原片作为参照，四个候选各生成五条完整视频，评分作业214157。四臂均通过其预定工程数值门：五个指定均值维度损失不超过1pp，加成像／美学单源损失不超过3pp。它与50源主实验的七维统计非劣检验是两套定义。[D4完整结果与源码审计](../d4_recovery_and_conditional_cache/README.md)

| low-attention表示 | latent相对冻结M的L2 | RGB RMSE | 所列low逻辑状态 |
|---|---:|---:|---:|
| C128 BF16 | 参照 | 参照 | 15.194857GiB |
| C64 / exact-C_P | 2.541161% | 0.019801 | 9.203494GiB |
| C64 / decoded-P | 2.354217% | 0.019526 | 9.179080GiB |
| C128 INT8 / exact-C_P | **0.752046%** | **0.016741** | **9.368289GiB** |
| C128 INT8 / decoded-P | **0.732097%** | 0.016793 | **9.343874GiB** |

这些latent数字的分母是冻结M，不能称为“对Dense4只有0.73%误差”。表中的GiB是指定字段容量，不是新测峰值。新codec尚无正式配对速度和实际峰值；其验收实现仍有CPU码字哈希搬运与完整BF16 C物化，不能把验收运行时间作为已优化生产性能。

INT8的两种P接口没有一致胜者：decoded的latent均值低2.653%，RGB与时间差分均值却分别略高0.312%、0.181%；相对exact，其vbi_0440美学下降1.400352pp，造成较大的当前单源尾部。五个反复使用的开发来源没有建立两者普遍优越或统计显著差异。[逐源比较](../d4_recovery_and_conditional_cache/statistics/FINDINGS.md)

因此建议保持两个明确层级：

- **主研究基线：完整C128 BF16 M。** 它拥有最完整的质量、速度和实际峰值证据。
- **低状态工作候选：INT8＋exact-C_P sidecar。** 相比decoded仅多25MiB，当前RGB／时间差分均值略优，单源美学尾部较小。此选择是工程偏好，decoded仍作为同codec对照，不宣称统计胜出。

`wide8192_all_int8_joined`量化的是FFN三字段缓存；这里的`d4_c128i8_sidecar`量化的是low-attention C，两者配置及结果不能混用。联合PRESS与A31条件创新目前仍是数学／CPU构造，也不替代上述已成片基线。

## 4. 1095的执行与后续比较口径

当前1095对应搅拌鸡蛋场景，source cluster为C00012。N40完整生成和打包已绑定1095本身的Dense40、Hold、VGen媒体与trace身份；运行计划见[RUN_PLAN.json](runtime/RUN_PLAN.json)，命令见[运行说明](runtime/README.md)。既有0632实验统计保持原身份。

1095也是四步50源主实验中的已知成像评分敏感来源：M−Dense4为−9.0158pp，W−Dense4为−7.6002pp，M−W为−1.4156pp。已有D/W/M原片可以用于解释这个案例。四步和40步的模型及采样器不同，观看时分别以Dense4和Dense40作参照；本次只新增一条原生40 m-Hold，不把跨模型视频差异全部归因于近似器。

后续材料统一使用“模块恢复／四步”“模块恢复／原生40适配”“整网预测／原生40”三组名称。四步新方法先对冻结M报告增量，再保留Dense4的最终比较；S18及m-Hold继续对Dense40报告真实完整轨迹。这样可持续积累四步已经成立的成果，同时独立判断40步不同路线的实际价值。
