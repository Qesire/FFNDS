# FFNDS 四步方法定义

FFNDS 利用相邻去噪步中同一层、同一时空位置的历史响应估计当前输出，再用当前输入上的 64 个原生观测校正。一个视频内每层分别保存历史；每次生成从新轨迹开始。本文定义 2026-12-01 的已实现版本。公式与求解见[算子推导](DERIVATION.md)，状态的写入位置、读出顺序和调用次数见[计算图](COMPUTATION_GRAPH.md)。[所据实现与证据版本](https://github.com/Qesire/FFNDS/tree/83bf9c168d39fa5de0bdd4f4da18e43291bb49df)

## 适用模型与方法身份

| 场景 | 保留的方法 | 四步中实际替换的计算 |
|---|---|---|
| Wan2.2-I2V-A14B 四步，只加速 FFN | **BF16 `wide8192`**，独立 FFN 入口的默认 | 两个专家各在自己的第二次调用恢复 FFN，四步均执行原生注意力。 |
| 同一 I2V 模型，联合加速 | **J11**，联合主方法。**M00** 是 BF16 联合参照 | 同时恢复 FFN 与自注意力。J11 改变 FFN 输入历史与低噪注意力历史的存储表示。M00 使用相同的两段恢复调度。 |
| Wan2.1-T2V-14B LightX2V 四步蒸馏模型 | **重校双锚 J11（`recal`）**，T2V 主方法 | 单个 DiT 专家在两个时间段分别建立 FFN 与注意力锚点。两个时间段分别校准，实际使用同一套 DiT 权重。 |
| 同一 T2V 模型，两种注意力备选 | **`compact`** 优先吞吐；**`pca31`** 优先节省显存并保持接近双锚的输出 | 两者保留 `recal` 的 FFN 和前两步注意力，只改变后两步注意力的历史与读出。 |

每个模型的 Dense4 执行对应四步学生的原生 FFN 与原生注意力。Chipmunk 是 T2V 外部对照，原生 40 步采样有单独的实验记录。[方法与成片证据](../../research/20261201/methods/README.md) · [已归档构造](../../archive/20261201/methods/README.md)

## 坐标、观测与时序

全文按代码以 $s=0,1,2,3$ 记四次去噪调用，层号为 0–39。一个位置是 latent 网格上的一个 token。I2V 的网格为 21×29×52（31,668 行），T2V 为 21×30×52（32,760 行）。每行模型宽度 5,120，自注意力为 40 个头、每头 128 通道。P64 是固定的 64 个时空位置。迁移到 T2V 时将原探针的三维坐标按新网格重新展平。FFN 在这些行计算完整非线性网络，注意力则让这 64 个查询访问当前全部键和值。[I2V 绑定](../../research/20261130/partial_int8_joint/runtime/source/FROZEN_METHOD_BINDING.json) · [T2V 探针映射](../../reports/20261201/wan21-fourstep-methods/source/attention_recal.py)

| 代码步 | 联合主方法的自注意力 | 联合主方法的 FFN |
|---|---|---|
| 0，第一步 | 原生全行 attention；从当前 Q/K 建立第一段选区路由 | 原生全行 FFN，写入第一段锚点 |
| 1，第二步 | 沿第 0 步路由，对当前 Q/K/V 重算选区；OUT-ABS 用当前 P64 校正 | 从第 0 步锚点恢复，以当前原生 P64 拟合并覆写 |
| 2，第三步 | 原生全行 attention；建立第二段路由，写入质量系数、中心化历史和历史设计 | 原生全行 FFN，写入第二段锚点 |
| 3，第四步 | 沿第 2 步路由重算选区；中心化 OUT-D 运输历史，用设计差与当前 P64 校正 | 从第 2 步锚点恢复，以当前原生 P64 拟合并覆写 |

I2V 的两段分别对应高噪专家和低噪专家。T2V 冻结文件中的 `high` / `low` 标记第一、第二段的校准参数。模型权重、校准得到的矩阵和固定探针布局可供后续请求复用。表中的锚点张量、路由、注意力历史及当步拟合系数均由本条视频生成。[I2V 执行约定](../../research/20261130/partial_int8_joint/school_execution/MAIN_COMPARISON.md) · [T2V 的请求与轨迹断言](../../reports/20261201/wan21-fourstep-methods/source/run_wan21_j11.py)

## 两个算子的接口

**FFN。** 输入是当前块经归一化及条件调制后送入 W1 的行矩阵。原生映射依次执行 W1、tanh 近似 GELU、W2，输出位于 FFN 门控与残差相加之前。锚点存储该输入 $u_a$、原生输出 $y_a$ 和 2,560 个选中隐通道的激活前值 $z_{a,S}$。恢复时在全部位置计算选中通道的跨步激活差，并与离线线性映射、16 个共享模态及探针核读出组合。当前 P64 的原生输出同时用于拟合和最终覆写。命中步按最多 8,192 **行**进行矩阵乘法，末块处理余行。[锚点写入](../../tools/ffnds_fourstep/fourstep_anchor.py) · [恢复与探针读出](../../tools/ffnds_fourstep/fourstep_hit.py)

**自注意力。** 接口接收当前层已投影的 Q/K/V，返回各头的注意力输出；随后由原生输出投影、门控和残差处理。对每个头、每个 128 行查询块，按块平均 Q/K 的点积选择 31 个键块。恢复时全部查询在选定键块上重新做 softmax，P64 另做当前全键注意力并覆写。第一段 OUT-ABS 以当前选区输出为底座，拟合其到全键结果的残差。第二段 OUT-D 用历史遗漏质量系数、当前 value 的均值与尺度恢复底座，再用当前与锚点的选区特征差拟合残差。[块路由与 OUT-ABS](../../research/20261129/d4_recovery_and_conditional_cache/runtime/source/attention_online_structured.py) · [中心化 OUT-D](../../research/20261129/d4_recovery_and_conditional_cache/runtime/source/attention_mass_centered_low.py)

| 历史字段 | M00 | I2V J11 / T2V recal |
|---|---|---|
| FFN 输入锚点 $u_a$ | BF16 | INT8，每 token 内每 128 个输入通道共享 BF16 scale；另存精确 BF16 的 P64 输入行供探针拟合 |
| FFN 输出 $y_a$ 与选中隐通道 $z_{a,S}$ | BF16 | BF16 |
| 第二段注意力中心化历史 $C_a$ | BF16，每头 128 个 value 通道 | INT8，每头、每 128 个 token、每个 value 通道共享 FP32 scale；探针底座取同一份解码结果 |
| 第二段注意力其余字段 | 锚点路由、逐行质量系数、31 列选区设计 | 沿用路由、FP32 质量系数及 BF16 的 31 列设计 |

FFN 和注意力沿不同轴量化。两者在恢复步都读取真实当前 P64 输出，但只有 FFN 为历史探针输入单存精确副本。原生模型权重和大矩阵乘法继续使用各自绑定的计算精度。[FFN 输入编码](../../tools/ffnds_fourstep/u0_int8.py) · [C128 编解码](../../research/20261130/partial_int8_joint/runtime/source/d4_codec.py)

## T2V 两个 31 列备选的分界

| 备选 | 第 2 步写入什么 | 第 3 步如何使用 |
|---|---|---|
| `compact` | 重选路由，以当前选区输出构造 31 列特征，用当前 P64 做 OUT-ABS 恢复；输出本步预测，保存路由、BF16 特征和按 value 尺度归一化的系数。全行原生 attention 只出现在第 0 步。 | 用当前 value 尺度恢复历史预测；从 P64 拟合每头一个增益、每通道一个截距，再覆写 P64。 |
| `pca31` | 保留全行原生 attention。从“原生输出减去选区输出”的标准化残差中抽 512 行，每头估计 31 个主方向，保存全行 BF16 坐标、基和路由。 | 以基和当前 value 尺度形成解码先验，在 P64 上用带先验的岭回归更新 31 维读出，覆写 P64。 |

两种备选都在第 2 步重新计算第二个**完整 FFN 锚点**。路由选 31 个键块、历史有 31 个特征坐标、FFN 的 GEMM 覆盖最多 8,192 行，分别控制注意力支撑、表示宽度和执行分块。[预测历史实现](../../reports/20261201/wan21-fourstep-methods/source/compact_attention.py) · [真实残差实现](../../reports/20261201/wan21-fourstep-methods/source/pca_residual_attention.py)

## 校准与适用边界

I2V FFN 的离线校准来源为 0032、0304、0456。固定通道、线性映射与 16 个模态按专家和层登记，运行时的模态增益与核系数要由本步探针重新求解。I2V 注意力另有冻结的投影、两段正则和校准文件摘要。[I2V 交接及来源身份](../../research/CURRENT_HANDOFF.json) · [注意力参数绑定](../../research/20261130/partial_int8_joint/runtime/source/FROZEN_METHOD_BINDING.json)

T2V 重校使用第 74、208、302 条提示词，FFN 每源取 512 个位置，共拟合两段 × 40 层。注意力在 Dense 与 BF16 wide8192 两种背景上采集，P64 用于读出，448 个留出位置用于评价，两段各得到 64×31 的特征基。部署仅需当步 P64 观测。提示词 258、259 用于开发，260 为预先固定的独立确认。局部探针的精确覆写只约束该算子当步的这 64 行；完整视频质量、端到端计时与显存分别由配对实验给出。[校准收据](../../reports/20261201/wan21-fourstep-methods/receipts/recal/RECALIBRATION.json) · [T2V 原片与逐项质量](../../reports/20261201/wan21-fourstep-methods/README.md) · [I2V 50 源主对照](../../research/20261130/partial_int8_joint/school_execution/MAIN_COMPARISON_RESULTS.md)
