# FFNDS 四步计算图

**研究谱系：**[从完整计算图连接论文的性质、特征与干预点](../../research/literature/20261204/computation_lineage/README.md)在本执行图之上增加条件入口、算子内部、状态、蒸馏/采样、VAE与评价的文献覆盖层；当前实现、外部方法和候选推导分开标记。

这份图覆盖 Wan2.2 I2V 的 FFN 单模块 `wide8192`、联合方法 J11 和 BF16 联合对照 M00，以及 Wan2.1 T2V 的重校 J11（`recal`）、`compact` 和 `pca31`。图中的步号 $s=0,1,2,3$ 对应一次生成中的第 1 至第 4 个去噪步。每一步串行执行 40 个 Transformer 块。$N$ 为一个视频在一个块中的时空 token 行数，I2V 为 $21\times29\times52=31{,}668$，T2V 为 $21\times30\times52=32{,}760$。每行宽 5,120，自注意力分为 40 个 128 维头。$P$ 为与该模型网格绑定的 64 行。[方法定义](DEFINITION.md) · [算子推导](DERIVATION.md) · [版本与结果](../../research/20261201/methods/README.md)

## 一条视频怎样穿过四步

实线表示当前请求从初噪走向成片的主计算路径，每个去噪步节点包括 40 层、模型输出头和调度器更新。虚线表示一层在相邻两步之间传递的附加状态。图中采用联合主方法的调度。

```mermaid
flowchart TB
    Req["输入条件与初噪：I2V 含起始图像，T2V 使用文本"] --> S0["s=0 · 原生 FFN 与全行自注意力，写入第一组历史"]
    S0 --> S1["s=1 · OUT-ABS 自注意力，随后恢复 FFN"]
    S1 --> S2["s=2 · 原生 FFN 与全行自注意力，写入第二组历史"]
    S2 --> S3["s=3 · 中心化 OUT-D 自注意力，随后恢复 FFN"]
    S3 --> V["最终 latent → VAE 解码 → 视频"]
    S0 -.-> H0["逐层 FFN 锚点、第一段注意力路由"]
    H0 -.-> S1
    S2 -.-> H2["逐层 FFN 锚点、第二段路由与尾部历史"]
    H2 -.-> S3
```

Wan2.2 的两个时间段分别使用高、低噪声专家。Wan2.1 的两个时间段使用同一套模型权重，但 FFN 各有 40 组校准参数，attention 也分别使用前段、后段校准。每层只读本请求中本层刚写入的历史。FFN 命中后解除锚点槽的所有权，下一个时间段可复用同一存储；attention 用 `slots.pop(layer)` 消费该层历史。时间段切换不会把第一段选区传给第二段。可跨视频复用的是模型权重、静态打包和离线校准参数。[FFN 槽的写入、占用与取出](../../research/20261130/partial_int8_joint/evidence/implementation_source/resident.py) · [T2V 的轨迹校验与两段绑定](../../reports/20261201/wan21-fourstep-methods/source/run_wan21_j11.py)

## 单层中有哪些计算被替换

主方法只在图中着色的两个位置选择全量或恢复。上游自注意力的结果会经输出投影、门控和交叉注意力改变下游 FFN 的真实输入。块出口的误差因此受两条恢复路径及其相互作用影响。

```mermaid
flowchart TB
    X["本层输入 X"] --> A["norm1 与时间调制；Q/K/V 投影，Q/K 归一化与 RoPE"]
    A --> Head["自注意力头输出：全行原生，或选区加探针校正"]
    Head --> O["拼头 → self_attn_o 输出投影"]
    O --> R["乘 gate_msa，加回 X，得 R"]
    X --> R
    R --> C["norm3 → 交叉注意力 → cross_attn_o"]
    Text["条件上下文"] --> C
    C --> B["加回 R，得 B"]
    R --> B
    B --> U["norm2 与 FFN 时间调制，得 U"]
    U --> F["FFN 门前响应 Y：全宽原生，或 wide8192 恢复"]
    F --> E["乘 c_gate_msa，加回 B，得下一层输入"]
    B --> E
    classDef changed fill:#f2dfb8,stroke:#87662e,color:#23190e;
    class Head,F changed;
```

在 `WanTransformerInfer` 中，自注意力适配器接收已经投影的 $Q,K,V$，返回拼头前后可等价重排的逐头响应；`self_attn_o` 仍由外层执行。`infer_cross_attn` 先把门控后的自注意力输出加回 $X$ 再调用 `norm3`。`infer_ffn` 把交叉注意力输出加回后执行 `norm2` 和调制，恢复器在此读入 $U$。`post_process` 最后合成块出口。图中每条门控边使用当前时间步的调制量，代码可将乘加和数据类型转换融合。[Wan 块原始实现](../../reports/20261105/g19_evidence/browse/work/g19_original40_anchor10_20261104/gate_source_evidence/transformer_infer.py) · [四步联合分支的逐阶段回放](../../research/20261124/attention_wide8192/results/joint39/analysis_20261126/joint_action/attention_joint_action.py)

### FFN 锚点与命中

令 $a\in\{0,2\}$ 为锚点步，$s=a+1$ 为命中步，$S$ 为本层选中的隐通道集合。图中的 $Q,X$ 分别是 FFN 模态特征和核特征；$B$ 是 FFN 的基准预测。这些符号在本图内使用，与上图的残差状态、自注意力查询各自独立。

```mermaid
flowchart TB
    Hist["锚点历史：输入、门前输出、选中预激活"] --> Ops["输入差、选中通道激活差、离线校准映射"]
    Now["当前 FFN 输入 U"] --> Ops
    Now --> Native["对 P64 运行全宽原生 FFN，得当前观测"]
    Ops --> Panel["探针上的 B、Q、X"]
    Panel --> Solve["以观测减基准为目标，求模态增益与探针核系数"]
    Native --> Solve
    Ops --> Tile["按 8192 行块生成当前 B、Q、X"]
    Solve --> Read["分块读出：基准加模态项与探针核修正"]
    Panel -->|探针核特征| Read
    Tile --> Read
    Read --> Exact["将 P64 位置覆写为原生观测，输出门前响应"]
    Native --> Exact
```

1. **写锚点，$a=0,2$。** 对全体 $N$ 行运行原生 `W1 → GELU(tanh) → W2`，将门前响应 $Y_a$ 送回当前块。在原生中间量仍可用时，为下一步保存输入 $U_a$、输出 $Y_a$、以及 2,560 个选中隐通道的激活前值 $Z_{a,S}$。BF16 单模块及 M00 保存 BF16 输入。J11 及 T2V 三种方法将 $U_a$ 每行按 128 通道分组量化为 INT8，并额外保存 $P$ 上精确 BF16 的输入行。[锚点直写](../../tools/ffnds_fourstep/fourstep_anchor.py) · [输入压缩与探针副本](../../tools/ffnds_fourstep/u0_int8.py)
2. **拟合当前读出，$s=1,3$。** 对当前 $U_s[P]$ 执行完整 FFN，取得本步的 64 行门前响应。用相应锚点行、选中通道割线和离线参数构造基准预测与特征，利用探针残差求解模态增益与核系数。J11 在这次拟合使用精确的历史 $U_a[P]$。[探针系统与求解顺序](../../tools/ffnds_fourstep/fourstep_hit.py)
3. **恢复全场。** 用当前 $U$、对应的逐位置历史及已经求出的系数分块处理所有行，每块最多 8,192 行。输入差、选中通道投影、割线、核特征和最终读出均发生在这条路径上。最后将 64 行当前原生 FFN 响应写回其原坐标。后续门控由块的 `post_process` 执行。[全行分块与覆写](../../tools/ffnds_fourstep/fourstep_hit.py)

### 自注意力锚点与命中

下图展开 M00、J11 和 recal 的命中步。两段共享同一条“当前选区计算＋全键观测”路径，各自构造与该段历史匹配的基准和设计矩阵。

```mermaid
flowchart TB
    Route["本层锚点保存的键块路由"] --> Selected["所有查询在选区内重算注意力，得 Z"]
    Cur["本步 Q、K、V"] --> Selected
    Cur --> Probe["P64 查询对全部当前 K、V 求原生头输出"]
    Selected --> Early["s=1 · OUT-ABS：基准为 Z，设计来自 Z 的当前投影"]
    Selected --> Late["s=3 · OUT-D：运输历史构造基准，设计用当前与锚点的差"]
    Cache["第二段历史：遗漏质量、中心化尾部、锚点设计"] --> Late
    Cur -->|当前 value 均值与尺度| Late
    Early --> Model["该步的全行基准与设计"]
    Late --> Model
    Model -->|取探针行| Fit["用 P64 的原生输出减对应基准，逐头拟合校正"]
    Probe --> Fit
    Fit --> Out["校正全场，以原生观测覆写 P64，再交回输出投影"]
    Model --> Out
    Probe --> Out
```

每层每头的路由先按 128 个连续 token 分块，对当前锚点步的池化 $Q,K$ 打分，每个查询块选 31 个键块。后续命中步复用这些键块的索引，使用**本步** $Q,K,V$ 为全部 $N$ 行计算选区内归一化注意力。同时，64 个探针查询各自对**全部当前键和值**求原生结果。由探针上的原生结果减去该步基准，得到校正全场所用的观测残差，最后在 $P$ 写回原生头输出。FFN 的 64 行原生计算发生在本层后段，使用已经过交叉注意力和调制的 $U_s[P]$。[路由、选择与全键探针](../../research/20261129/d4_recovery_and_conditional_cache/runtime/source/attention_online_structured.py)

| 时间段 | 锚点步写入 | 命中步读取与输出 |
|---|---|---|
| $0\to1$，全部联合方法 | $s=0$ 返回全行原生头输出，按层保存选区路由。 | $s=1$ 计算本步选区输出，生成 OUT-ABS 设计，在 $P$ 拟合选区到全键输出的残差，对全场读出。 |
| $2\to3$，M00、J11、recal | $s=2$ 返回全行原生头输出，同时计算同路由选区响应与遗漏注意力质量 $\rho$。保存路由、$\rho$、31 列选区设计及中心化的 128 通道尾部 $C$。M00 的 $C$ 为 BF16；J11、recal 以每头、每通道、连续 128 个 token 一组量化为 INT8。 | $s=3$ 将选区响应、锚点的 $\rho,C$ 与本步 value 的均值和标准差合成基准，再用两步设计差和 $P$ 拟合剩余误差。J11、recal 在 $P$ 使用解码后的历史。 |
| $2\to3$，T2V compact | $s=2$ 重选路由，计算选区和全键 $P$，以 OUT-ABS 生成本步头输出；保存路由、全行 31 列特征及按 value 尺度归一化的系数。 | $s=3$ 用本步 value 尺度恢复系数；本步 $P$ 确定每头的一个增益和各通道的截距，修正全场。 |
| $2\to3$，T2V pca31 | $s=2$ 返回全行原生头输出；用原生减选区得到真实残差，经 value 标准化，在 512 个均匀采样位置估计每头主方向，保存路由、全行 31 列坐标和基矩阵。 | $s=3$ 用当前 value 尺度构造读出先验，用本步 $P$ 对残差作带先验的岭回归，再分块恢复输出。 |

M00、J11 与 recal 的第二段可按 `route → low_cache → approximate` 查阅。两个 T2V 备选只覆盖 `RecoveredAttention.apply` 的 $s=2,3$。其中 `compact` 在 $s=2$ 仍写入完整 FFN 锚点，该锚点的输入来自本方法当步实际生成的注意力响应。[中心化尾部编码与恢复](../../research/20261129/d4_recovery_and_conditional_cache/runtime/source/attention_mass_centered_low.py) · [INT8 分组与解码](../../research/20261130/partial_int8_joint/runtime/source/d4_codec.py) · [compact](../../reports/20261201/wan21-fourstep-methods/source/compact_attention.py) · [pca31](../../reports/20261201/wan21-fourstep-methods/source/pca_residual_attention.py)

## 从算子计数读到整片成本

下表以一条完整视频为单位。全行原生或恢复各计一次层调用，一次注意力恢复同时计算 64 个全键探针查询。这里按 token 行计数，单行包含 40 个头。

| 方法 | FFN 全行原生 / 恢复 | 自注意力全行原生 / 恢复 | 注意力探针查询行总数 |
|---|---:|---:|---:|
| Dense4 | 160 / 0 | 160 / 0 | 0 |
| FFN 单模块 wide8192 | 80 / 80 | 160 / 0 | 0 |
| I2V M00、I2V J11、T2V recal | 80 / 80 | 80 / 80 | 5,120 |
| T2V compact | 80 / 80 | 40 / 120 | 7,680 |
| T2V pca31 | 80 / 80 | 80 / 80 | 5,120 |

**离线与在线的分界。** 模型、网格、$P$、FFN 的通道和参数、attention 的投影与正则来自绑定的校准包。以 T2V 为例，三个校准来源用于重拟合，attention 面板另有 448 个位置用于评估。生成时全键探针只取 $P$；`pca31` 在 $s=2$ 的 512 行是从本片已经算出的全行原生输出采样，当步逐头估基也计入生成时间。[T2V 校准、源码与运行依赖](../../reports/20261201/wan21-fourstep-methods/source/README.md)

**稳态整片计时。** 每片均要支付路由、写锚、探针、拟合、读历史、后续网络以及解码等成本。I2V J11 的 12 源三轮均值为 33.191 秒，同组 M00 为 32.846 秒；J11 的收益体现在相对 Dense4 的总时间和相对 M00 的峰值显存。T2V 的 `compact` 减少 40 次全行原生注意力，在提示词 258 的同卡计时中每片比 recal 快 4.482 秒；`pca31` 保留 80 次全行原生注意力并增加估基与编码，在另一批同卡计时中每片比 recal 慢 3.683 秒。质量以对应完整视频、逐源指标和适用的 VBench 维度评估。[I2V 同卡计时、质量与显存](../../research/20261130/partial_int8_joint/school_execution/MAIN_COMPARISON_RESULTS.md) · [T2V 两组同卡计时、原片与误差](../../reports/20261201/wan21-fourstep-methods/README.md)

