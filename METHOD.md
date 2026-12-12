# Wan2.2 四步图生视频的两条恢复路径

**BF16 `wide8192`** 只替换 FFN。**J11** 沿用同一套 FFN 恢复算法，同时近似自注意力，并压缩两种跨步缓存。两条路径都利用同一专家连续执行两步的条件。第一步在全部位置计算原生输出，留下逐层历史。第二步根据当前输入预测全场，再用固定的 64 个时空位置测量并校正预测误差。

本文对应 Wan2.2-I2V-A14B 的四步配置。输出为 832 × 464、81 帧，时空网格为 $21\times29\times52$，每层有 $N=31{,}668$ 行、每行 5,120 维。自注意力有 40 个头，每头 128 维。记固定的 64 行为 $P$，即 P64。[配置与探针定义](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/docs/method/DEFINITION.md)

## 一次请求中的计算顺序

步号从 0 开始，每步执行 40 层。每层先做自注意力，再经过输出投影、门控残差和交叉注意力，最后归一化并调制，得到 FFN 的输入。FFN 恢复器输出门控前的响应，后续仍按原模型完成门控与残差相加。

| 步号与专家 | 两条路径的 FFN | BF16 `wide8192` 的自注意力 | J11 的自注意力 |
|---|---|---|---|
| 0 高噪 | 全量计算，写入本层高噪锚点 | 全量 | 全量，记录键块索引 |
| 1 高噪 | 读取第 0 步锚点，用 P64 校正 | 全量 | 沿用索引，用 OUT-ABS 校正当前选区输出 |
| 2 低噪 | 全量计算，写入本层低噪锚点 | 全量 | 全量，重选键块，记录选区外的贡献及选区特征 |
| 3 低噪 | 读取第 2 步锚点，用 P64 校正 | 全量 | 沿用第 2 步索引，用中心化 OUT-D 恢复并校正 |

每条视频都有 80 次全量 FFN 和 80 次 FFN 恢复。J11 另有 80 次全量自注意力和 80 次自注意力恢复。每次恢复均单独计算当前的 64 行原生响应。切换专家即重新建锚，新请求从空历史开始。可复用的是权重、离线校准参数和固定位置。[四步计算图与逐层注释](docs/method/COMPUTATION_GRAPH.md#schedule)

## FFN 怎样用少量通道恢复全场

[图 02 的 F1–F6](docs/method/COMPUTATION_GRAPH.md#ffn) 标出锚点、折叠矩阵、探针目标和写回的依赖关系。

**分离线性变化与非线性变化。** 记锚点步与恢复步为 $(a,s)=(0,1)$ 或 $(2,3)$。以行为单位，原生 FFN 计算

$$
Z_t=U_t W_1+b_1,\qquad H_t=\operatorname{GELU}_{\tanh}(Z_t),\qquad Y_t=H_t W_2+b_2 .
$$

取 $\Delta U=U_s-U_a$，其他增量同理。校准时按专家和层估计每个隐藏通道的斜率 $\beta$，优先保留线性近似后仍对门控输出贡献较大的 2,560 个通道，记为 $S$。将其余通道的线性响应合并为固定矩阵 $A_0$。锚点保存 $U_a,Y_a,Z_{a,S}$，恢复时只在 $S$ 上重算全场激活差。

$$
A_0=W_{1,:\bar S}\operatorname{diag}(\beta_{\bar S})W_{2,\bar S:},
\qquad B=Y_a+\Delta U A_0+\Delta H_S W_{2,S:}.
$$

若使用精确锚点并忽略舍入，令 $E=\Delta H-\Delta Z\operatorname{diag}(\beta)$，则 $Y_s-B=E_{\bar S}W_{2,\bar S:}$。因此，后续校正要估计的是未选通道偏离线性响应的部分。实际部署还会引入有限精度误差。[差分推导与校准目标](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/docs/method/DERIVATION.md)

**用当前观测估计剩余误差。** 对当前 $U_s[P]$ 运行全部 13,824 个隐藏通道，目标为 $T=Y_s[P]-B_P$。离线拟合的矩阵 $L,J,V$ 给出 16 个共享输出方向及对应特征 $Q=\Delta H_S L-\Delta U J$。另用单独校准的斜率与尺度，将选中通道的非线性余量标准化为 $X$，得到位置 $i$ 与探针的相似度 $K_{iP}=X_i X_P^\top/2560$。

同帧最近邻探针之间的差分也参与拟合。令 $D$ 为去重后的邻边关联矩阵，$m$ 为边数，$M=I+(64/m)D^\top D$，无边时取 $M=I$。记 $H=K_{PP}+M^{-1}$ 和 $R(g)=T-Q_P\operatorname{diag}(g)V$，当前层由下式求解增益 $g$ 和核系数 $C$。

$$
g_*=\arg\min_g\operatorname{tr}\!\left(R(g)^\top H^{-1}R(g)\right),
\qquad C=H^{-1}R(g_*).
$$

$$
\widehat Y_i=B_i+Q_i\operatorname{diag}(g_*)V+\tfrac12 K_{iP}C,
\qquad \widehat Y[P]\gets Y_s[P].
$$

只有核校正项乘以 $1/2$。求解后每批最多处理 **8,192 行 token**，这就是 `wide8192` 名称中的数字。末批只处理余行，最后以当前原生结果覆写 P64。[探针图](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/research/20261130/partial_int8_joint/evidence/implementation_source/native_joint.py) · [在线求解与分块写回](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/tools/ffnds_fourstep/fourstep_hit.py)

## J11 怎样恢复自注意力

[图 03 的 A1–A7](docs/method/COMPUTATION_GRAPH.md#attention) 分开标出本步输入、跨步历史和仅用于诊断的真值替换。

每层每头按展平顺序将查询和键各分为 128 行一块。在建锚步，以块平均查询与块平均键的点积排序，每个查询块选 31 个键块。恢复时只沿用这些索引，使用**当前步**的查询、键和值在选区内重新归一化。记选区输出为 $Z_t$，全键输出为 $O_t$。以下符号只用于自注意力。

**高噪段。** 第 1 步以 $B_1=Z_1$ 为基础预测，将选区输出投影至 31 维并加上常数列，得到 $X_1=[\mathbf 1,\Phi_{\rm abs}(Z_1)]$。OUT-ABS 从探针上估计当前全键与选区输出之差。[路由与高噪读出](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/research/20261129/d4_recovery_and_conditional_cache/runtime/source/attention_online_structured.py)

**低噪段。** 第 2 步有全键结果，可以测出每个查询落在选区外的注意力概率质量 $\rho_2$。记 $\mu_t,\sigma_t$ 为当前头各 value 通道沿 token 轴的均值与总体标准差。将选区外的贡献中心化并按通道标准化，得到

$$
C_2=\left[O_2-(1-\rho_2)Z_2-\rho_2\mu_2\right]\odot\sigma_2^\dagger .
$$

标准差大于 $10^{-12}$ 时取其倒数，否则尺度和逆尺度都置零。第 3 步使用解码后的 $\bar C_2$，换入当前 value 的均值和尺度。OUT-D 用两步选区特征之差解释剩余误差。

$$
B_3=(1-\rho_2)Z_3+\rho_2\mu_3+\bar C_2\odot\sigma_3,\qquad
X_3=[\mathbf1,\Phi_\Delta(Z_3)-\Phi_\Delta(Z_2)] .
$$

**两段都在当前步拟合。** 只对 $P$ 中的查询计算全键输出。用阶段校准的投影、尺度 $r$ 与正则系数 $\lambda$，逐层逐头求解 32 列设计矩阵对应的岭回归，再覆写当前探针。

$$
(X_{s,P}^\top X_{s,P}+64\lambda I)W=X_{s,P}^\top(O_s[P]-B_s[P])/r,
\qquad \widehat O_s=B_s+rX_s W,\quad \widehat O_s[P]\gets O_s[P].
$$

[中心化历史与低噪读出](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/research/20261129/d4_recovery_and_conditional_cache/runtime/source/attention_mass_centered_low.py)

## J11 压缩哪些历史

| 历史 | J11 存储方式 | 探针拟合时的读取 |
|---|---|---|
| FFN 输入 $U_a$ | 每行连续 128 通道一组，INT8 编码、BF16 尺度 | 单独保留 $U_a[P]$ 的 BF16 副本 |
| FFN 输出 $Y_a$ 与选中预激活 $Z_{a,S}$ | 与独立 `wide8192` 相同，保留 BF16 | 直接读取 |
| 低噪自注意力 $C_2$ | 每头、每通道沿连续 128 个 token 分组，INT8 编码、FP32 尺度 | 与其他位置共用解码结果 |

独立 `wide8192` 的 $U_a$ 也保留 BF16。J11 的 INT8 只用于表中的两种历史，模型权重和原生矩阵乘法保留原精度。两种压缩沿不同维度分组，不能共用缩放轴。[FFN 输入编码](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/research/20261130/partial_int8_joint/runtime/source/u0_int8.py) · [注意力历史编码](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/research/20261130/partial_int8_joint/runtime/source/d4_codec.py)

## 如何解释成片结果

[图 04 的 E1–E7](docs/method/COMPUTATION_GRAPH.md#evidence) 分别比较两个模块的单独影响、联合影响和存储精度的影响。

P64 覆写保证这 64 行与**当前算子在相同输入上**的原生计算一致。上游自注意力已经改变下游 FFN 的输入，误差还会随层和去噪步传播。因此，单层拟合误差不能替代[同源成片质量、整片计时和显存对照](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/research/20261130/partial_int8_joint/school_execution/MAIN_COMPARISON_RESULTS.md)。Wan2.1 文生视频使用另一套网格和单个专家，迁移时要重映射探针并[分段重新校准](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/reports/20261201/wan21-fourstep-methods/receipts/recal/RECALIBRATION.json)，这里的参数和性能结论仅适用于所述 Wan2.2 配置。
