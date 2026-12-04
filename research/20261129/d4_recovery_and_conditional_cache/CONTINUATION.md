# 四步续推：闭式恢复强度、条件码字与实际接入

日期：2026-11-29。延续提交：`541ce42a51202d532dd960348d8339cda8d45819`；原始成片证据提交：`d415e5ac091d982a891c116f004be64c597f72ad`。写回时同步保留并衔接了并行提交 `af824e1d10efc32d765db52c91cf0f3c95892223` 的[连续恢复、端点几何与条件缓存边界](../d4_joint_readout_continuation/README.md)。两处闭式 eta 是同一构造的独立参考，不登记为两种方法。本轮重跑 CPU 复算并继续形成可执行表示；没有新增 Wan/GPU/视频运行。

## 1. 这一轮已经得到什么

四步已经完成与前述四十步相对应的逐源证据核对、真实时间因果图、恢复算子、缓存张量几何和资源核算。全部材料在[原分析](README.md)，并非只留下了过程性说明。本轮在此基础上继续完成三项推进：

1. **把两源正则候选简化成闭式恢复强度。**沿用原正则化与同一组 P64，在原有残差恢复之外，只选择压缩缺陷的校正强度；无需 beta 网格，也不增加全 token 读出或原生探针查询。
2. **明确了真实接入必须保留的两份 P 值。**原 decoder 的 sidecar 分支会覆盖解码 P；新方法要分别读取实际解码值和精确锚点值，才有可估计的压缩缺陷。
3. **将条件解码推进到码字自身的创新表示。**上一版的实际码字是 `BF16(CU)`，条件作用来自另外的 `AM`；利用等价表示自由度，可以让待量化码字直接存储 A 无法预测的分量。两种写法的实数解码相同，量化后的行为及构建成本不同。

当前可用于闭环推理的实测优先级仍由 **全 128 维 INT8** 支撑。闭式恢复强度是最直接的下一候选；条件 rank32 的决定性证据仍是实际 A/C 联合统计。新增构造的状态是数学与 CPU 验证完成，真实模型效果待测。

## 2. 新结论来自哪几组真实比较

### 2.1 两个因素具有清楚的区别

比较对象为同一冻结四步方法；五来源等权，seed 42。C64 指 64 维投影编码，INT8 指全 128 维坐标量化。精确 P 底座（sidecar）和解码 P 底座（decoded）使用相同当前原生 P 教师，只改变恢复拟合读到的底座。

| 缓存 / 拟合底座 | 最终 latent 相对 L2 | RGB RMSE | 帧间差分 MAE |
|---|---:|---:|---:|
| C64 / 精确 P | 2.541161% | 0.019801 | 0.012313 |
| C64 / 解码 P | 2.354217% | 0.019526 | 0.012213 |
| INT8 / 精确 P | 0.752046% | 0.016741 | 0.011226 |
| INT8 / 解码 P | 0.732097% | 0.016793 | 0.011246 |

相同 P 策略下，INT8 对 C64 的 latent 相对 L2 降幅为 70.405% / 68.903%，三种末端误差均在 5/5 源下降。相同 C64 码字下，decoded 的三种末端误差也在 5/5 源下降，其中 latent 均值下降 7.357%。INT8 的 decoded 边际效应则较小：latent 3/5 改善，RGB 均值增加 0.312%，帧间差分 MAE 均值增加 0.181%。

因此，真实数据给出的推进方向是：先保留全通道信息，再让恢复器依据当前观测决定补偿量。INT8 的混合结果为连续强度选择提供了具体动机。7.357% 是完整最后一步的闭环末端效应，不是某层局部恢复率；约 70% 的量是相对 L2 降幅，不是 MSE 或质量分数增幅。

逐源 latent 数据如下，其他指标见[逐源 CSV](statistics/diagnostic_cells.csv)。

| 来源 | C64 精确 P | C64 解码 P | INT8 精确 P | INT8 解码 P |
|---|---:|---:|---:|---:|
| vbi_0632 | 2.364328% | 2.097537% | 0.559933% | 0.604631% |
| vbi_0016 | 2.456114% | 2.214272% | 0.645522% | 0.636607% |
| vbi_1095 | 3.045288% | 2.880442% | 0.840724% | 0.724223% |
| vbi_0440 | 2.836035% | 2.662311% | 0.902502% | 0.848611% |
| vbi_0616 | 2.004041% | 1.916525% | 0.811548% | 0.846411% |

### 2.2 输出保真、质量和成本分别落到自己的证据上

四候选的 175 个 VBench 分数完整且通过原数值门。INT8 对冻结参考更接近，同时背景一致性相对 C64 的均值较低：精确 P 比较下降 0.637085 pp，解码 P 比较下降 0.314087 pp。vbi_0440 的 INT8 decoded 比 sidecar 的 latent/RGB 更接近参考，美学却下降 1.400352 pp。原视频盲审仍记录为 `HOLD_REVIEW`。[全部维度与单源分析](statistics/FINDINGS.md)

按 N=31668、40 heads、128 channels、40 low 层计，C64 与 INT8 主码均为每 token/head 128 字节；包含 A31、rho、basis/scales 后，所列 low 状态分别为 9.179080 / 9.343874 GiB，相差 0.164795 GiB。精确 C_P sidecar 另占 25 MiB。当前 INT8 比较成立于近似相同状态容量，而非通过保留明显更多缓存取得。[资源账本](runtime/RUNTIME_RECOMPUTED.json)

本轮原始摘要提供视频、解码 RGB 和最终 latent 的 SHA256，没有提供可直接访问的 MP4 URL；本次未重新读取原片或代替用户审片。视频身份可沿[运行记录](statistics/source/D4_GENERATION_VERIFIED.json)查回四个作业 213284、213226、213278、213225。正式 attention codec 时延和峰值尚未上传；11 月 23 日旧 FFN INT8 的速度不移用于这轮 attention C 编码。

## 3. 四步的时间因果结构为何适合这次分析

四步为 HHLL。新 codec 在 step 2 的 low 锚点保存阶段建立，step 2 输出仍来自原生计算。已完成 runner 强制核对 initial、前三个 flow 和 latent 的 hash 与冻结参考相同；本轮摘要没有展开这些完整轨迹数组，身份依据是运行完成记录与实际强制断言。

由此得到明确的干预窗口：**最后一次 low denoiser 的 40 层，以及随后 scheduler 与 VAE**。第 0 层入口相同；早层误差进入后层后，后续 K/V、X、尺度和当前教师会改变。400 对同 codec 锚点码字相同，固定的是历史信息，不是整条最后一步轨迹上的所有当前量。

```mermaid
flowchart TD
  A["step 2：原生 low 锚点"] --> H["缓存 A31、rho、编码 C、精确 C_P"]
  I["step 3：当前输入"] --> V["selected S、mu、sigma、Phi、原生 Y_P"]
  H --> B["实际解码底座 Q + C_hat D"]
  V --> B
  H --> X["X32 与两类探针残差"]
  V --> X
  B --> X
  X --> G["联合拟合并选择恢复强度"]
  B --> O["一次全行恢复；最终覆写 P"]
  G --> O
  O --> T["Wo、门控、FFN 与后续层"]
  T --> Z["最后 scheduler 更新与 VAE"]
```

固定一个层、head 与共同当前输入，行轴 n 为 N 个 token，d=128 为通道，k=32 为恢复特征，P 抽取 64 行。原缓存 A 为 N×31、C 为 N×128、rho 为 N×1；当前量为 selected S、V 的均值 mu/标准差 D、Phi 与原生 Y_P。记

\[
Q=(1-\rho)S+\rho\mu,\quad X=[1,\Phi-A],\quad
K_\alpha=X(X_P^TX_P+\alpha I)^{-1}X_P^T,\quad \alpha=6.4.
\]

令 E=(C_hat−C)D，M_P=I−PᵀP。固定当前 X/D/Y_P、暂不施加最终输出舍入时，原两端点对冻结未压缩读出的扰动分别为

\[
\Delta O_{\rm sidecar}=M_PE,\qquad
\Delta O_{\rm decoded}=M_P(I-K_\alpha P)E.
\]

这里直接显露出两个不同能力：码字决定产生什么 E，恢复器决定当前观测能从 E 中移除什么。alpha>0 时 K_alpha P 保留 ridge 收缩，不是精确投影。条件压缩和恢复选择因而需要同时观察真实 reader 后的误差。

## 4. 新恢复器：沿用原分解，闭式选择 codec 校正强度

### 4.1 固定实际解码底座，只改变缺陷的恢复量

保存精确 BF16 C_P，令 gamma 为原 `scale_r`，形成

\[
r_P=(Y_P-Q_P-C_PD)/\gamma,\qquad
q_P=(C_P-C_{{\rm hat},P})D/\gamma.
\]

r 是原方法底座残差，包含跨步变化及原算法误差；q 是本次追加 codec 在当前尺度下的已知探针缺陷。二者允许相关和相消。用同一个原 ridge 系统得到

\[
G=X_P^TX_P+\alpha I,\qquad
G[\Gamma_r,\Gamma_q]=X_P^T[r_P,q_P].
\]

新的读出是

\[
\boxed{O_\eta=Q+C_{\rm hat}D+\gamma X(\Gamma_r+\eta\Gamma_q),\quad 0\leq\eta\leq1.}
\]

最后按原规则覆写 P。eta=0、1 分别给出 sidecar、decoded 的实数非 P 输出；中间值只改变对压缩缺陷的校正幅度。相应扰动为 M_P(I−eta K_alpha P)E。每层每 head 只选择一个标量，系数在 32×128 空间合并，全 token 仍只有一次恢复收缩。

### 4.2 从联合留一误差得到闭式解

令 H=X_P G^−1 X_Pᵀ，h_i=H_ii。保持特征、target 构造及 alpha 固定，删除第 i 个 probe 的标签贡献后，有

\[
e_{r,i}=\frac{r_i-(Hr)_i}{1-h_i},\qquad
a_i=\frac{(Hq)_i-h_iq_i}{1-h_i}.
\]

e_r 是原残差的留一预测误差，a 是 codec 缺陷的留一预测。实际解码底座不随 eta 改变，所以总误差为

\[
e_i(\eta)=e_{r,i}+q_i-\eta a_i.
\]

记 b=e_r+q，则

\[
\mathrm{PRESS}(\eta)=\|b-\eta a\|_F^2
=\|b\|_F^2-2\eta\langle a,b\rangle_F+\eta^2\|a\|_F^2.
\]

因此

\[
\boxed{\eta_* = \operatorname{clip}_{[0,1]}\!\left(\frac{\langle a,b\rangle_F}{\|a\|_F^2}\right).}
\]

当 a=0 时，目标不随 eta 变化，两份参考统一采用 eta=1 的 decoded 端点平局规则。P 的留一预测方向为零不意味着所有非 P 的完整拟合输出都相同，因此平局规则也属于方法定义。闭式值满足当前目标的

\[
\mathrm{PRESS}(\eta_*)\leq\min\{\mathrm{PRESS}(0),\mathrm{PRESS}(1)\}.
\]

这里保留了 r/q 的交叉项。例如 r=−q 时，选回 eta=1，可保持原有相消。留出位置不执行 native 最终覆写；63 行重拟合仍使用 alpha=6.4。把公式写成 `LOO(r)+eta*LOO(q)` 会同时缩放底座缺陷，因而不对应本方法。

同一批 P 的留一残差参与 eta 选择，所选最小 PRESS 是优化目标的值，不是调参后泛化误差的无偏估计。P/H 的不同覆盖、真实尾部和最终 BF16 舍入由后续相同输入回放评估；无须为这个数学构造先增加完整成片筛选网格。

### 4.3 与上一版 beta 路线的关系

两者是不同的一维算子族。Gram 特征值为 lambda_j 时，codec 系数的谱因子分别为 eta/(lambda_j+alpha) 与 1/(lambda_j+beta)。多特征值下，一般不存在一个 beta 复现任意 eta，也不存在一个 eta 复现任意 beta。默认 eta∈[0,1] 明确覆盖两个已测端点之间的插值；beta=0 在可辨识结构缺陷上具有原先的完全恢复条件，该性质不能自动移给 eta 首版。

旧 beta 网格也能共用一次特征分解。新构造减少的是候选搜索与逐候选风险计算，并可沿用原 Cholesky 路径；不是从多次大矩阵分解减少到一次。它仍新增一个小 RHS、leverage 和联合内积的运算，速度要按实际推理实现计量。

### 4.4 已完成的实现证据

[参考代码](recovery_strength/joint_strength.py)返回 eta、端点/所选 PRESS、二次多项式、两路系数和联合系数；[独立核验](recovery_strength/verify_joint_strength.py)通过逐个删除 64 个 probe 后重新求解验证解析公式，最大恒等式差为 5.7732e−15。已覆盖 r=−q、q=0、不可由其他行预测的 q、秩亏设计、零 sigma 和最终 native P 覆写。

一个明示合成例得到 eta=0.796143，目标由两个端点的 0.969293 / 0.177260 降到 0.121687。它只用于验证确有内部最优点和实现正确；真实 Wan 的 eta 分布及收益尚未测量。[CPU 证书](recovery_strength/CERTIFICATES.json)

## 5. 真正接入时，两种 P 覆写必须分清

并行提交已有可选 [Torch 适配器](../d4_joint_readout_continuation/codec_gain_runtime.py)，通过复用原码字并暂移 sidecar 字段取得 raw decode；其操作与下述显式 `restore_probes=False` 合同一致。适配器已通过语法检查，当前环境没有 PyTorch，Torch/GPU 数值验收仍需执行。它直接从两种实际 FP32 底座计算 target，再混合两端系数，保留端点的求解顺序；本包 NumPy 代码用物理 q 给出独立实数参考。

归档 `EncodedHistory.decode()` 在 sidecar 存在时，将精确 C_P 覆写进解码结果。这准确实现旧 sidecar 策略；若新方法直接使用该结果计算 q，得到的 q 会恒为零。所需最小区别是：

```python
history = encode(c, probes, sidecar=True, basis=basis)
decoded_c = history.decode(probes, restore_probes=False)
decoded_c_p = decoded_c.index_select(1, probes)
exact_c_p = history.probe_history
# 后续用 exact_c_p 与 decoded_c_p 构造 r/q；最终输出仍覆写 native Y_P。
```

这段是明确的接口合同，冻结源码未被改写。当前 runner 仅在 `decode_base` 注入 codec，新恢复还需接入 `MassCenteredLow.approximate()` 的 OUT-D 求解部分。缓存为 head×token×channel，输出转置后为 token×head×channel；两处 P 写回使用不同轴。

[CPU 接口实现](runtime_extension/codec_probe_contract.py)同时支持 raw 全行和按原 token ID 的 P gather。合成例中，旧覆写后 q 非零元素为 0，分开读取后为 1173；错误地把 gathered P 当作新的 INT8 token 组会改变 760 个元素。它验证必须保留的接口语义，没有运行 PyTorch/CUDA。[完整接入说明](runtime_extension/INTEGRATION.md)

先读取 P、求解小系数，再按 tile 重建 C，有机会避免完整 309.26 MiB/层的临时 C。这个实现路径须保留 INT8 原组号、FP32 scale、BF16 重建和最终输出 cast。新 solver 的 RHS 拆分与加法顺序也可能改变 FP32 舍入；实数端点等价不等于现有 GPU 输出逐位等价。

## 6. 条件缓存的进一步推进：解码等价不意味着量化等价

上一版首个可执行合同是 Z=BF16(CU_b)，再拟合 M=A^+(C−ZU_bᵀ)，重建 BF16(ZU_bᵀ+AM)。这确实复用 A 并拟合实际码字缺陷，但 Z 自身还包含 A 可以预测的部分。表述为“条件解码”最准确；码字直接保存创新需要再做一步变换。

对任意 T∈R^(31×r)，实数解码具有恒等式

\[
ZU^T+AM=(Z-AT)U^T+A(M+TU^T).
\]

理想正交 U 下，若原 Z=CU、M=A^+C(I−UUᵀ)，取 T=A^+CU，则新的等价表示为

\[
\boxed{Z_{\rm innovation}=(I-AA^+)CU,\qquad M_{\rm innovation}=A^+C.}
\]

这时码字才直接保存 A 无法解释的投影信息。量化应在新 Z 上进行；实际码字 Q(Z_innovation) 出现舍入误差后，仍可重新拟合 M=A^+(C−Q(Z_innovation)U_bᵀ)，得到与旧首版一致的“拟合真实码字缺陷”语义。真实 A 相关性可能减少码字幅度和量化误差；正交残差化只保证整体 Frobenius 范数不增，不保证每个量化组的最大值都缩小。[等价表示与 CPU 构造](conditional_gauge/GAUGE.md)

这一步要求先得到预测器，再形成创新码字，增加构建顺序依赖与 A·T 收缩。四步 low 锚点只用一次，所以不能把额外构建当作可忽略的摊销。它作为候选 B 的有限精度深化保存，不新增独立的大规模成片族。

条件 r32 的状态容量仍约 6.170428 GiB（包括原 A31/rho、Z32、FP32 M、静态 U）；相对当前 INT8 decoded 的 9.343874 GiB 减少约 33.963%。这是逻辑字段容量，不是整模型峰值。若同时使用新恢复器，还要加精确 C_P 的 25 MiB。

另有一个有用的结构界：最终 BF16 cast 前，rank(ZUᵀ+AM)≤r+rank(A)≤63。条件表示节省了存储可预测分量的逐 token 码字，却仍有这个前 cast 的秩约束。它可以与冻结的 C64 基竞争，因为 A 和 M 随锚点变化；它不会在数学上普遍优于任意自适应 rank64 的最优裸重建。BF16 逐元素舍入可能提高数值矩阵的代数秩，但不会凭空增加码字中独立可辨识的信息。

## 7. 新颖性与最有区分力的下一证据

SparsePR 的原方法已经用当前原生 probe 拟合稀疏注意力残差；ERQ 已将量化误差的减少写成 ridge 问题；Breiman 的 stacked regressions 已用交叉验证预测选择线性组合系数。单独的回归、残差补偿、交叉验证混合均有明确前例。[原始来源及范围](NOVELTY.md)

本项目当前具体的方法命题是：**利用跨步历史精确 P 和实际码字的差，单独识别存储缺陷；在保留当前原生 P 数量与全行读出次数的条件下，用原底座残差和存储缺陷的联合风险决定校正量。**条件缓存则通过复用已有 A31，改变有限字节应该保存的信息。两条命题的作用位置、信息时点与资源分母已明确，论文级贡献仍由真实收益与同条件近邻比较决定。

继续时先提取已有最终 latent 的内积，再取得两份有区分力的新观测。并行更新已提供 [endpoint_gram.py](../d4_joint_readout_continuation/endpoint_gram.py)，本轮也重跑了它的合成与文件读取核验。

四臂误差记为 e_CS、e_CD、e_IS、e_ID。已有范数差分的交互，不自动意味着向量交互 J=e_ID−e_IS−e_CD+e_CS 非零；例如四向量分别为 (1,0)、(0,0)、(1,1)、(0,1) 时，J=0，但范数交互为 2−sqrt(2)。因此“decoded 在 C64 上降低更多距离”还可进一步分解为校正方向、校正幅度与原误差的相对关系。

每源保存归一化 4×4 Gram，G_ab=〈e_a,e_b〉/||z_ref||²，只需 10 个独立实数。四个对角对应已有距离，六个交叉内积提供新的方向信息。对 c=e_decoded−e_sidecar，平方距离收益严格为 −2〈e_sidecar,c〉−||c||²。该分析读取已生成的 endpoint，无新模型调用；实际 latent 文件未在当前工作区，真实 Gram 尚未计算。

| 问题 | 复用资产与最小新增观测 | 能区分的解释 |
|---|---|---|
| 已有距离交互来自什么方向关系？ | 读取五源已有 final.safetensors，按原生成回执核对候选哈希；每源 4×4 归一化 Gram。 | 相同校正作用于不同原误差，还是两种 codec 的校正向量本身不同。仍是闭环末端几何。 |
| 自适应 eta 是否改善当前恢复？ | 同源同输入、同码字、同 Y_P 的 P64/H448；沿用审计层 0/13/26/39；同时算 eta=0、1、闭式 eta 与上一版 beta。H 标签不参与选 eta。需要时串行真实块尾回放。 | P 内选择是否迁移到 H；收益来自补偿量还是 beta 的谱形状；后续模块怎样改变排序。 |
| A31 是否值得用于条件码字？ | 三 CAL 来源按 source/layer/head 保存 AᵀA/AᵀC，新增约 180.505 MiB FP64；既有 CᵀC 复用。实际码字拟合阶段在线累积 AᵀZ。 | 条件谱是否明显收缩；先创新再量化是否改善实际码字；是否抵偿单次 low hit 的新增构建成本。 |

机制面板的精确 C 只保留四个审计层共 20 MiB，全部 40 层为 200 MiB，均无须保存完整逐层 C。额外 H teacher 属于机制分析，不计入生产算法的 64 个原生 P，也不混入正式推理计时。

四步的精确共同前缀有利于识别最后一步的表示/恢复效果；四十步还包含多次缓存命中、更新和误差反馈。新读出可在每次 hit 使用，但它的当前 X、D、P teacher 和 anchor 身份必须随时间重新建立，四步结果不提供四十步的缓存复用次数或时延收益。

## 8. 复算与已完成范围

在仓库根目录运行：

```sh
OPENBLAS_NUM_THREADS=1 python research/20261129/d4_recovery_and_conditional_cache/run_cpu.py
```

只需 Python 与 NumPy。它复算原始 175 分数、末端诊断、资源账本、两源恢复、条件解码，并新增闭式强度、raw P 接口和等价码字核验。所有原始源快照按原字节保留；代码输出区分既有模型证据与 CPU 合成证据。`MANIFEST.json` 记录本包文件身份。

本轮完成的是四步已有结果的可复算确认，以及能够继续接入的具体新表示和恢复器。尚待取得的是相同输入 H/块尾、真实条件统计和新候选成片/时延，下一执行器可直接从上表继续。
