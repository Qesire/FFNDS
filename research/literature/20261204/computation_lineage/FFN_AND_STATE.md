# 从 FFN 写入、观测与历史状态延展研究谱系

日期：2026-12-04。固定仓库版本：`Qesire/FFNDS@7e683d999e0f03328e310d1b02a70a02d0069b98`。

本分册覆盖 FFN、量化、探针恢复及跨步缓存。事实以原论文、已固定的作者代码审计和当前实现定义分别注明；相互关系中的代数结论标为 **推导**，迁移设想标为 **待验证**。这里没有新增模型运行。机器可读对应物为 `ffn_state_lineage.json`。

## 1. 在当前计算图上确定对象

当前主图的 FFN 接口是 **当步 norm2 与时间调制之后的输入 U → W1 → tanh-GELU → W2 → 门前输出 Y → 当步 gate → residual**。自注意力、输出投影、第一次门控和交叉注意力都在它之前，因而注意力近似会改变 FFN 真正收到的 U。I2V 的前后两段使用不同专家；T2V 两段共用权重，但校准参数分段。现有 J11 / M00 / recal 每段都在自己的第一步重建 FFN 锚点。[R1–R3]

| 细粒度节点 | 已有图锚 | 此处可获得的量 | 不能提前当作已知的量 |
|---|---|---|---|
| `F_INPUT` | G18、D01 | 当前归一化并调制的 U，当前 gate，离线参数 | 当前全宽 Z、H、Y |
| `F_UP` | F04 | 已执行的 W1 列对应 Z | 未执行列的 Z |
| `F_ACT` | F06 | 已执行列的 GELU 值、选中列的跨步真实激活差 | 未选列的当步非线性余量 |
| `F_DOWN` | F09 | 选中列经 W2 的有符号输出写入 | 以激活幅值替代完整有符号输出的重要性结论 |
| `F_BASE` | 新增覆盖节点；连接 P14 | 锚点、折叠线性响应、选中非线性响应组成的基底 | 当前遗漏项真值 |
| `F_PROBE` | 新增覆盖节点；连接 P20 | 当步 P64 的原生全宽 FFN 响应 | 其余位置的原生输出 |
| `F_READOUT` | P20、P14 | 当前模态增益、核系数及逐块读出 | 每个未观测位置一定改善的保证 |
| `F_GATE` / `F_RESIDUAL` | G20、F13 | 当前门控后的实际写入与后续状态 | 门前误差排序必然等于成片质量排序 |
| `S_ANCHOR` / `S_HIT` | G02、T03–T09 | 同请求、同层、同专家或时间角色的历史 | 跨专家、跨视频、跨路由的可互换缓存 |
| `Q_HISTORY` | 新增覆盖节点 | J11 历史编码及解码值 | 低位模型 GEMM 已替换的证据 |
| `Q_ACTIVATION` | F02、F03、F08R、F08；**旧量化分支** | 旧 HiF4 profile 的量化码和共享尺度 | 当前 BF16 / J11 主图天然具有该 Q1/Q2 路径 |

`wide8192` 的 8192 是一次分块的**行数**；当前选中隐藏通道为 2560，原生探针为 64 行，模态为 16 个。它们分别控制执行分块、重算支撑、观测量和输出表示，不能相互替换。[R1–R3]

## 2. 谱系应连“利用什么特性 → 何时观测 → 改哪条计算边”

以下关联表示机制联系或竞争解释；除明确标注的原文比较外，不据此推断作者的思想传承。

### 2.1 省去通道之前，究竟知道什么

| 方法 | 所利用的特性及实际特征 | 特征形成时点 | 干预及实际省去的计算 | 校准 / 训练与边界 |
|---|---|---|---|---|
| **Wanda，L05** | 线性层输入列范数与权重幅值共同衡量单个权重影响：$s_{ij}=|W_{ij}|\|X_j\|_2$ | 离线校准前向，按输出行比较 | 固定权重稀疏；N:M 版本可对应稀疏核 | 无重训；不是当步 hidden selector。逐权重稀疏只有进入合适 kernel 才变成跳算。[P2] |
| **FLAP，L04** | 低波动通道可被校准均值替代；方差乘对应 W 列的平方范数 | 离线校准，选择前 | 删除完整结构；遗漏均值经 W 形成静态输出 bias | 无重训。其补偿针对跨样本稳定均值；当前 FFNDS 针对同函数有限变化，基底与观测都随请求变化。[P1] |
| **SliceGPT，L06** | 正交坐标重排与归一化相容，在新残差坐标中截断低能量方向 | 离线归一化处理、PCA、权重变换 | 缩小稠密矩阵及残差宽度，支付坐标变换 | 方阵旋转的等价性与矩形删除的近似性需分开；Wan 的 norm、调制、gate 与其他消费者必须一起变换。[R5] |
| **Prox，L69** | 付费低位代理估计当前 SwiGLU 中间通道显著性 | 当前输入到达后，额外两次代理投影之后 | 原精度只重算选中 up/gate/down 通道 | 免重训，有阈值校准；代理成本在选择之前发生，单 token GEMV 结果不能直接替代视频大 M GEMM。[R6] |
| **Deja Vu，L95** | 较早层状态可以预测后层 contextual sparsity | 目标层输入之前的 lookahead | 预测神经元 / 头并以专用 sparse 路径执行；预测可与前序算子重叠 | 训练小预测器、基模型不变。若改用同层 post-norm U，就失去该 lookahead 时点；大 M 资源竞争另需测量。[R7] |
| **Spark Transformer，L70** | 共同训练的低维预测支路承担先选支撑的任务 | 低维投影已计算、其余投影尚未执行 | 仅计算 selected channels 的后续投影 | 改架构并预训练；统计 Top-k 的高斯假设约束活跃数，不保证冻结 Wan 的有符号函数误差。[R6] |
| **RT-Lynx，L08** | 当前 GEMM 输入每四个值中取两个，并恢复输入范数；完整方法另有 rank64 残差 | 对应 GEMM 输入已形成时 | 稀疏 GEMM；完整方法增加残差计算 | 完整方案需要训练残差；无 LoRA 的 SA-NC 是独立消融。GELU 后选择只能省 W2 部分，W1 的选择需在 W1 输入形成。[R8] |
| **当前 FFNDS** | 校准斜率解释通道线性增量；当前选中非线性余量可解释遗漏输出；P64 观察剩余偏差 | 支撑与斜率离线；ΔH_S 在当前选中 W1/GELU 后；标签在 P64 全宽计算后 | 全行只重算选中 2560 列，遗漏线性响应折叠为 A0，并支付当前探针与读出 | 原模型冻结，离线回归与每次在线拟合都有成本；当前方法身份见下一节。[R1–R3] |

### 2.2 表示精度、物理布局与函数近似是三条不同的边

| 方法 | 可用信息与作用点 | 真实计算改变 | 与当前图相连时的边界 |
|---|---|---|---|
| **HiFloat4，L96** | 读入当前组并完成幅值归约之后生成共享 scale / metadata / signed code | 分层低位表示和相应点积 | 幅值 metadata 对符号翻转不敏感，必须有明确消费者；这属于旧 HiF4 分支，J11 当前压缩的是历史。[R7] |
| **SharQ，L74** | 当前输入的在线 outlier 支撑及量化误差 | sparse FP4 backbone **加** dense FP4 residual；两路 GEMM | 观察的是当前输入，不是免费预测中间 hidden；双路成本与目标硬件计入。T2V 结果需保持其模型/设备身份。[R9] |
| **SpQt，L71** | 当前输入阈值产生稀疏索引，离线 Q4_K zigzag 布局适配按列访问 | 稀疏 Metal GEMV 与负载均衡 | 论文明确 prefill 多 token 走 dense；它提供“支撑必须匹配布局”的先例，不能充当视频全 M 稀疏 GEMM 实证。[R6] |
| **CodeGEMM，L73** | 输入段与码本 centroid 的内积表，权重 code index | 预计算并查表累加，重组已量化函数 | 已核作者实现只在单向量走 Psum GEMV，多 token 解码完整权重后 matmul。它利用重复内积，不判断 hidden 通道是否可删。[R6] |
| **SQ-DM，L72** | 改为 ReLU 后的严格零与 timestep-dependent 通道稀疏 | 低位运算与定制 sparse/dense PE | 需要激活改造、微调与 PTQ；报告的硬件模拟加速不能当作冻结 tanh-GELU 的 GPU 实测。[R6] |
| **J11 历史压缩** | FFN 的 U_a；注意力的中心化历史 C_a | INT8 缓存读写和解码；大矩阵权重及主计算保留绑定精度 | 两处量化轴、scale 精度及探针接口不同；降低缓存显存不自动提高延迟。[R1–R3] |

**推导。** 共享 scale 使一个量化组成为依赖单元。若某个待删除通道仍参与最大值或尺度归约，不能只删该通道而假定其余量化值不变。反之，已有 scale 只能证明幅值信息已获得，不能证明有符号输出组合、门后重要性或可执行的空 tile 已获得。选支撑、生成 scale、打包和 kernel 调度需要在图上分别计费。

## 3. 历史到底保存什么，什么时候失效

| 方法 | 初始化 / 保存状态 | 命中时重算 | 更新与刷新 | 合法迁移条件 |
|---|---|---|---|---|
| **ICC，L99** | 原生锚点的 u / z / h / y；离线两层低秩因子 | $\hat z=z_a+B_1(u_s-u_a)$，$\hat y=y_a+B_2[\phi(\hat z)-h_a]$ | 作者四状态 hit 不改锚；周期 p 的 dense 步刷新。双残差改写实数等价，BF16 与写锚成本不同 | **保留真实 GELU**。CD-SVD 用输入与输出跨步变化加权两层权重；完整门后 FFN 增量目标与这种分层加权并非相同问题。[P5,R10] |
| **Chipmunk MLP，L09** | 原生激活、输出、组均值 preactivation proxy | 当前组均值经 fc1 估计变化，选择局部 hidden 列，重算其激活差并写回旧输出 | 每个 hit 更新选中列激活及输出；多 hit 为逐列不同年龄。mask 复用另有调度 | 作者 Wan2.1 / Hunyuan 视频主表未启用 sparse MLP；迁移到 Wan FFN 需独立命名。Global-P64、Block-P64 与作者 selector 不等价。[P6,R10] |
| **TeaCache，L14** | 已计算的 model residual、上一输入及误差累计器；离线多项式 | 当前时间调制输入的相对 L1 差，再经标定函数 | 累计过阈值则重算并重置；命中跳过大段 backbone、复用 residual | 时间调制输入只给调度信号；它不等于当前遗漏 FFN 通道响应。缓存模块边界和模型适配需明确。[P3] |
| **MagCache，L134** | 校准的逐步 residual 幅值比曲线、最近真实 residual、累计误差、skip 长度 | 按曲线累计 $1-\prod\gamma_i$ | 超误差阈值或最大跳步长度则刷新；v1 实验前 20% 步保持原计算 | 幅值比有效依赖经验近共线与跨样本稳定性；四步、专家切换、重新蒸馏均需重新检验，不能移植原阈值后称等价。[P4] |
| **Data-Driven Linear Predictor，L52** | 历史 DiT features、离线拟合的因果系数 | 从既有历史预测整步特征 | 依据该方法 full/cache 调度补充真实历史；代码的历史 / FFT / I/O 也付费 | 冻结模型不等于无拟合；50 步历史结构不能自动迁移到每专家两次调用。[R11] |
| **当前 FFNDS** | 每请求每层保存 U_a、Y_a、Z_a,S；权重、校准参数和 P 布局跨请求复用 | 当前选中非线性、折叠线性、P64 真值及新的模态 / 核系数 | s=0,2 全算建锚，s=1,3 命中后释放该层槽；当前四步实现不是无限复用 fixed anchor | I2V 不跨专家；T2V 同权重也分两段重校并刷新。新请求重新初始化。compact 仍保留第三步完整 FFN 锚点。[R1–R3] |

这里可识别出两条关系：**状态寿命**决定能摊销多少锚点和校准成本；**状态语义**决定漂移时缺少哪类信息。Chipmunk 的逐列更新状态、ICC 的固定锚点状态、MagCache 的整模型 residual、FFNDS 的分解响应状态不能仅统一命名为“缓存”后作成本或精度比较。

## 4. 从同一有限差分比较 FFN 方法

固定同层、同权重，采用行向量约定：

$$
Z_t=U_tW_1+b_1,\qquad H_t=\phi(Z_t),\qquad Y_t=H_tW_2+b_2.
$$

实数域的有限差分恒等式是 $\Delta Y=\Delta H W_2$。实际端点割线依赖当前两端点；用离线斜率 β 代替它是模型近似。令

$$
E=\Delta H-\Delta Z\operatorname{diag}(\beta),\quad
A_0=W_{1,:\bar S}\operatorname{diag}(\beta_{\bar S})W_{2,\bar S:}.
$$

当前 FFNDS 的基底与剩余误差为

$$
B_s=Y_a+\Delta U A_0+\Delta H_S W_{2,S:},\qquad
Y_s-B_s=E_{\bar S}W_{2,\bar S:}.
$$

这是 **响应空间分解**：选中列保留真实当步非线性，遗漏列保留随当前输入变化的折叠线性响应，其余输出再由当前原生探针校正。生产版不是旧 Q1r2 的单折叠映射；相同的总 MAC 比率也不证明两者算法相同。[R2–R3]

**推导：与 FLAP、RT-Lynx、ICC、Chipmunk 的连接。** FLAP 用稳定均值作为遗漏项的替身；RT-Lynx 以输入范数恢复与训练残差修正稀疏输入；ICC 对每层线性映射做加权低秩并保留 GELU；Chipmunk 对动态列的激活变化作精确重算。FFNDS 的补集误差则是 `非线性有限变化 − 校准线性变化` 经 W2 的合写。因此“哪列变化大”与“哪列经过当前基底和后续读出后仍不可补偿”是不同选择目标。

如果当前 gate 为对角矩阵 G，遗漏增量的门后平方误差含

$$
\|E_{\bar S}W_{2,\bar S:}G\|_F^2
=\sum_{j,k\in\bar S}\langle E_j,E_k\rangle
 (W_2G^2W_2^\top)_{jk}.
$$

只按单列能量乘单列输出范数选通道，相当于采用可计算的对角近似；跨列抵消和协同项仍可能改变排序。L90 的状态—梯度平衡降阶提供“变化量 × 输出敏感性”的相关先例；把分开平均的协方差相乘，并不能自动等于当前来源、当前 gate、当前后缀的联合目标。[R12；上式为推导]

## 5. 探针谱系：Q-DEIM、SparsePR 与当前 FFNDS 的同构和界限

令 S_P 是选取观测行的矩阵，避免与隐藏通道集合 S 混用。对固定正交基 V，经典 DEIM 型重建写为

$$
\mathcal D=V(S_PV)^{-1}S_P,
\quad \|f-\mathcal Df\|\le\|I-\mathcal D\|\|(I-VV^\top)f\|.
$$

Q-DEIM 的 pivoted QR 改善坐标选择；与当前方法相连的是 **表达遗漏** 与 **观测放大** 的分离。选中坐标必须能在不先算完整对象的情况下独立求值，才真正省算。[R13]

| 观测恢复 | 被观测对象 | 在线可用特征 | 求解与写回 | 不等价之处 |
|---|---|---|---|---|
| Q-DEIM | 非线性函数的选中坐标 | 预先构造的非线性基 | 插值与重建；QR 选坐标 | 原定理不是任意带岭、变特征、低位观测器的原样保证 |
| SparsePR | **当前 attention call** 的稀疏到全键 residual | 当前 partition / sparse output 构成的回归特征 | M64 原生查询，weighted affine ridge，探针写回 dense | 与 FFNDS 同属少量真值驱动恢复，但它的当前调用回归不能当作 FFNDS 跨步 anchor 机制的同一实现。[R14] |
| FFNDS FFN | 当前 pre-gate FFN 与基底 B 的差 | 当前 selected nonlinear residue、静态输出模态、同帧边结构 | 16 个共享模态增益与 64 核系数联合求解，核半幅收缩，P 覆写 | 输出模态增益不是每个输出通道独立的一般 affine ridge；P64、2560 维核特征、16 模态分别有不同角色。[R3] |
| FFNDS attention | 当前 full-key output 与 OUT-ABS / OUT-D 基底的差 | 当前 31 列选区投影或其跨步差、常数列 | 每头 32×128 岭读出，P64 覆写 | 后段基底含真实历史的质量与中心化尾部；这与当前回归的共同结构应分开记录。[R3] |

**推导：所有固定线性残差读出共有的干涉点。** 若

$$
\widehat Y(B)=B+L(Y_P-B_P),
$$

把基底改为 B+D，且特征、L、P 保持固定，则留出位置的净变化恰为

$$
\widehat Y_H(B+D)-\widehat Y_H(B)=D_H-LD_P.
$$

因此新通道、低秩项、历史项或精度提高所带来的基底改善，会有一部分被现有探针补偿抵消。岭收缩不破坏这条恒等式；它改变 L，因此不能默认某个特征张成空间中的 D 一定完全抵消。若变更同时改变选择支撑、核特征或拟合权重，就要重新求解，不能套用固定 L 的比较。[R3；恒等式为推导]

**FFN 与注意力的误差结构不同。** FFN 的 hidden 写入对通道相加；注意力删除 key 后会改变保留区的归一化。设 Z 为选区内重新归一化输出、ρ 为遗漏 softmax 质量、V̄ 为遗漏条件 value 均值，则

$$
O-Z=\rho(\bar V-Z).
$$

ρ 相同而 V̄ 方向相反，可以得到相反的修正。FFN 的通道能量、注意力的 mass recall 与探针 residual explained fraction 各描述不同对象；都不能直接代替最终有符号写入质量。[R3；分解与反例为推导]

## 6. J11 提供一个清晰的“观测位置与误差来源”反例

当前 J11 的两个历史量化位置具有不同的可观测性。[R1–R3]

**FFN：**探针拟合用精确历史 U_a[P]，全场分块用 INT8 解码历史。固定当前 U、所有参数及在线探针解，令 ε=Ũ_a−U_a。核 X 由当前选中预激活和保存的 Z_a,S 构造，不直接依赖这次 U 历史替换；全场基底变化为 −εA0，模态特征变化为 +εJ。非探针行的直接输出变化为

$$
\delta\widehat Y_H=-\varepsilon_HA_0+
\varepsilon_HJ\operatorname{diag}(g)V.
$$

这是固定输入、忽略新增舍入的 **推导**。因为拟合面板使用精确历史，新增缓存误差并未以同一方式进入 probe residual，不能直接声称它被 `D_H−LD_P` 自动校正。P 行最后覆写为当前真值。

**Attention：**P 与全场都读取 C128 解码历史。固定设计矩阵时，量化造成的基底变化 D 会在 P 上改变残差标签，故其校正后净变化符合 D_H−LD_P。它仍可能留下未观测方向，但观测语义与 FFN 不同。

这个例子把“更多精确探针”和“探针是否看见正在补偿的误差”分开。后者是统一恢复方法比较时应新增的图边字段。

## 7. 可延展的研究问题及区分性证据

这些是由计算图推出的研究问题，不代表已验证优势或新颖性结论。

| 待验证问题 | 连接的先例 | 最有区分力的比较 | 必须匹配的成本与质量 |
|---|---|---|---|
| 把选择目标从基底误差改为校正后 `D_H−LD_P`，能否减少冗余重算？ | FLAP 的易补偿性、Q-DEIM 的观测条件、SparsePR / FFNDS 当前读出 | 相同预算、同 P、冻结读出与重新拟合分别比较；看新增列净改善而非 top-k overlap | selector + packed GEMM + probe + solve 全成本；门后留出误差、终端 latent、原视频运动与语义 |
| 在 W1 前获得有用的有符号函数特征，是否值得额外 proxy？ | Prox、Deja Vu、Spark、HiF4 metadata | 同一合法时点比较无 proxy、低位 proxy、早层预测；记预测与前序 kernel 重叠后的实际关键路径 | 预测耗时、空 tile 比、实际跳过 MAC / 访存；误差及成片质量 |
| 状态应保存旧输出、线性响应、中心化尾部还是可变系数？ | ICC、Chipmunk、TeaCache、MagCache、FFNDS | 同锚点预算、同历史字节、同当前观测，区分漂移幅值与方向；跨专家作为显式重置边界 | 整 anchor-hit 周期、缓存峰值、刷新和数据搬运；运动方向与主体保持 |
| 低位状态如何与探针的一致性共同设计？ | HiFloat4 / SharQ 的误差路径、J11 两种编码接口 | exact-P / decoded-P 的成对目标，固定主计算与 bit budget；核特征与历史误差是否同分布 | decode、scale、probe-path 额外开销；门后误差、成片质量与显存 |
| 局部方向应按变化能量还是后续影响分配？ | Wanda、FLAP、ICC-CD、L90、FFNDS | 同源 state / gate / suffix 配对与打乱对照；有限扰动的实际响应 | 当前层与后缀执行费；局部误差和最终质量分别记账 |

## 8. 加速、质量与标准：沿用账本，保留任务身份

2026-12-04 的逐数值主账本是 [research/literature/20261204/RESULT_ROWS.csv](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261204/RESULT_ROWS.csv)、`MEASUREMENTS_LONG.csv`、`CONFIGURATIONS.json`、`STANDARDS.json`；本分册的链接字段不把旧篇目自动升级为全文数值审计。[R15] 新核读只增加已读取范围、机制和下列一个配对例。

| 族 | 加速 / 成本轴 | 质量与功能轴 | 可比标准 |
|---|---|---|---|
| 结构剪枝 / 稀疏 FFN | 稀疏率、真实时延、吞吐、压缩和内存；proxy / calibration 成本另列 | PPL、零样本任务；当前扩展需门后响应与视频指标 | LLM decode、video 大 M、硬件模拟分别记录 |
| 跨步缓存 | 整步、整片、anchor-hit 周期；缓存字节、刷新、读写 | FID / IS 等图像指标，LPIPS / SSIM / PSNR、VBench；方向与运动量应独立看 | 多步与四步、同专家与换专家、warmup / 末步规则分别绑定 |
| 当前探针恢复 | 实际 query / token probe 数、support、全链计时与峰值显存 | 留出相对误差、p99、修复变差比例、mass recall、终端视频指标 | probe 精确不表示未观测行精确；多个臂共用 prompt / seed 不增加独立来源数 |

**新增可配对例，仅说明 MagCache v1 的多步工作点。** 原文 Table 1：Wan2.1 **1.3B**，81 帧、480P、50 步、单 A800；第一 20% 步保持原计算。Dense 为 8.21 PFLOPs、187.21 秒。slow（K=2，δ=0.12）为 3.94 PFLOPs、2.14×、87.27 秒，LPIPS=0.1206、SSIM=0.8133、PSNR=23.42；fast（K=4，δ=0.12）为 3.11 PFLOPs、2.68×、69.75 秒，LPIPS=0.1748、SSIM=0.7490、PSNR=21.54。该配对不能移作四步 14B 证据。[P4，§4.1 / Table 1]

**当前 FFNDS 的主 MAC 可算，实测速率仍需原始账本。** 固定 d=5120、m=13824、k=2560，仅计主要两层线性：dense 每行 2dm；hit 基底为 d²+2dk，另加 64 行全宽 FFN、模态与核、求解、历史解码与读写。80 次 dense anchor 与 80 次 hit 的主体比例是 $[2dm+d²+2dk]/[4dm]=0.685185$。这是算术推导，不含上列额外项，也不是实测 speedup。[R1–R3]

## 来源及阅读范围

### 本次重新读取的一手材料

- **P1 / FLAP：**[arXiv:2312.11983v1](https://arxiv.org/html/2312.11983v1)，Methodology Eq.2–6、实验设置和 Tables 1–2 可见段落；方法阅读，未新审完整数值附录或作者代码。
- **P2 / Wanda：**[ICLR 2024 原文](https://proceedings.iclr.cc/paper_files/paper/2024/file/14c856c7a41297804de4c4890e846b25-Paper-Conference.pdf)，§3 Eq.1–3、Algorithm 1、N:M 段、§4 设置；未新增作者实现核读。
- **P3 / TeaCache：**[arXiv:2411.19108v2](https://arxiv.org/html/2411.19108v2)，§3.2–3.3 Eq.4–7、Table 1 表头；未核本轮最新模型 adapter。
- **P4 / MagCache：**[arXiv:2506.09045v1](https://arxiv.org/html/2506.09045v1)，§3.2–3.3 Eq.4–11、§4.1、Table 1；NeurIPS 正式身份沿既有审计，本次未核其最新代码。
- **P5 / ICC：**[arXiv:2505.05829v1](https://arxiv.org/html/2505.05829v1)，§3.3–3.4 Eq.4–6、Algorithm 1、§4.1、补充§6；四状态代码语义沿 R10 的固定版本审计。
- **P6 / Chipmunk：**[arXiv:2506.03275v1](https://arxiv.org/html/2506.03275v1)，Algorithms 5–6 与附录 D.1；selector 数值、BF16 次序沿 R10。

### 固定仓库定义与继承的源审计

以下路径均相对固定仓库版本，旧审计的阅读边界保持原身份。

- **R1：**[docs/method/COMPUTATION_GRAPH.md](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/docs/method/COMPUTATION_GRAPH.md)，当前调用与状态生命周期。
- **R2：**[docs/method/DEFINITION.md](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/docs/method/DEFINITION.md)，当前模型、方法、量化轴与接口身份。
- **R3：**[docs/method/DERIVATION.md](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/docs/method/DERIVATION.md)，当前 FFN / attention 公式、精度边界、块出口误差分解。
- **R4：**[reports/20261201/unified-probe-calibration/FFNDS_METHODS_AND_EVIDENCE.md](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/reports/20261201/unified-probe-calibration/FFNDS_METHODS_AND_EVIDENCE.md) 与 `COMPACT_INTERVENTION.md`，历史结果边界与 proposed 分支身份。
- **R5：**L06 主索引；[research/literature/20261028/SLICEGPT_NORMALIZATION_AND_TRUNCATION_RECHECK_20261028.json](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261028/SLICEGPT_NORMALIZATION_AND_TRUNCATION_RECHECK_20261028.json)；原文 §3.1–3.4 与所核作者 norm 代码。
- **R6：**[research/literature/20261027/G11_FIVE_PRIMARY_PAPERS_EQUATIONS_CODE_AND_COUNTERFACTUALS.md](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261027/G11_FIVE_PRIMARY_PAPERS_EQUATIONS_CODE_AND_COUNTERFACTUALS.md)，Prox / Spark / SpQt / SQ-DM / CodeGEMM 的已核原文与代码边界。
- **R7：**L95 / L96 主索引与 [research/literature/20261028/QMETA_TIMING_PRIMARY_AUDIT_20261028.json](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261028/QMETA_TIMING_PRIMARY_AUDIT_20261028.json)，Deja Vu / HiFloat4 的观测时点。
- **R8：**[research/literature/20261029/L08_RT_LYNX_PRIMARY_METHOD_AUDIT_20261030.md](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261029/L08_RT_LYNX_PRIMARY_METHOD_AUDIT_20261030.md)，原文 Eq.4–5、Algorithm 1、Table 2、F.5；代码未核。
- **R9：**L74 主索引与 [research/literature/20261027/G11_SHARQ_FP4_VIDEO_SOURCE_AND_FUNCTION_AUDIT.md](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261027/G11_SHARQ_FP4_VIDEO_SOURCE_AND_FUNCTION_AUDIT.md)，已核原文 Eq.6–13 与双 GEMM 作者源路径。
- **R10：**[research/20261116/ICC_CHIPMUNK_WAN_FIDELITY_AND_FFN_STRUCTURE_20261116.md](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/20261116/ICC_CHIPMUNK_WAN_FIDELITY_AND_FFN_STRUCTURE_20261116.md)；ICC commit `dafee02efc89cdfbe81395a5a8a8fbeb17cf9be4`、Chipmunk commit `b5e8d1c3da6bddc7ca9007c48e91b82087c11490`；继承固定源码审计，不声称本次重跑或完整历史复现。
- **R11：**L52 主索引，CVPR 原始摘要及所核 FLUX 作者代码；保留部分方法阅读级别。
- **R12：**L90 主索引，[arXiv:2207.14387v4](https://arxiv.org/html/2207.14387v4)，继承 §2–3 / 选读结果记录。
- **R13：**[research/literature/20261118/QDEIM_RESIDUAL_EXTENSION_SOURCE_NOTE.md](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261118/QDEIM_RESIDUAL_EXTENSION_SOURCE_NOTE.md)，[arXiv:1505.00370v2](https://arxiv.org/abs/1505.00370v2) §1.3–1.4、Theorem 2.1、§2.1.1；继承已核范围，未新核数值实验。
- **R14：**[research/literature/20261204/compensation_papers.json](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261204/compensation_papers.json) 的 `sparsepr`、专项审计；arXiv:2608.18484v2 §4–5 / Appendices A–D，M64 current-call weighted affine ridge；已核公开仓库只有 README，保持实现未公开边界。
- **R15：**[research/literature/20261204/](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261204/) 指标、结果、配置和标准账本；[research/literature/20261026/PRIMARY_LITERATURE_INDEX.json](https://github.com/Qesire/FFNDS/blob/7e683d999e0f03328e310d1b02a70a02d0069b98/research/literature/20261026/PRIMARY_LITERATURE_INDEX.json) 的 135 篇稳定 ID。
