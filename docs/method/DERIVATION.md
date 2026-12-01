# FFNDS 四步算子推导

FFN 与注意力可以从同一个问题引出。固定模型实际到达的输入，先预测所有位置的输出，再用 64 个原生观测估计遗漏写入。见[统一推导与可辨识条件](UNIFIED_RECOVERY.md)和[Wan2.1 compact 的末步读出](WAN21_COMPACT.md)。

本文推导 Wan2.2 I2V 的 BF16 wide8192、联合 J11/M00 与 Wan2.1 T2V 的重校 J11 及两个 31 列备选。每个公式对应一次调用中的一层，行索引表示 latent 时空位置，步号从 0 开始。先固定当前层的输入，推导 FFN 与自注意力各自可恢复的作用，最后把两项误差接回同一个 Transformer 块。两个算子小节的特征矩阵均在各自小节中定义。[方法定义](DEFINITION.md) · [计算图](COMPUTATION_GRAPH.md) · [冻结证据版本](https://github.com/Qesire/FFNDS/tree/83bf9c168d39fa5de0bdd4f4da18e43291bb49df)

## FFN：从有限差分到 P64 联合校正

固定视频、层和一对共享 FFN 权重的时间角色。记锚点步为 $a$、恢复步为 $s$，依次取 $(a,s)=(0,1),(2,3)$。一行对应一个时空位置。$U_t\in\mathbb R^{N\times d}$ 是原生归一化和调制之后、第一层线性投影之前的输入，$d=5120$，隐藏宽度 $m=13824$。以下 $Y_t$ 均指门控之前的 FFN 输出。门控和残差相加在读出之后。Wan2.2 两对步分别属于高、低噪声专家，Wan2.1 使用同一专家的权重和两组分阶段校准参数。[逐层调用与门控边界](../../research/20261130/partial_int8_joint/evidence/implementation_source/resident.py) · [T2V 运行绑定](../../reports/20261201/wan21-fourstep-methods/source/run_wan21_j11.py)

### 有限差分中需要恢复的量

采用行向量权重 $W_1\in\mathbb R^{d\times m}$、$W_2\in\mathbb R^{m\times d}$，偏置沿位置广播。设 $\phi$ 为 tanh 近似的 GELU。定义 $Z_t=U_tW_1+b_1$、$H_t=\phi(Z_t)$、$Y_t=H_tW_2+b_2$，以及 $\Delta U=U_s-U_a$，其余差分同理。固定权重、实数运算下，有 $\Delta Y=\Delta H W_2$。若某通道 $\Delta Z_{ij}\ne 0$，其实际割线斜率是 $\Delta H_{ij}/\Delta Z_{ij}$；相等端点的增量为零。实现直接计算激活差，无需逐元素除以 $\Delta Z$。[锚点原生计算与 BF16 差分查表](../../research/20261130/partial_int8_joint/evidence/implementation_source/lookup.py)

用校准轨迹求逐隐藏通道的最小二乘斜率 $\beta_j=\sum\Delta Z_{ij}\Delta H_{ij}/\sum(\Delta Z_{ij})^2$（各来源等权，分母有数值下界）。写 $E=\Delta H-\Delta Z\operatorname{diag}(\beta)$。以校准余量 $E_j$ 的能量乘以该通道门控后输出方向的平方范数选出 $k=2560$ 个通道 $S$；选择按层和时间角色冻结。设 $\bar S$ 为其补集。定义

$$
A_0=W_{1,:\bar S}\operatorname{diag}(\beta_{\bar S})W_{2,\bar S:},\qquad
B=Y_a+\Delta U A_0+\Delta H_S W_{2,S:}.
$$

则有可直接展开的恒等式 $Y_s-B=E_{\bar S}W_{2,\bar S:}$。冻结的 $A_0$ 汇总了未选通道的线性响应，$S$ 上的非线性变化由当前位置的真实端点重新计算。锚点因此只需保存 $U_a,Y_a,Z_{a,S}$ 三个全场张量。沿自己的轨迹在 $a=2$ 第三步刷新时，也保存该轨迹当时的输入和输出。[原生锚点读写](../../research/20261130/partial_int8_joint/evidence/implementation_source/resident.py) · [校准采集及逐层拟合入口](../../reports/20261201/wan21-fourstep-methods/source/ffn_recal.py)

### 离线的 16 个输出方向与在线核特征

在三个校准来源的点和同帧邻边差分上，用所选通道的标准化余量拟合 $Y_s-B$，每源的点均方与边均方等权，带岭项的降秩回归保留 $r=16$ 个方向。把输入尺度吸收到左因子，记其为 $L\in\mathbb R^{k\times r}$（代码 `t["zmap"]`），输出方向为 $V\in\mathbb R^{r\times d}$（`t["v"]`，行归一化）。预存 $J=W_{1,:S}\operatorname{diag}(\beta_S)L$（`t["jmap"]`）。每个位置只需形成

$$
Q=\Delta H_S L-\Delta U J\in\mathbb R^{N\times r},\qquad
X=(\Delta H_S-\Delta Z_S\operatorname{diag}(\beta^{\rm ker}))\operatorname{diag}(\sigma^{\rm ker})^{-1}\in\mathbb R^{N\times k}.
$$

在实数展开中 $Q=E_S L$。实际使用的核斜率 $\beta^{\rm ker}$ 和通道 RMS 尺度 $\sigma^{\rm ker}$ 另外在 BF16 端点计算路径上拟合，对应 `kernel_beta` 和 `kernel_scale`。$Q$ 用于调整跨位置共享的 16 个模态增益，$X$ 决定当前位置对探针残差的读取权重。离线校准固定这些基和通道集合；两组在线校正量在每次恢复时重新求解。[静态矩阵及类型检查](../../research/20261130/partial_int8_joint/evidence/implementation_source/native_joint.py) · [逐层参数形状和校准指纹](../../reports/20261201/wan21-fourstep-methods/receipts/recal/PARAMS.json)

### 点与邻边怎样进入同一次求解

设 $P$ 为固定 $p=64$ 个时空位置的索引集，$B_P,Q_P,X_P$ 表示专门在探针路径求值的行。用原生全宽 FFN 计算本步的 $Y^{\rm obs}_P=F(U_s[P])$，形成带 $d$ 个输出通道的目标 $T=Y^{\rm obs}_P-B_P$。对每个有同帧邻点的探针选空间最近邻并去重，以 $D$ 表示这些边的有向关联矩阵、$n_e$ 表示边数。点和边在残差 $R$ 上的总能量是 $\|R\|_F^2+(p/n_e)\|DR\|_F^2$，对应度量 $M=I+(p/n_e)D^\top D$；没有边时取 $M=I$。令

$$
K_{iP}=X_i X_P^\top/k,\qquad H=K_{PP}+M^{-1}.
$$

对 $g\in\mathbb R^r$ 写 $R(g)=T-Q_P\operatorname{diag}(g)V$。最小化 $\operatorname{tr}[R(g)^\top H^{-1}R(g)]$ 并对每个 $g_j$ 求导，可得以下 $r\times r$ 法方程和 $p\times d$ 核系数：

$$
\begin{aligned}
G&=(Q_P^\top H^{-1}Q_P)\odot(VV^\top),\\
b_j&=(H^{-1}Q_P)_{:j}^{\top}(TV^\top)_{:j},\quad Gg=b,\\
C&=H^{-1}[T-Q_P\operatorname{diag}(g)V].
\end{aligned}
$$

$M$ 正定，因而在实数运算下 $H$ 正定。$G$ 还需要这些模态在探针上可辨识。实现用 Cholesky 求解 $H$、直接求解 $G$ 并检查求解状态。最终在非探针行取

$$
\widehat Y_i=B_i+Q_i\operatorname{diag}(g)V+\tfrac12 K_{iP}C,\qquad
\widehat Y[P]\leftarrow Y^{\rm obs}_P.
$$

系数 $1/2$ 只作用在核读出项，是部署时的固定收缩。P 行的原生一致性来自最后的覆写。在线仅需形成当前分块与 $P$ 的交叉核，避免物化 $N\times N$ 核矩阵。代码将 16 列模态、64 列交叉核拼成一次读出，每块最多处理 8192 行。探针图的构造见 `probe_metric_inverse`，部署方程见 `make_hit` 返回的 `hit`。[探针度量](../../research/20261130/partial_int8_joint/evidence/implementation_source/native_joint.py) · [wide8192 在线求解及写回](../../tools/ffnds_fourstep/fourstep_hit.py)

### 有限精度与 J11 的输入历史

原生锚点以 BF16 保存 $Y_a$ 与 GELU 之前的 $Z_{a,S}$。BF16 wide8192 同时原样保存 $U_a$。J11 对每行 $U_a$ 的连续 128 个输入通道共享一个 BF16 尺度，按最近整数取整并限幅到 $[-127,127]$，另外保存原始 BF16 的 $U_a[P]$。探针拟合以精确副本构造 $\Delta U_P$，全场分块以解码历史构造 $\Delta U$。$Y_a$、$Z_{a,S}$ 和 W1/W2 仍是 BF16。在相同输入、固定其他项并忽略舍入时，若 $\varepsilon=\widetilde U_a-U_a$，分块的基底改变量为 $-\varepsilon A_0$，模态特征改变量为 $+\varepsilon J$。在此条件下，$X$ 只使用当前选中预激活和保存的 $Z_{a,S}$，因而不受这次 $U_a$ 替换的直接影响。跨层或跨步输入变化仍会进入各项。[J11 精确探针、分组量化与分块解码](../../research/20261130/partial_int8_joint/runtime/source/u0_int8.py)

部署时用 BF16 GELU 查表值求差，再将激活差舍入到 BF16。$\Delta U A_0$ 的输入和乘积结果都经过 BF16 舍入，所选通道乘 $W_{2,S:}$ 的矩阵乘法则输出 FP32。核与模态特征以 FP32 形成，小型线性方程用 FP64 求解，读出转 FP32，按原生输出类型写回 BF16。上述实数恒等式用于定位建模误差；逐位等价取决于这些舍入与加法次序。[查表核](../../research/20261130/partial_int8_joint/evidence/implementation_source/lookup.py) · [基底累加次序](../../research/20261130/partial_int8_joint/evidence/implementation_source/exact_port.py) · [最终分块读出](../../tools/ffnds_fourstep/fourstep_hit.py)

## 自注意力：把全键输出分成选区作用和遗漏作用

固定一个去噪步 $s$、一层和一个头 $h$，以下各式省略层、头下标。$q$ 是查询位置，$k$ 是键位置，$n$ 为位置总数。I2V 的 $n=21\times29\times52=31668$，T2V 的 $n=21\times30\times52=32760$；两者每层 40 个头，每头 $d_h=128$。令 $Q,K,V\in\mathbb R^{n\times d_h}$ 为进入自注意力核的张量，$O$ 为输出投影之前的逐头响应。原生注意力在全部键上归一化，

$$
L_{qk}=Q_q K_k^\top/\sqrt{d_h},\qquad
w_{qk}=\frac{\exp L_{qk}}{\sum_j\exp L_{qj}},\qquad
O_q=\sum_k w_{qk}V_k.
$$

在建锚步，按展平位置把 Q 和 K 各分成 128 行一块，分别求块内均值。每头、每查询块对均值点积稳定排序，保留得分最高的 31 个键块。令 $S(q)$ 为对应的有效键位置。命中步沿用这份索引，在 **当前步** 的 Q/K/V 上计算选区。固定支撑时有分解

$$
Z_q=\frac{\sum_{k\in S(q)}e^{L_{qk}}V_k}{\sum_{k\in S(q)}e^{L_{qk}}},\qquad
\rho_q=1-\sum_{k\in S(q)}w_{qk},\qquad
O_q=(1-\rho_q)Z_q+\sum_{k\notin S(q)}w_{qk}V_k .
$$

$Z$ 的归一化分母只含选区，$\rho$ 表示全键 softmax 落在选区外的质量。分解是同一步的恒等式。实现通过两个 log-sum-exp 的差计算锚点 $\rho$；差大于 $5\times10^{-5}$ 或非有限时直接重算遗漏质量，其余行保留数值计算结果，可能出现很小的负值。原生完整输出只在建锚时对所有查询可见；恢复时只对固定集 $P$ 的 64 个查询访问全键，取 $T_P=O_{s,P}$。[路由、支撑及遗漏质量实现](../../research/20261129/d4_recovery_and_conditional_cache/runtime/source/attention_online_structured.py)

### 两次恢复共用的探针读出

对给定基础预测 $B\in\mathbb R^{n\times128}$、设计矩阵 $X\in\mathbb R^{n\times32}$、冻结输出尺度 $r>0$ 和阶段正则系数 $\lambda$，每层、每头、每次命中独立求一份 $W\in\mathbb R^{32\times128}$。在线最小化探针残差的平方和加 $64\lambda\lVert W\rVert_F^2$，即

$$
(X_P^\top X_P+64\lambda I)W=X_P^\top(T_P-B_P)/r,\qquad
\widehat O=B+rXW,\qquad \widehat O_P\gets T_P .
$$

这里连常数列也受岭惩罚。生产代码用 FP32 Cholesky 求解，合成结果转到查询的 BF16 精度后覆写 P 行。该覆写保证在相同当前 Q/K/V 下，P 处返回实际使用的全键探针结果；跨层输入仍沿本方法自身轨迹演化。令 $\Phi_j(Z)=\mathrm{BF16}((ZP_v)U_j)$，其中 $P_v\in\mathbb R^{128\times64}$，阶段基 $U_j\in\mathbb R^{64\times31}$，投影端点先舍入再转 FP32 参加读出。[投影及岭求解](../../research/20261124/attention_wide8192/results/attention_panel_fit.py) · [恢复和 P 覆写](../../research/20261129/d4_recovery_and_conditional_cache/runtime/source/attention_online_structured.py)

**OUT-ABS，$s=0\to1$。** 第 0 步返回原生 $O_0$、仅保存层内路由。第 1 步计算 $Z_1$，置 $B=Z_1$、$X=[\mathbf1,\Phi_{\rm abs}(Z_1)]$。在线读出拟合从当前选区到全键响应的差。

**Mass-centered OUT-D，$s=2\to3$。** 第 2 步返回原生 $O_2$。设 $\mu_s,\sigma_s\in\mathbb R^{128}$ 为当前头上所有 token 的 value 各通道均值和总体标准差，广播到查询轴。用 $\sigma_s^\dagger$ 表示逐通道逆尺度；标准差不超过 $10^{-12}$ 时，该通道的尺度和逆尺度都置零。第 2 步按查询行保存 $\rho_2$、$A_2=\Phi_{\Delta}(Z_2)$ 和中心化历史。实数域、有效通道上，历史有两个相等的写法，

$$
C_2=\big[O_2-(1-\rho_2)Z_2-\rho_2\mu_2\big]\oslash\sigma_2
=\sum_{k\notin S} w_{2,qk}(V_{2,k}-\mu_2)\oslash\sigma_2 .
$$

右边给出历史的含义：每个查询保留遗漏键的标准化 value 加权和。代码按左式由完整及选区输出形成 BF16 历史。M00 直接存该历史。J11 对每头、每 128 个相邻位置、每个通道取最大绝对值除以 127 作为 FP32 scale（全零组取 1），舍入并截断为 $[-127,127]$ 的 INT8；读时乘回 scale，再舍入 BF16。记实际读回量为 $\bar C_2$。在第 3 步

$$
B_3=(1-\rho_2)Z_3+\rho_2\mu_3+\bar C_2\odot\sigma_3,\qquad
X_3=[\mathbf1,\ \Phi_\Delta(Z_3)-A_2].
$$

冻结 $\rho_2$ 和标准化历史、换用当前 $\mu_3,\sigma_3$ 是跨步近似。若写 $C_3$ 为当前同支撑下的理想标准化遗漏作用，则在有效通道上、忽略运算舍入，$O_3-B_3=(\rho_3-\rho_2)(\mu_3-Z_3)+(C_3-\bar C_2)\odot\sigma_3$。这是质量漂移与遗漏作用漂移在探针校正前的误差分解。$\rho_3,C_3$ 只用于解释；运行器用 64 个当前全键响应观测净残差。J11 在 P 上也用解码的历史构造 $B_{3,P}$，最后才以 $T_P$ 覆写。FFN 的精确历史 P 副本属于另一种缓存接口。[中心化编解码与低噪步恢复](../../research/20261129/d4_recovery_and_conditional_cache/runtime/source/attention_mass_centered_low.py) · [C128 量化](../../research/20261130/partial_int8_joint/runtime/source/d4_codec.py) · [T2V 实际调用](../../reports/20261201/wan21-fourstep-methods/source/run_wan21_j11.py)

在 I2V，前后两段对应高、低噪声专家；在 T2V，两段共享一套 DiT 权重，各自重校 $U_j,r,\lambda$。T2V 在三源、两种 FFN 背景、四个采集层收集面板，由分阶段的标准化特征 Gram 拟合共享的 31 列基。留一源时，在 P 处解读出，按 448 个留出位置上经输出投影与门控的点误差选择 $\lambda$，两段均选到 0.1。低噪段校准沿用原 BF16 未中心化尾项作基础预测；在线部署则按上式读回中心化 C128。成片评测包含这个差异。[重校目标与实现](../../reports/20261201/wan21-fourstep-methods/source/attention_recal.py) · [参数封存](../../reports/20261201/wan21-fourstep-methods/receipts/recal/RECALIBRATION.json)

### T2V 两种 31 列历史：第 2 步写入什么，第 3 步能恢复什么

两种备选在 $s=0,1$ 沿用重校 J11，全部 40 层的 FFN 都保留 $s=0,2$ 原生锚点。以下只展开每头在最后两步的注意力。令 $Y_P=T_P-Z_{3,P}$ 为末步探针观察到的增量。

**compact。** $s=2$ 用当前 Q/K 重选块，以早段的 OUT-ABS 基和正则拟合当前 $T_P-Z_{2,P}$。该步返回近似响应和覆写的 P 行。保存路由、$F=\Phi_{\rm abs}(Z_2)$ 的 31 列 BF16 特征及逐输出通道标准化的系数 $G=(rW)\odot\sigma_2^\dagger$。在 $s=3$ 得到历史预测 $M=[\mathbf1,F]\,(G\odot\sigma_3)$。记 $\bar M_P,\bar Y_P$ 为各通道在 P 上的均值，$M_c=M_P-\bar M_P$，$Y_c=Y_P-\bar Y_P$，$e=\lVert M_c\rVert_F^2$。把每头一个增益 $a$ 拉向 1、每通道一个截距自由拟合，得到

$$
a=\frac{\langle M_c,Y_c\rangle_F+0.1e}{1.1e},\qquad
\widehat O_3=Z_3+\bar Y_P+a(M-\bar M_P),\qquad
\widehat O_{3,P}\gets T_P .
$$

实现把分母下限设为 $10^{-30}$，$e=0$ 时取 $a=0$。这种 31 列状态保存第 2 步由探针预测的历史，省去该步全行原生注意力。运行时只需在 P 上显式计算 $M_P$ 来拟合增益，全行校正直接融合到选区结果。[预测历史与标量更新](../../reports/20261201/wan21-fourstep-methods/source/compact_attention.py)

**pca31。** $s=2$ 同样重选块，计算并返回全行原生 $O_2$。此处取 $R=(O_2-Z_2)\odot\sigma_2^\dagger$，直接编码相对选区的真实残差，这与 OUT-D 的质量中心化 $C_2$ 各有定义。每头从 512 个固定等距取整位置估计均值 $m$ 和中心化协方差，取最大 31 个特征向量组成 $U\in\mathbb R^{128\times31}$。保存路由、$U^\top$ 与全行坐标 $F=\mathrm{BF16}((R-m)U)$。第 3 步令 $X_c=F_P-\bar F_P$，$Y_c=Y_P-\bar Y_P$，以当前尺度构成先验 $W_0=U^\top\operatorname{diag}(\sigma_3)$。求解

$$
\begin{aligned}
\eta&=\max(10^{-8},\;0.1\,\mathrm{tr}(X_c^\top X_c)/31),\\
(X_c^\top X_c+\eta I)(W-W_0)&=X_c^\top(Y_c-X_cW_0),\\
\widehat O_3&=Z_3+\bar Y_P+(F-\bar F_P)W,\qquad
\widehat O_{3,P}\gets T_P .
\end{aligned}
$$

该式等价于对中心化探针数据最小化 $\lVert Y_c-X_cW\rVert_F^2+\eta\lVert W-W_0\rVert_F^2$。截距由当前探针均值决定，锚点的面板均值只在编码时使用。两种历史同时改变了第 2 步的实际输出、保存的信息和末步读出，整片差异包含三者的联合作用。[真实残差、分块编码和带先验的求解](../../reports/20261201/wan21-fourstep-methods/source/pca_residual_attention.py) · [逐片误差与独立计时](../../reports/20261201/wan21-fourstep-methods/README.md)

## 两种恢复怎样共同影响块出口

比较同一层、同一步、相同块输入 $x$ 与条件的两次计算。令 $o$ 为原生自注意力头输出，$\hat o$ 为恢复输出。记 $b(x,o)$ 为经过注意力输出投影、门控、残差和交叉注意力后的状态，$u(x,o)$ 为由它归一化、调制得到的 FFN 输入，$g$ 为该步的 FFN 门。则实数表达下的原生块出口为 $T(x)=b(x,o)+g\odot F(u(x,o))$。记 $u=u(x,o)$、$\hat u=u(x,\hat o)$，令 $\widehat F$ 使用本条视频已有 FFN 历史。在同一 $x$ 上逐项加减，有

$$
\begin{aligned}
\widehat T(x)-T(x)
={}&b(x,\hat o)-b(x,o)\\
 &+g\odot\big[F(\hat u)-F(u)\big]\\
 &+g\odot\big[\widehat F(\hat u)-F(\hat u)\big].
\end{aligned}
$$

第一项是注意力差异经门控、残差与交叉注意力传到 FFN 前的作用。第二项是原生 FFN 对输入变化的响应；第三项是恢复器在自己实际收到的输入上的局部误差。三项可以同向或反向，平方范数还含交叉内积。对下一层或下一步，两个模型的输入也会分开。探针逐行精确或单层残差较小，均不足以给出整片误差界。现有结果分别给出了固定输入回放与完整视频的配对证据。[联合分支回放实现](../../research/20261124/attention_wide8192/results/joint39/analysis_20261126/joint_action/attention_joint_action.py) · [I2V 三臂成片](../../research/20261130/partial_int8_joint/school_execution/MAIN_COMPARISON_RESULTS.md) · [T2V 逐步与成片结果](../../reports/20261201/wan21-fourstep-methods/README.md)
