# 量化缺陷、原生探针与实际读出

本笔记只推导本轮 `u0-only INT8 FFN + C128 INT8 decoded-P attention` 的固定输入作用机制。它不是新视频实测，也不把线性代数恒等式当作原创定理。代码与形状身份来自 [FFN 实现](../evidence/source/fourstep_hit.py)、[u0 codec](../evidence/source/u0_int8.py) 及 [已有证据审查](../evidence/FINDINGS.md)。

## 1. 轴、条件与误差对象

以 token 为行。FFN 输入/输出宽度 `d=5120`，选中非线性宽度 `k=2560`，探针数 `p=64`；`N=31668`。每专家 40 层，两个专家顺序复用 40 个缓存槽，不能把实际驻留状态按 80 个槽计数。映射 `A0∈R^(d×d)`、`J∈R^(d×r)`、`Zmap∈R^(k×r)`、`V∈R^(r×d)`；`r` 应由实际 fit pack 给定，本笔记不据名字或旧稿硬填。

`P∈R^(p×N)` 选择互不重复的原生探针行，故 `PPᵀ=I_p`。最终原生输出覆写后，以 `H=I_N−PᵀP` 作用于候选间的输出差。比较过程中固定当前输入 U、原生权重、选中通道、探针、fit pack 及 history 中未被压缩的字段。离开这些条件，探针拟合也可以改变，以下恒等式不能直接跨整条生成轨迹使用。

压缩缺陷统一定义为 **解码值减原值**，避免在 FFN 输入差分和 attention 输出底座之间反转符号。

## 2. FFN：量化输入锚点后的固定输入恒等式

### 2.1 源码对应

省略 batch/layer 下标，令 `ΔU=U−U_a`，选中分支变化为 `ΔG`，归一化非线性特征为 X。真实调用中 `z=linear(U,W1k,b1k)`，`ΔG,X` 只经当前 z、BF16 旧 `z0k` 和固定 LUT 得出；`lookup_secant` 本体也已核实没有隐式 `u0` 依赖。`native_joint.py` 的准备逻辑进一步确认 A0/J/Zmap/V 的形状、dtype 及 pack 依赖。[lookup 本体](../evidence/implementation_source/lookup.py) · [prepare 本体](../evidence/implementation_source/native_joint.py)。在理想算术中，读出可写为

\[
\begin{aligned}
B &=Y_a+\Delta U A_0+\Delta G W_{2,K},\\
Q &=\Delta G_{32}Z_{\rm map}-\Delta U J,\\
\widehat Y&=B+Q\operatorname{diag}(g)V
 +\frac12\frac{XX_P^\top}{k}\,\mathrm{Coeff}.
\end{aligned}
\]

这里的 `1/2` 是当前读出中明确存在的系数；推导不把它改写成一个未经核对的新 ridge 定义。gain 与 Coeff 由 P 的当前原生输出、B_P、Q_P、X_P 和既有 metric 拟合。归档源码的 `du` 是 FP32，`dub` 是 BF16，线性底座使用 `dub@A0`，所以本式暂时将该次差分舍入分离。

u0 codec 对当前探针索引对象返回 BF16 sidecar 原值。因此固定 U 与 pack 时，探针侧 `ΔU_P,B_P,Q_P,X_P,target,g,Coeff` 均不随非探针 u0 的量化改变。全 tile 路径可能先对 P 也解码计算，但最终原生输出覆写使这些行的差消失。

### 2.2 传播恒等式

定义 `E=decoded(U_a)−U_a`，则非 sidecar 路径 `ΔU′=ΔU−E`，从而

\[
\delta B=-EA_0,\qquad \delta Q=+EJ,
\qquad \delta\widehat Y=E[-A_0+J\operatorname{diag}(g)V].
\]

计入最终 P 覆写：

\[
\boxed{\delta Y=H E L_g,\quad L_g=-A_0+J\operatorname{diag}(g)V.}
\]

这是固定拟合器下的精确实数恒等式，不是仅保留一阶项的 Taylor 近似。它说明 u0 codec 的后果取决于误差在读出方向上的分量。即使 `||E||_F` 较大，若 `EL_g` 较小，输出仍可稳定；反之，较小的张量误差也可能沿高增益方向传播。这个事实不能推出未观察真实 E 的谱性质。

### 2.3 必须单列 BF16 差分舍入

令 `b(v)=BF16(v)` 后再以实数解释其表示值。原版和压缩版线性支路差为

\[
b(\Delta U-E)-b(\Delta U)=-E+R_{\rm diff},
\]

其中 `R_diff` 正是两次差分舍入的差与 E 的组合，不需要可微性假设。若其余运算仍理想，

\[
\delta Y=H\{E L_g+R_{\rm diff}A_0\}.
\]

实际 FP32 相减、矩阵乘法、kernel 以及最终 BF16 输出另有有限精度缺陷；可逐算子加减定义，不能隐藏进“精确线性传播”的措辞。特别是源码将 INT8 code×BF16 scale 直接解码到 FP32 差分，不应先补一次 BF16 anchor cast 来套用某个简化公式。

### 2.4 这里没有发生的事情

保护旧 u0 的 P 并不是让 P 感知量化缺陷。它保护了既有拟合条件。若未来改成 FFN decoded-P，`g` 和 Coeff 也会变化，需重新推导；不能原封不动沿用此式或借 attention 的线性 ridge 恒等式。当前联合评测应保持用户指定的既有 u0-only 语义。

## 3. Attention：让探针看到实际解码底座

对一个 head，当前基础输出为

\[
B_s=(1-\rho_a)S_s+\rho_a\mu_s+\widehat C_aD_s,
\]

其中 S_s 为当前路由稀疏结果，`μ_s,D_s` 为当前 V 的统计与标准差缩放，旧 C 是标准化的历史补偿。保留旧 A31，并构造 `X=[1,phi_s−A_a]∈R^(N×32)`。固定代码使用 `α=6.4`，包括常数列都受正则化；这里不把它等同于“中心化后不惩罚截距”的方法。

令 `Y_P` 为当前 P 对完整 K/V 的原生 attention 输出：

\[
\Gamma=(X_P^\top X_P+\alpha I)^{-1}X_P^\top(Y_P-PB_s),
\quad K=X(X_P^\top X_P+\alpha I)^{-1}X_P^\top.
\]

P 覆写前 `Yhat=B_s+K(Y_P−PB_s)`。固定当前输入时，C 压缩不改变当前 S、μ、D、phi、旧 A 和 rho，所以只使 `δB=E_CD_s`。**若拟合也读取同一个 decoded B**，

\[
\delta\Gamma=-(X_P^\top X_P+\alpha I)^{-1}X_P^\top P\delta B,
\]

\[
\boxed{\delta Y=H(I-KP)E_CD_s.}
\]

若 P 拟合强行读取原始 C sidecar，而其余行用相同解码码字，则此处不产生 `−KPδB`，固定输入差为 `H E_CD_s`。因此，“同一码字，仅替换 P 接口”可隔离这个结构效应。硬覆写在两种配置都存在，不能将差异归于有没有当前原生 P。

### 3.1 为什么不是普遍收缩

一个甚至不需要特征外推的例子是 `N=100,p=1`，只用常数特征（其余列均为零），采用相同 `α=6.4`。则 `K=1_N/7.4`。令 δB 只在探针行等于 1，其余行均为 0：

\[
H\delta B=0,\qquad
H(I-KP)\delta B=[0,-1/7.4,\ldots,-1/7.4]^\top.
\]

其 Frobenius 范数为 `sqrt(99)/7.4≈1.345`，大于原始缺陷范数 1。探针之外原本没有压缩误差，恢复器却把探针上的缺陷扩散到其他行。这是一般 ridge 读出的简单反例，不声称真实 FFNDS 码字缺陷呈现此形状。它排除“让 P 看见码字缺陷必然不差”的无条件表述。真实结果需要给特征几何、误差与任务的证据。

## 4. 从存储失真转到读出失真

固定输入下，FFN 的自然失真是

\[
\mathcal D_F(E)=\|HEL_g\|_F^2
=\operatorname{tr}(E^\top H E L_gL_g^\top),
\]

attention 的自然失真是

\[
\mathcal D_A(E_C)=\|H(I-KP)E_CD_s\|_F^2.
\]

它们将 row/observer 几何与 channel/readout 几何区分开。普通 `||E||_F²` 与这两种代价只有在额外等距或各向同性条件下才可互换。拟合器本身随输入或表示改变时，应比较完整实际输出而非固定旧 K、g 偷换目标。

这些式子可用来解释和构造字段/分组精度分配，却不是本轮已实现的全新 codec。若要把读出加权压缩变成贡献，应在同字节、同构建成本下与普通量化/低秩缓存比较，并评估这种局部度量是否比原始 MSE 更能预测闭环误差。

## 5. 联合闭环不等于局部误差相加

把完整模型含模块间状态的映射写为 `Fθ`，求解器完整状态写为 `s_t`。不同 codec 首先改变某个模块输出，继而改变下游输入与下一步状态：

\[
s_{t+1}=\Psi_t(s_t,F_\theta(s_t;c,\mathcal C_t)),
\qquad \mathcal C_{t+1}=\mathcal U_t(s_t,\mathcal C_t).
\]

`c` 含条件，缓存状态 `C_t` 含原生锚点/码字及接口。这里的 Ψ 包含实际 scheduler 历史和 cast；不能只以当前 latent 代替完整状态。两种压缩同时打开后，FFN 当前 U 和 attention 当前 X、K 都可能改变，所以前两节的固定输入比较只是分解闭环的一部分。

若有四格完整视频指标 `M_ab`，`a` 表示 u0 codec、`b` 表示 attention codec/interface，则

\[
I_M=M_{11}-M_{10}-M_{01}+M_{00}
\]

在这个明确指标上定义交互，而非给所有误差对象定义统一“相消系数”。其因果解释需要四格输入、执行、随机种子及其余条件一致；如果只用了不同轨迹上的层内统计，不能称隔离了压缩机制。即使交互为零，主效应也可能有害；即使交互有利，最终方法也未必达到预设质量范围。

## 6. 与先行工作的条件区别

SparsePR 已以当前原生 P 做 affine/ridge 残差重建；CacheQuant 已拆缓存与量化误差；SVDQuant/ERQ/ResCom 已用高精度、低秩或回归处理量化缺陷。这里可解释的条件差别是：旧完整状态在复用时不可得、当前可支付观测只有少量输出、表示和恢复接口决定哪些缺陷进入拟合。它支持更精确的科研问题，不足以独立建立首创或最终性能。版本、作者实现核查和贡献边界见 [主报告](README.md)。

## 7. 小型合成数值核验

[verify_mechanism.py](verify_mechanism.py) 以固定 seed 20261130 构造小矩阵。FFN 用同一原生 P sidecar 分别重算两次既有 GLS/gain/coeff 读出；attention 分别用未扰动和扰动底座重算 ridge，然后将输出之差与上文单独计算的扰动算子比较。没有模型门、搜索或参数网格。

在本目录运行：

```bash
python verify_mechanism.py --output MECHANISM_CERTIFICATES.json
```

本次 Python 3.12.14 / NumPy 2.3.5 的 [结果](MECHANISM_CERTIFICATES.json)：

| 检查 | 合成尺寸 | 最大绝对恒等式残差 |
|---|---|---:|
| FFN protected-P，分别重算读出 | 19 token × 7 通道，5 选中通道，rank 3，P4 | 6.95e−16 |
| attention decoded-P，分别重算 ridge | 23 token × 6 通道，4 特征，P5 | 7.10e−16 |
| 常数特征非收缩反例 | 100 token，P1，α=6.4 | 0 |

FFN 的 P base/q/x/target/gain/coeff 在两次计算中逐值一致，两种模块最终 P 输出差均为零。反例的输入缺陷范数为 1，P 外输入缺陷为 0，恢复后的输出差范数为 1.3445776177。

**这些是 synthetic FP64 恒等式见证。** 它们没有使用真实 Wan 张量，没有执行量化 codec、BF16/FP32 cast、solver、VAE 或视频生成，不验证当前模型中的缺陷分布或最终效果。证书保存脚本 SHA256 与这些范围标记；实数证明的条件仍以上文为准。
