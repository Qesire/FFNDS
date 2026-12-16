# Wan 四步 FFN：在固定恢复族中选择功能更合适的增益

更新：2026-12-16。

本研究保留 `wide8192` 的逐位置锚点、2,560 个 selected 通道、P64 原生观测、核构造、核收缩系数与最终精确覆写，研究 **16 维增益应由什么当前目标决定**。增益变化时，核校正系数同步更新。两种新目标分别使用门后中心化 profile 和末层真实模型预测。

当前对象为 Wan2.2-I2V-A14B 四步蒸馏：832×464、81帧，token 网格21×29×52，N=31,668，D=5,120，FFN 宽度13,824。四步按 high-anchor、high-hit、low-anchor、low-hit 执行，共80个建锚点和80个命中点。`wide8192` 的8,192表示token执行分块行数。[冻结方法](../../METHOD.md)

**实施状态：**新目录中的数学参考与回放接口不等于生产模型接入。当前生产 hook 仍为 `OPEN_BINDING`；旧 `wide8192`/J11 数值路径保持冻结。真实模型质量、GPU时间与显存由后续执行记录建立。

## 1. 比较对象

| arm | 精确改动 | 主要回答的问题 |
|---|---|---|
| **W0** | 原 `wide8192`：80个hit使用原 profile 解 | 直接方法基线 |
| **W1** | 80个hit只改为门后中心化 profile 目标 | 已知 gate 与 LN 结构能否改善现有拟合 |
| **W2** | 其余78个hit保持 W0；两个 layer39 用固定增益线段的真实 terminal 目标选择 | 便宜的真实功能观测能否改善末层恢复 |

首轮保持 BF16 历史与 native attention。原生四步 D4 用于原模型保真度参照；W0本身已经近似 FFN。W1与W2先独立比较，不把上游78处的改动与末层选择捆绑归因。

## 2. 唯一可动对象与三种误差

以下均按行向量约定，固定当前共同 FFN 输入、缓存、权重与逻辑位置。`Q`表示 FFNDS 的增益特征，不是 attention query。

| 量 | 形状 | 来源 |
|---|---|---|
| B | N×D | 原恢复底座 |
| Q | N×r，r=16 | 原 selected 余项与输入差的特征 |
| V | r×D | 固定输出方向 |
| K | N×64 | 原特征到 P64 的核 |
| H | 64×64 | K_PP+M_probe^{-1} |
| T | 64×D | 当前原生 FFN(P)−B_P |
| g | r | 本研究改变其选择目标的增益 |

定义

\[
R(g)=T-Q_P\operatorname{diag}(g)V,\qquad
C(g)=H^{-1}R(g),\qquad \eta=\tfrac12.
\]

原候选为

\[
\widehat Y(g)=B+Q\operatorname{diag}(g)V+\eta K C(g),
\qquad \widehat Y(g)[P]\leftarrow Y^\star[P].
\]

三种误差分开使用：

1. **profile 残差：**R(g)，当前原求解器优化它的 H⁻¹ 加权范数。
2. **实际覆盖前的 P 误差：**E_pre(g)=(I−ηK_PP H⁻¹)R(g)。
3. **最终 P 输出误差：**覆写后恒为零，不能作为增益选择目标。

改变 g 时保持旧 C 不变，会换成另一种恢复族。本分支的所有候选都执行上面的联动关系。[原实际求解与写回](../../tools/ffnds_fourstep/fourstep_hit.py)

### 2.1 有限动作的精确表示

消去 C 后，令 Ψ=Q−ηKH⁻¹Q_P：

\[
\widehat Y(g)=B+\eta KH^{-1}T+\Psi\operatorname{diag}(g)V.
\]

记 Φ 为把 Ψ 的 P 行置零后的矩阵，g₀ 为 W0 的原解，则最终候选之间的实数、cast 前增量为

\[
\boxed{\widehat Y(g_0+\delta g)-\widehat Y(g_0)
=\Phi\operatorname{diag}(\delta g)V.}
\]

raw-FFN 差矩阵的秩至多16；这不是对全 FFN 的低秩假设。若改变 selected、P、η、缓存或核特征，需要重新建立该式。

### 2.2 拟合与写回的 V 是否相同：已核验的来源条件

`fourstep_hit.py` 用 `t["vd"]` 和 `t["vv"]` 求解，用 `t["v"]` 写回。这些字段不能仅凭名称视作同一个矩阵。冻结的 `exact_port.prepare` 明确执行：

```python
t = prep_hit(...)
t["vd"] = t["v"].double()
t["vv"] = t["vd"] @ t["vd"].T
```

其 `native_joint.prep_hit` 又要求导出的 `pack["v"]` 为FP32，并仅搬运到目标device。因此有限值的 `vd` 是同一组FP32数值的精确FP64提升，拟合和写回的输出方向数值相同。历史 `exact_port.py` 的SHA256为 `dde8a2b4eff670c4e59c68f9b45ac5ad2139a1218e5221053e4abaeb383e8c43`，与当前 `fourstep_anchor.SOURCES` 的冻结检查一致；J11的 `_prepare` 只包裹差分kernel，不改变这些字段。[prepare证据](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/research/20261130/partial_int8_joint/evidence/implementation_source/exact_port.py)；[FP32来源检查](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/research/20261130/partial_int8_joint/evidence/implementation_source/native_joint.py)。

第2.1节的共同V与rank≤16因此适用于这套冻结源的实数表示。`vv`的浮点Gram、FP64求解、`gain.float()`、`coeff.float()`及最后BF16输出仍各有数值误差，不使生产代码成为逐bit的仿射映射。生产接入必须验证这组来源关系，而不是只验证字段形状。

若未来修改prepare，使V_fit与V_emit数值不同，则应使用

\[
\Delta\widehat Y=
Q\operatorname{diag}(\Delta g)V_{emit}
-\eta KH^{-1}Q_P\operatorname{diag}(\Delta g)V_{fit},
\qquad \Delta\widehat Y[P]=0.
\]

此时仍只有16个增益参数，但不能将两个输出方向合并；raw差矩阵的一般秩上界变为32。覆盖前的探针误差也多出 `Q_P diag(g)(V_fit−V_emit)`，不能直接复用第2节的简式。若 `vv` 还不等于V_fit的Gram，则原profile正规方程本身也须重审。W2沿一条固定方向的每行2×2表示不依赖共同V，因此仍可使用重新计算的真实方向。

## 3. W1：门后中心化 profile

设当前 post-cross residual 为 X，第i行 FFN外门控为 G_i=diag(a_i)，写回为 X_i+Y_iG_i。定义 Π=I−11ᵀ/D。

LayerNorm 对逐行平移 x→x+c1 保持不变。在后续所有残差读取均先LN、cross-attn norm开启、final head也先LN且无 raw-hidden 旁路的原生结构下，postgate 的逐行常数扰动由最终head消去。故 raw-FFN误差首先可按 e_iG_iΠ 衡量。这是有明确结构依据的局部 surrogate，仍不等于完整轨迹或成片误差。

### 3.1 所有探针共用门控时

令 M_out=GΠG，定义

\[
\mathcal L_1(g)=\operatorname{tr}\bigl(H^{-1}R(g)M_{out}R(g)^T\bigr).
\]

其正规方程为

\[
A=(Q_P^TH^{-1}Q_P)\odot(VM_{out}V^T),
\]

\[
b_a=\sum_p(H^{-1}Q_P)_{pa}(TM_{out}V^T)_{pa},\qquad Ag_G=b.
\]

无需建立 D×D 矩阵：使用 V_w=VGΠ、T_w=TGΠ 的 Gram 即可。W1沿用已存在的 P64 真值，只新增当前 gate 上下文。

### 3.2 逐行门控时，先门控再白化

令 H=LLᵀ。定义按行作用的算子

\[
\mathcal W(E)_p=E_pG_p\Pi.
\]

本分支明确采用的推广目标是

\[
\mathcal L_1(g)=\|L^{-1}\mathcal W(R(g))\|_F^2.
\]

先对每行残差使用真实 gate 并中心化，再进行跨 probe 的 L⁻¹ 白化；这两个操作对不共享的 gate 一般不交换。

设 D_a 的第p行为 Q_pa V_aG_pΠ，将 L⁻¹D_a 展平为设计矩阵的第a列，将 L⁻¹W(T) 展平为目标。便得到明确的16参数最小二乘。共享门控时它退化为上一节的 Hadamard Gram。该推广保持原 C(g) 候选族，不声称是另一个未定义的加权核联合最优解。

### 3.3 保留新度量不可观测方向上的原解

新度量半正定，设计矩阵可能降秩。若展平后的设计和目标为 D_fit、b_fit，使用最小变化解

\[
g_G=g_0+D_{fit}^{\dagger}(b_{fit}-D_{fit}g_0).
\]

它保留 g₀ 在新不可观测零空间中的分量。数值秩与伪逆截断需明确记录；不能把奇异系统任意填零后称为方法本身。零门控使目标无信息时，此规则返回 g₀。

## 4. W2：仅在两处末层选择固定增益线段

每次 hit 的 layer39 后面是逐行输出头，没有本次调用内的跨 token 混合。因此可以在少量非 P 行上额外计算原生 FFN，再使用该行的真实 residual、gate 和 head，获得相同当前入口下的模型预测教师 v_i*，无需补算全部非 P 行。

预先固定 selection rows 与 validation rows：两者互不相交，均不属于 P。selection rows 用于选择，validation rows只报告。实际行号及原(t,h,w)身份在配置/输入记录中固定。

### 4.1 首版只有四个候选

先得到当前 W0 解 g₀ 与 W1 提议 g_G，再固定

\[
g_\alpha=g_0+\alpha(g_G-g_0),\qquad
\alpha\in\{0,\tfrac14,\tfrac12,1\}.
\]

以 selection rows 的真实 terminal 平方误差均值选择；分数相同取最小α。α=0始终包含，实际原路径应直接复用W0输出/系数，避免把代数重算误差当作零动作。

这条规则检验门后 profile 给出的方向是否对真实 terminal 有用，以及应使用多少。它是一维有限候选选择，不应写成已经在完整16维空间找到了全局最优。每个候选的 C(g_α) 都随增益更新。

### 4.2 首版精确目标只需每行2×2 Gram

令 Δg=g_G−g₀，原raw-FFN方向 E_i=(Φ_i⊙Δg)V。写回后

\[
z_i(\alpha)=z_{i0}+\alpha d_i,
\quad z_{i0}=X_i+\widehat Y_i(g_0)G_i,
\quad d_i=E_iG_i.
\]

构造 B_i 的两行为 z_i0Π 与 d_iΠ，c_α=(1,α)ᵀ。将原 final LN 仿射、时间 scale 和输出投影合并为线性读取 A_i，固定偏置合并为 b_i，则实数下

\[
v_i(\alpha)=\frac{c_\alpha^TB_iA_i}
{\sqrt{\epsilon+c_\alpha^TB_iB_i^Tc_\alpha/D}}+b_i.
\]

记

\[
N_i=B_iB_i^T/D,\quad F_i=B_iA_iA_i^TB_i^T,
\quad q_i=B_iA_i(v_i^*-b_i)^T,
\quad s_i=\|v_i^*-b_i\|^2.
\]

取 σ_i(α)=sqrt(ε+c_αᵀN_i c_α)，平方误差为

\[
\ell_i(\alpha)=\frac{c_\alpha^TF_i c_\alpha}{\sigma_i(\alpha)^2}
-\frac{2c_\alpha^Tq_i}{\sigma_i(\alpha)}+s_i.
\]

N_i、F_i均为2×2。这保留有限LN分母，不冻结Jacobian。一般16参数搜索才需要每行17×17表示，首版不为尚未使用的自由度付费。

候选求值只需观测行；确定α后再按原分块方式生成一次全场输出。四个候选不应各自运行一遍全场FFN恢复。额外teacher行、特征构造、head基投影与选择时间均计入运行成本。

## 5. 原计算图和精度决定的有效范围

- **78+2接口：**两个hit各有39个可接下一层self-attention的窗口和1个末层。W2只用后者。高噪末层到下一次混合跨过scheduler与专家切换；低噪末层后没有下一次模型调用。
- **P64的保证是局部的：**共同当前输入下的精确覆写可固定下一层Q_P，不能保证不同自由轨迹上的P一直相同。早层原生 next-reader 仍需要未知的非P原生FFN结果；先归入付费离线诊断。
- **秩结论按轴解释：**raw-FFN候选差矩阵rank≤16。逐行门控可能破坏全场低秩；finite-LN的2维或17维闭包是每行的候选方向闭包。各行基态和分母不同，全场LN后差矩阵没有rank≤17保证。
- **原位置保持：**探针、观测行、历史、gate和head输出共同绑定原token身份与(t,h,w)坐标。存储重排要同步搬运这些字段。FFN隐藏通道编号不等于视频几何。
- **实数与部署分开：**原代码含FP32/BF16差分支路、Float64求解、Float32读出和最终BF16写回。有限LN公式是cast前数学表示；原dtype、融合顺序和批量GEMM形状可能改变舍入。最终候选要有原路径数值控制。
- **上下文直接取得：**W1需要G；W2还需要当前residual或充分中心化状态、真实head参数与观测行原生FFN。当前`hit(u,...)`尚未提供这些接口。实际BF16的LN+Ada后u不适合可靠反演这些状态，生产hook保持`OPEN_BINDING`。
- **四步成本：**每个专家只有一次hit。新观测与选择不能按H3的多次后续调用摊销，应报告完整请求及每hit的构造、读出、选择、写回费用。

## 6. J11归因与早层观测作为后续扩展

当前J11的u0-only量化在共同当前输入、其余缓存固定、P历史精确且g不变时，非P行满足

\[
\Delta\widehat Y=-\varepsilon[A_0-J\operatorname{diag}(g)V],
\quad\varepsilon=\widetilde U_a-U_a.
\]

它适合诊断输入历史误差经何种算子写回，不作为本轮W1/W2之外的新压缩方法。真实代码的BF16/FP32分支另计数值残差。[J11原实现](../../tools/j11/source/u0_int8.py)

若以后将W2用于J11，非P候选分数可能随量化改变，进而改变g。此时完整局部差异还包含选择项：

\[
\Delta\widehat Y=\Phi\operatorname{diag}(\widetilde g-g)V
-\varepsilon[A_0-J\operatorname{diag}(\widetilde g)V].
\]

而且现有J11 `_CachedRows`只接受原P对象或连续slice，任意terminal行需要新读取接口。读取应保留原code×BF16scale的FP32解码及du/dub语义，不能无声增加exact-history副本或提前round解码历史。

早层next-reader、完整16维搜索、learned gain predictor与缓存sidecar均另立实验；它们不属于当前三个arm的默认行为。

## 7. 参考实现与证据

数学参考入口：[reference.py](../../tools/wan_functional_recovery/reference.py)；研究执行入口：[cli.py](../../tools/wan_functional_recovery/cli.py)。这些模块消费明确的观测和上下文，生产模型如何产生输入必须另行绑定。合成数组和离线回放不能标成在线生成收益。

原算式与代码来源：

- [当前主线冻结定义](https://github.com/Qesire/FFNDS/blob/9a282134fc7963ffafc2f7dc63f7061b28323ec7/METHOD.md)。
- [增益、核系数联动与P覆写](https://github.com/Qesire/FFNDS/blob/9a282134fc7963ffafc2f7dc63f7061b28323ec7/tools/ffnds_fourstep/fourstep_hit.py)。
- [原J11输入历史与P侧副本](https://github.com/Qesire/FFNDS/blob/9a282134fc7963ffafc2f7dc63f7061b28323ec7/tools/j11/source/u0_int8.py)。
- [冻结prepare中的同源V与Gram](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/research/20261130/partial_int8_joint/evidence/implementation_source/exact_port.py)；其SHA256与[主线来源检查](../../tools/ffnds_fourstep/fourstep_anchor.py)匹配。
- [本研究提取来源](https://github.com/Qesire/FFNDS/blob/9543ce6ab2326137a198cf697f6fe3c33c2ea702/tools/h3_author_compare/WAN_DISTILL_FFN_TRANSFER.md)。

主张范围是：保留既有恢复表达能力时，当前计算图提供的更合适目标能否在可承担的观测成本下改善四步FFN恢复。数学恒等式、参考实现正确性、在线可执行性、成片质量和真实加速分别记录证据。
