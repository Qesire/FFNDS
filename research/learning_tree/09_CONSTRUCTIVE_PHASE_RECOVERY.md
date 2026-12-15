# RoPE 聚合之后怎样恢复读取：从相位联合矩到正权块求积

本稿给出可实现的数学构造。所有误差数值均来自独立 CPU、Float64 合成见证；没有读取 H3/Wan 权重，没有运行原生注意力内核或 GPU 计时。方法组合的研究新颖性仍需与实际注意力工作逐项比较。

## 1. 要压缩的对象是一个带 value 标记的测度

固定某次去噪调用、某层、某个 head。先沿原实现产生经过原 Q/K norm 和 RoPE 的向量，记为

\[
\widetilde q_i=R(p_i)q_i,\qquad
\widetilde k_j=R(p_j)k_j.
\]

这里的 \(p_i,p_j\) 使用模型原来的位置生成函数；媒体时间、声道、文本索引、参考角色与硬件地址分别保存。\(q,k\) 是归一化后的完整原维向量。对 H3，不能在这个定义前擅自缩短 RMSNorm 维数。

选一个共同旋转基 \(R(a)\)，定义

\[
y_i=R(a)^\top\widetilde q_i/\sqrt d,
\qquad x_j=R(a)^\top\widetilde k_j.
\]

那么 \(\ell_{ij}=y_i^\top x_j\)。原来的 \(1/\sqrt d\) 已包含在 \(y_i\) 中。

对于可见来源集合 \(B\)，定义带标记的离散测度

\[
\mu_B=\sum_{j\in B}w_j\delta_{(x_j,v_j)}.
\]

通常 \(w_j=1\)。固定的 multiplicity 或 query 无关偏置可以写入正权 \(w_j\)；query 相关 mask 或偏置则必须显式处理，不能默认被一个公共测度吸收。

attention 真正读取的是两项：

\[
Z_B(y)=\int e^{y^\top x}\,d\mu_B,
\qquad
U_B(y)=\int e^{y^\top x}v\,d\mu_B.
\]

因此，全序列输出为

\[
o(y)=\frac{\sum_B U_B(y)}{\sum_B Z_B(y)}.
\]

从这里可以选择不同的压缩目标：匹配某个 query 的 \((Z,U)\)，在一组 query 上匹配它们，或者同时匹配指定方向的导数。原 token 逐个恢复只是其中一种实现。

## 2. 相位怎样恢复：先区分两种操作

### 2.1 同时改变 Q/K 的公共坐标系，点积严格保持

对所有参与本次读取的向量应用同一个 \(R(a)^\top\)，有

\[
(R(a)^\top\widetilde q_i)^\top
(R(a)^\top\widetilde k_j)
=\widetilde q_i^\top\widetilde k_j.
\]

原相对相位仍在 \(x_j\) 中。这个操作可用于数值条件、共享局部坐标或矩展开；它自身没有减少需要保存的信息。

### 2.2 逐 token 去旋转后求内容均值，需要保留相位—内容联合量

逐 token 去旋转得到 \(k_j=R(p_j)^\top\widetilde k_j\)。若仅保存 \(\bar k_B\)，再让它采用中心位置 \(a\)，一般恢复不出原块的旋转后均值。

把每个旋转平面的两维写成复数 \(k_{jr}^{\mathbb C}\)，令原 RoPE 的相位为 \(\phi_r(p)\)，那么公共坐标系中的键为

\[
x_{jr}^{\mathbb C}
=e^{i[\phi_r(p_j)-\phi_r(a)]}k_{jr}^{\mathbb C}.
\]

应保存的第一阶联合矩是

\[
F_{B,r}
=\frac{1}{W_B}\sum_{j\in B}
w_j e^{i\Delta\phi_{jr}}k_{jr}^{\mathbb C},
\qquad W_B=\sum_jw_j.
\]

它直接恢复 \(E_B[x_r]\)，进而精确恢复每个 query 的平均 logit。这里使用的是实际相位差；只有相位对坐标是线性的，才可以把它改写为 \(\omega_r^\top(p_j-a)\)。

若把它近似成“几何相位均值 × 内容均值”，舍去的恰好是相位与内容的相关项：

\[
F_{B,r}=g_{B,r}\bar k_{B,r}+C_{B,r},
\]

\[
g_{B,r}=E_B[e^{i\Delta\phi_r}],\qquad
C_{B,r}=E_B[(e^{i\Delta\phi_r}-g_{B,r})(k_r-\bar k_r)].
\]

由 Cauchy–Schwarz，

\[
|C_{B,r}|\le
\sqrt{(1-|g_{B,r}|^2)E_B|k_r-\bar k_r|^2}.
\]

**因此可以实现两种不同等级的恢复：**直接统计 \(F_{B,r}\)；或者用几何因子加内容均值，并用上式识别相关项不可忽略的块，在这些块保留 \(C_{B,r}\) 或提高表示阶数。

一个反例：两点相位为 \(0,\pi\)，未旋转内容为 \(1,-1\)。相位均值和内容均值均为零，但联合矩为 \(1\)。独立保存两种均值仍然丢掉了全部信号。

### 2.3 第一阶相位恢复正确，也可能不足以恢复 attention

\(F_{B,r}\) 就是旋转后 key 均值的另一表示。其相消可能是完全正确的一阶统计，问题发生在用这一阶统计代替指数读取时。

取两个旋转后键 \(x_1=1,x_2=-1\)，value 为 \(v_1=1,v_2=-1\)，query 为 \(y=a\)：

\[
\bar x=0,\quad Z=2\cosh a,\quad U=2\sinh a,
\quad o=\tanh a.
\]

当 \(a=2\)，真实输出为 \(0.96402758\)，均值池化输出为零。相消并没有证明该块可删；它说明需要方差和 key–value 关联，或者需要保留足以重现该分布的少数原支持点。

若这两种键各重复 32 次，则原 64 点可用两个原 token 代表、各赋权 32，严格恢复所有 query 的 \((Z,U)\)。通用 kernel 可在这两个点的 logit 上加 \(\log32\)；原模型其他地方仍保留 64 行状态。

## 3. 原生几何提供可计算的几何矩

对于等间距的原生坐标块，且某旋转平面相位为 \(\omega^\top p\)，几何因子可以解析计算。

设块的每个轴有 \(n_a\) 点、间距 \(\Delta_a\)，以几何中心为原点，令 \(\theta_a=\omega_a\Delta_a\)。均匀权重下

\[
g_B(\omega)
=\prod_a\frac{\sin(n_a\theta_a/2)}{n_a\sin(\theta_a/2)},
\]

分母接近零时按连续极限或稳定的 sinc 比值计算。这是有限等比和，不是将原位置改成中心位置。

视频 \(4^3\) 的三个轴产生三个因子；音频一条 64 点时间线产生一个因子。左右声道分别使用各自实际坐标和角色。文本是否等间距、媒体起点如何依赖前缀长度，都由原位置生成实现决定。

若块内内容在一个平面上为常量 \(k_r\)，那么 \(F_{B,r}=k_r g_B\) 是精确的。若内容由低阶多项式或其他已知基函数表示，所需的联合矩可由相应加权几何和恢复，例如

\[
E_B[p^\alpha e^{i\omega^\top p}]
=i^{-|\alpha|}\partial_\omega^\alpha g_B(\omega).
\]

这是“内容近似 + 精确几何作用”的一种具体分解。内容与几何的关联通过基系数和加权矩保留。下一节继续处理指数非线性。

## 4. 功能稳定应匹配哪些量？

设压缩后的总量为 \(\widehat Z=Z+\delta Z\)、\(\widehat U=U+\delta U\)。则有严格误差恒等式

\[
\widehat o-o=\frac{\delta U-o\,\delta Z}{Z+\delta Z}.
\]

本节固定一个 head。令 \(W_O^{(h)}\) 为完整输出投影中该 head 对应的列块，并定义真实写回映射 \(G=\operatorname{Diag}(g)W_O^{(h)}\)，

\[
G(\widehat o-o)
=\frac{G\delta U-(Go)\delta Z}{Z+\delta Z}.
\]

这给出具体的恢复目标：尾部补回一份分母质量和一份携带 value 的分子，评估两者合成的写回误差。尾部只有一个“重要性分数”时，尚未定义完整恢复。

对固定 keys/values，指数族恒等式进一步给出

\[
\nabla_y\log Z=E_\pi[x],\qquad
\nabla_y^2\log Z=\operatorname{Cov}_\pi(x),
\]

\[
D_y o=\operatorname{Cov}_\pi(v,x).
\]

因而：块质量对应 \(Z\)，输出对应 \(U\)，query 响应对应 key–value 交叉矩。只匹配当前输出，通常没有同时匹配响应。

若扰动来自某个原生音频或视频方向 \(\eta\)，并使 \(y,x_j,v_j\) 都可能变化，则

\[
D_\eta\ell_j=(D_\eta y)^\top x_j+y^\top D_\eta x_j,
\]

\[
D_\eta Z=\sum_jw_je^{\ell_j}D_\eta\ell_j,
\]

\[
D_\eta U=\sum_jw_je^{\ell_j}
\bigl[D_\eta v_j+v_jD_\eta\ell_j\bigr].
\]

在这些式子里，源模态身份通过 \(D_\eta x_j,D_\eta v_j\) 进入。匹配 query 导数并不自动匹配源模态扰动；可以把指定源方向的这两项也作为需要保存的特征。

## 5. 构造一：围绕 query 锚点的正二阶恢复

这一构造可以直接实现为“精算少量 query 锚点，再用其加权矩服务邻近 query”。几何锚点 \(a\) 是共同坐标系；本节的 \(y_0\) 是查询函数展开点，两者作用不同。

### 5.1 在锚点上精算哪些统计？

对每个块先计算

\[
Z_0=\sum_jw_je^{y_0^\top x_j},\qquad
\pi_j^0=\frac{w_je^{y_0^\top x_j}}{Z_0}.
\]

记

\[
\mu=E_0[x],\quad h_j=x_j-\mu,\quad \nu=E_0[v],
\]

\[
\Sigma=E_0[h h^\top],\quad
C=E_0[v h^\top],\quad
T=E_0[v\otimes h\otimes h].
\]

这里 \(E_0[h]=0\)，所以 \(C=E_0[(v-\nu)h^\top]\)。令待计算 query 为 \(y=y_0+\Delta\)。精确关系是

\[
Z(y)=Z_0e^{\Delta^\top\mu}
E_0[e^{\Delta^\top h}],
\]

\[
U(y)=Z_0e^{\Delta^\top\mu}
E_0[v e^{\Delta^\top h}].
\]

### 5.2 用正多项式近似，而不是直接丢弃方差

选择 \(P_2(t)=1+t+t^2/2>0\)，得到

\[
\widehat Z_2
=Z_0e^{\Delta^\top\mu}
\left(1+\tfrac12\Delta^\top\Sigma\Delta\right),
\]

\[
\widehat U_2
=Z_0e^{\Delta^\top\mu}
\left(\nu+C\Delta+\tfrac12T[\Delta,\Delta]\right).
\]

这两项对应的完整逐 token 正权为 \(e^{\Delta^\top\mu}w_je^{y_0^\top x_j}P_2(\Delta^\top h_j)\)。其中 \(e^{\Delta^\top\mu}\) 随来源块变化，跨块合并的分母与分子都必须保留；它只在单块输出比值中相消。因此分母始终为正，块输出保持在原 values 的凸包内。\(\Delta=0\) 时，输出和前两阶 query 读取导数都与原函数一致。

若只存 \(\nu\) 与 \(\Sigma\)，就丢失了 \(C\) 和 \(T\)；分母恢复准确也不足以恢复 value 选择。若采用 Gaussian 累积量闭合 \(Z\approx Z_0 e^{\Delta^\top\mu+\frac12\Delta^\top\Sigma\Delta}\)，还必须为 \(U\) 指定一致闭合；简单使用 \(\nu+C\Delta\) 会在较大 \(\Delta\) 下越出原 value 凸包。

正性只保证概率与输出范围，仍需要检查响应结构。在前述 \(x=v=\pm1\) 例子中，以零为锚点，

\[
\widehat o_2(y)=\frac{y}{1+y^2/2},\qquad
\widehat o_2'(y)=\frac{1-y^2/2}{(1+y^2/2)^2}.
\]

当 \(|y|>\sqrt2\) 时，该导数为负；真实 \(\tanh(y)\) 的导数始终为正。因此二阶近似应采用局部信赖域，不能把正权和凸包性质扩写成全域功能稳定。

### 5.3 明确可计算的余项

如果 \(|\Delta^\top h_j|\le r\)，则

\[
|e^t-P_2(t)|\le e^r|t|^3/6.
\]

于是

\[
|Z-\widehat Z_2|
\le Z_0e^{\Delta^\top\mu}\frac{e^r}{6}
E_0|\Delta^\top h|^3,
\]

\[
\|U-\widehat U_2\|
\le Z_0e^{\Delta^\top\mu}\frac{e^r}{6}
E_0[\|v\||\Delta^\top h|^3].
\]

由 Jensen，\(E_0 e^{\Delta^\top h}\ge1\)，可进一步得到相对分母误差界。矩近似的可信范围由实际 logit 偏移决定，块的空间尺寸只是一种间接信号。

### 5.4 如何减少统计量维数？

若 query 偏移主要在 \(r_q\) 维正交基 \(P\) 中，写 \(\Delta=Pz+\Delta_\perp\)，只保存 \(s_j=P^\top h_j\) 的矩。被忽略的逐点 logit 项为

\[
\epsilon_j=\Delta_\perp^\top h_j,
\qquad
|\epsilon_j|\le\|\Delta_\perp\|\|h_j\|.
\]

它在指数中的影响满足 \(e^{-\epsilon}\le e^{\epsilon_j}\le e^\epsilon\)；可与二阶余项分别计入。低维基是对实际 query 家族的近似，不能仅凭 key PCA 能量宣布充分。

每个块、每个锚点的二阶标记矩容量约为

\[
(1+d_v)\left(1+r_q+\frac{r_q(r_q+1)}2\right)
\]

个标量，另加中心、基、log \(Z_0\) 等。构建包含所有 token 的扫描与 value–矩乘法，多个 query 重用时才可能摊薄。每个 query 仍要做中心点积、低维投影和标记矩收缩。

**可执行策略：**每个 head/调用选少量实际 query 锚点；精算其块统计；按 logit 偏移信赖域分配 query；域外使用更多锚点、更细分组或精确原块。全部 K/V 改变后，统计也必须更新。

## 6. 构造二：正权原 token 求积，直接恢复读取函数与响应

### 6.1 给需要保持的功能选择有限特征

对每个原 token 定义 \(\Phi_j\in\mathbb R^M\)，例如：

- 常数 \(1\)，保留原质量与 multiplicity；
- 在若干 query 锚点上的 \(e^{y_a^\top x_j}\) 与 \(e^{y_a^\top x_j}L v_j\)；
- 沿有限 query 方向的导数特征；
- 沿指定原生音画扰动的 \(e^{\ell_j}D_\eta\ell_j\) 和 \(e^{\ell_j}(L D_\eta v_j+L v_jD_\eta\ell_j)\)。

\(L\) 可以是恒等映射，也可以是明确报告的下游观测投影。使用后者时，只宣称保持相应观测；没有匹配的 value 方向仍需要误差评价。

寻找原索引子集 \(S\subseteq B\) 与正权 \(\lambda_j\)，满足

\[
\sum_{j\in S}\lambda_j\Phi_j
=\sum_{j\in B}w_j\Phi_j.
\]

这使用有限特征测度的正权求积结构。Bayer–Teichmann 的 Corollary 2 允许任意有限可积特征映射，并把支持点保留在原支持集合中；并不限于多项式。[原文 v2，Corollary 2](https://arxiv.org/pdf/math/0502473)

### 6.2 有一个直接的确定性消点算法

把各 \(\Phi_j\) 排成列矩阵 \(F\)，从原正权 \(w\) 开始。当活跃列多于 \(\operatorname{rank}F\) 时，找到零空间方向 \(d\ne0\)，满足 \(Fd=0\)。常数特征使 \(\sum_jd_j=0\)，因此 \(d\) 有正负两种分量。

令

\[
\alpha=\min_{d_j>0}\frac{w_j}{d_j},\qquad
w\leftarrow w-\alpha d.
\]

全部权重保持非负，至少一个权重变成零，而 \(Fw\) 完全保持。重复后最多保留 \(\operatorname{rank}F\) 个点。数值实现使用稳定 QR/SVD，并检查特征残差和非负性。

### 6.3 在线怎样使用这些点？

对代表 token 使用原来的旋转后 K、原 V、原身份和位置，计算

\[
\widehat Z_B(y)=\sum_{j\in S}\lambda_je^{y^\top x_j},\qquad
\widehat U_B(y)=\sum_{j\in S}\lambda_je^{y^\top x_j}v_j.
\]

等价的 kernel 接口是在这些代表点的 logit 上加入 \(\log\lambda_j\)。不为它们分配新的 RoPE 位置，不重新归一化 Q/K，也不先把每块各自 softmax 再平均。

当代表点与正权在所讨论的 query 域内固定时，\(\log\widehat Z(y)\) 仍是凸函数，且

\[
\nabla_y^2\log\widehat Z
=\operatorname{Cov}_{\widehat\pi}(x)\succeq0.
\]

若 \(v=x\)，有 \(\widehat o=\nabla_y\log\widehat Z\)，其 Jacobian 半正定。在一维例子中，这保留了全域单调结构；它比一般正多项式核更强。对于任意 \(v\)，保留的是正凸组合及交叉 covariance 公式，不能由此推得输出单调。若权重或支持随 query 在线改变，还需计入它们的导数与切换效应。

这些点在 attention 读取接口中代表一个来源测度；原模型在下一层需要的各行隐藏态仍按原身份存在。求积不等于删除模型状态。

### 6.4 为什么这比“保住当前输出”更进一步？

把指定方向的导数列加入 \(F\)，就会在对应锚点保住这些局部响应。一次构造只匹配了输出与 query 导数时，源模态响应可以发生显著偏差；本稿数值见证对此给出正反例。

若在信赖域内固定代表集合和权重，方向特征直接给出该局部分支的响应约束。实际推理若重新选择代表点、重估权重，应另外检查选择切换带来的有限变化，不能把固定集合的导数当作整个动态策略的导数。

### 6.5 成本和有效维数决定是否有用

存在一个稀疏正权表示，并不意味着每个 64-token 块都可有效压缩。若要在 \(r_q\) 维 query 空间上完整保持二阶标量矩和 \(s_v\) 维 value 观测矩，特征数约为

\[
M=(1+s_v)\left(1+r_q+\frac{r_q(r_q+1)}2\right).
\]

例如 \(r_q=4,s_v=4\) 时 \(M=75\)，对 64 个点没有普遍压缩保证。若指数倾斜后的特征没有包含原质量常数，还要另加至多一项质量约束。可能的落点是更大的远距尾部集合、更少但明确的功能方向、实际低 rank 的特征，或允许受控特征残差的近似求积。

这里匹配的是所选有限特征。若要求在一个开放 query 域中精确匹配全部 \(Z(y)\)，互异的指数函数一般线性无关；沿一个能区分所有 keys 的方向就可得到一维指数和的唯一性。因此任意块不能凭有限矩普遍缩成少数点而仍对所有 query 完全相同。可用的空间来自重复/等价 keys、受限 query 家族以及明确的近似误差目标。

在线构建还包含特征扫描、秩分解或约束拟合。候选需要比较代表点读取节省是否覆盖这些成本；若每次调用都从零执行昂贵消点算法，它可能只适合建立数学上限与离线老师。

## 7. 构造三：少数活跃旋转平面上的谐波恢复

这条路线展示怎样处理相位跨过很多周期的块，而不把“相位差小”作为前提。

先考虑一个旋转平面，块内未旋转 key 内容为常量，query 给出的 logit 可写为

\[
\ell_j=\rho\cos(\theta_j-\psi).
\]

NIST DLMF 的 Jacobi–Anger 展开给出

\[
e^{\rho\cos\theta}
=\sum_{m=-\infty}^{\infty}I_m(\rho)e^{im\theta}.
\]

[DLMF 10.35.1–2](https://dlmf.nist.gov/10.35)

预存原位置上的谐波矩

\[
G_m=\sum_jw_je^{im\theta_j},\qquad
H_m=\sum_jw_jv_je^{im\theta_j}.
\]

即可恢复

\[
Z=\sum_m I_m(\rho)e^{-im\psi}G_m,
\qquad
U=\sum_m I_m(\rho)e^{-im\psi}H_m.
\]

这显式保留了原坐标怎样作用于读取。\(G_m\) 保几何与质量，\(H_m\) 保 value 和位置的关联。即使 \(G_1\) 抵消，\(G_0\) 与更高谐波仍然可以产生很大的分母和非零输出。

截断到 \(|m|\le M\)，对 \(\rho\ge0\) 有

\[
|Z-Z_M|\le2W_B\sum_{m>M}I_m(\rho),
\]

\[
\|U-U_M\|\le2W_BV_{\max}\sum_{m>M}I_m(\rho).
\]

原相位频率可以很高；误差主要受需要保留的谐波阶数与 logit 振幅影响。但一般多平面、变化内容会产生多重谐波和内容相关系数，数量可能迅速增加。它更适合作为少数活跃平面、可分离内容或低秩谐波张量假设下的分支，而不是直接宣称适用于完整 H3 head。

截断 Fourier 和可能产生负值。一个直接的正性修复是用 Fejér/Cesàro 系数

\[
\widehat f_M(\theta)
=\sum_{|m|\le M}
\left(1-\frac{|m|}{M+1}\right)
I_m(\rho)e^{im\theta}.
\]

它等于原正函数与非负 Fejér 核的归一化卷积，故仍为正。相同的 \(G_m,H_m\) 仍可使用，只需改变系数。逐点误差可用

\[
2\sum_{m=1}^{M}\frac{m}{M+1}I_m(\rho)
+2\sum_{m>M}I_m(\rho)
\]

控制，再乘 \(W_B\) 或 \(W_BV_{\max}\) 得到 \(Z/U\) 界。代价是相位平滑及更慢的逼近；原音画功能是否允许这种平滑需要单独检验。正权原支持求积则保留所选来源的原 phase，而不引入这层平滑。

### 二阶恢复为什么会出现频率和与频率差？

写复数键 \(x_r=e^{i\Delta\phi_r}k_r\)。恢复真实 logit 二阶矩，需要两类量：

\[
C^-_{rs}=E[x_r\overline{x_s}]
=E[e^{i(\Delta\phi_r-\Delta\phi_s)}k_r\overline{k_s}],
\]

\[
C^+_{rs}=E[x_rx_s]
=E[e^{i(\Delta\phi_r+\Delta\phi_s)}k_rk_s].
\]

如果 \(\ell=\operatorname{Re}\sum_r\overline{u_r}x_r\)，则

\[
E[\ell^2]
=\tfrac12\operatorname{Re}\sum_{r,s}
\left(\overline{u_r}u_sC^-_{rs}
+\overline{u_r}\,\overline{u_s}C^+_{rs}\right).
\]

复数 covariance 与 pseudo-covariance 都要保留；直接使用实坐标矩可以避免漏项。更高阶指数恢复会产生更高阶的频率组合，这解释了为什么仅恢复原单频均值通常不够。

## 8. 单流多模态怎样合并这些恢复？

将条件、左声道、右声道、视频等原来源分别保留测度标签。每个来源可以采用不同的精确/近似表示，但最后统一归约：

\[
Z=Z_C+Z_{A_L}+Z_{A_R}+Z_V,
\qquad
U=U_C+U_{A_L}+U_{A_R}+U_V.
\]

所有 token 的份额仍由同一个分母决定。比如视频尾部质量低估后，音频份额会被动提高；保留全部音频边也不能自动防止这种偏移。相应解决方案是恢复被近似部分的 \(Z\) 和 \(U\)，并在目标误差中保留 \(\delta U-o\delta Z\) 的耦合。

前述两点视频例在 \(y=2\) 时有 \(Z_V=2\cosh2\)。再加一个 logit 为零的音频来源，\(Z_A=1\)。真实音频份额为 \(1/(1+2\cosh2)\approx0.1173\)；把视频键均值压成零、仅恢复 count=2 时，音频份额变成 \(1/3\)，约放大 2.84 倍。音频边完全保留，错误仍由视频块的分母恢复传入。这是需要恢复高阶读取统计的直接多模态后果。

对重要模态功能，可以匹配一组原生方向 \(\eta_s\) 的 \((D_{\eta_s}Z,D_{\eta_s}U)\)。这比只为某模态预留若干块更具体：被保护的是它在当前切口能够引起的变化。

这些局部响应仍需要后续主干与 decoder 来解释。完整音画功能可由实际后缀的有限干预定义；其低秩读出可以决定需要保留哪些 value/方向特征，但必须测量该读出的成本和适用范围。

block 的 \((Z,U)\) 可以对不相交来源直接相加。这种可组合性允许建立原生几何的层次树：细节点精算，远处节点用矩或求积表示，最后采用同一个稳定在线 softmax 归约。层次的每个节点都代表原 token 集合，而非重写原模型位置。

接入块稀疏注意力时，令 \(\mathcal E\) 为精算块，直接执行

\[
(Z,U)=\sum_{B\in\mathcal E}(Z_B,U_B)
+\sum_{B\notin\mathcal E}(\widehat Z_B,\widehat U_B).
\]

或者先计算全部粗摘要，再把精算块的粗贡献替换为精确贡献。两种写法都要避免重复计算同一来源质量。若每块有 \(b\) 个 token、尾块用 \(s\) 个代表点、精算块比例为 \(\rho\)，仅交互数量的相对规模约为

\[
\rho+(1-\rho)\frac{s}{b}.
\]

这尚未包含特征构建、选点、路由、打包和恢复成本。代表点必须跨尾块紧凑打包，不能重新 pad 成每块 \(b\) 行后仍按满 tile 执行，否则这些算术节省不会转为相应执行节省。

### 来源份额可以保护一整个可调读取族

给每个原来源 $m$ 的所有 logits 加一个偏置 $\lambda_m$，同时固定当前 Q/K/V，则

$$
o(y,\lambda)=\frac{\sum_m e^{\lambda_m}U_m(y)}{\sum_m e^{\lambda_m}Z_m(y)},\qquad
\frac{\partial o}{\partial\lambda_m}=\frac{e^{\lambda_m}[U_m-oZ_m]}{\sum_n e^{\lambda_n}Z_n}.
$$

若在一个原 query 锚点逐来源匹配 $Z_m,U_m$，就同时恢复这个锚点上所有有限 $\lambda$ 的输出，而不仅是零偏置的当前输出。这给来源保护一个直接的构造：在正权求积特征中加入来源指示量

$$
\mathbf1\{m_j=m\}e^{y_a^\top x_j}[1;v_j].
$$

分来源求积时，这些指示已由分组隐含；跨来源共同求积时需显式加入。若只匹配 $Lv_j$，相应结论限定在固定线性读出 $Lo$。它保护的是各来源整体增强或减弱时的竞争关系。实际音画内容变化还会改变 Q/K/V，继续通过前述 $D_\eta Z,D_\eta U$ 特征约束。

### 支持切换怎样保持连续？

设两套近似都代表同一个原来源集合，并在同一个原 query 上给出 $(\widehat Z_1,\widehat U_1)$ 与 $(\widehat Z_2,\widehat U_2)$。选择连续的 $\alpha(\tau)\in[0,1]$，构造

$$
\widehat Z=\alpha\widehat Z_1+(1-\alpha)\widehat Z_2,\qquad
\widehat U=\alpha\widehat U_1+(1-\alpha)\widehat U_2.
$$

只要各分支连续且分母为正，读取随切换参数 $\tau$ 连续。若关心一阶变化，还要保留

$$
\frac{d\widehat Z}{d\tau}=\alpha\widehat Z_1'+(1-\alpha)\widehat Z_2'+\alpha'(\widehat Z_1-\widehat Z_2),
$$

分子同理。让两个近似在公共锚点匹配 $Z/U$，会消除该点由 $\alpha'$ 带来的额外项；同时匹配各自的一阶响应，可以约束邻域的变化。这给重叠时间块、双支持过渡和刷新时的平滑交接提供了具体做法，代价是过渡期间的额外读取。

这里的 $\tau$ 必须说明含义。原位置相位、受控音画内容变化、去噪调用和算法支持切换是不同变量。位置生成器的导数只覆盖其中的相位项；它不能代替事件内容响应。对不相交来源集合则直接相加 $Z/U$，不使用上述针对同一来源集合的混合。

## 9. 原几何、RMSNorm、布局与生命周期的实现约束

### 原 H3 RMSNorm 与温度

若原 norm 为

\[
q=\gamma\odot u/\sqrt{d^{-1}\|u\|^2+\epsilon},
\]

则选取部分旋转对时，应保留

\[
Pq=\frac{P(\gamma\odot u)}{\sqrt{d^{-1}\|u\|^2+\epsilon}}.
\]

不能在缩短后的向量上重算 RMS，再改用 \(1/\sqrt{d'}\)。这会改变所有剩余 logits。对于已生成完整 Q/K 的代理，原分母已经可用；若打算连 Q/K 线性投影一起压缩，取得全维分母的成本本身需要单列。

完整旋转对的坐标选择满足与 RoPE 的自然交换关系；任意低维投影通常没有这一性质。若低维基只服务于已旋转 Q/K 的近似读出，可以明确测量投影误差；若想把它变成新原生 head，则需同时处理旋转表示、learned norm 权重与全维归一化。

H3 源码事实由固定 Diffusers 端口给出：[transformer_minimax_h3.py，7e46c94c](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py)。

### 展平与重排

矩与求积特征是对原逻辑集合的对称求和，双射重排本身不会改变它们。实现顺序应为：

1. 按原实现产生 token、norm、位置和 RoPE；
2. 用原生坐标选出逻辑来源集合，保存原索引；
3. 在这些集合上生成矩或原支持求积；
4. 为 kernel 重排/打包来源和 query，位置及角色映射同步移动；
5. 归约后还原目标行顺序。

新增硬件 padding 不应进入分母；原模型已有 padding 的行为则保持原样。不同 query 具有不同可见集合时，需要按 mask 等价类维护摘要，或在读取时显式纠正。

### 生命周期

统计对象绑定当前 \((去噪调用,层,head,源集合,mask类,位置版本)\)。在同一次 attention 内，多 query 可以共享固定 K/V 的统计。下一层或下一次调用改变 K/V 后，摘要不再自动有效。跨调用复用应另行引入状态预测和误差评价。

训练可以改变 query 家族的有效维数、key–value 联合分布、表示对少数方向的依赖，或学习锚点与代理。冻结骨干时，上述结构已经给出确定性构造与误差接口；是否有低成本低秩解仍需观察。

## 10. 已执行的独立数学见证

脚本：[math_checks.py](assets/phase_recovery/math_checks.py)；结果：[math_checks.json](assets/phase_recovery/math_checks.json)。

| 对象 | 结果 | 说明 |
| --- | --- | --- |
| 公共坐标变换 | 点积最大误差 \(8.88\times10^{-16}\) | 原相对相位保留 |
| 相位—内容联合矩 | 均值误差 \(1.37\times10^{-16}\) | 分开相位均值与内容均值的反例误差为 1 |
| 两点相消 | \(a=2\) 时真实输出 0.9640；均值池化 0；正二阶 0.6667 | 方差恢复有范围；两点正求积精确 |
| \(4^3\) 原生坐标几何因子 | 误差 \(1.43\times10^{-17}\) | 只验证规则网格有限和 |
| 频率和与差的二阶矩 | 误差 \(1.78\times10^{-15}\) | 同时保留 complex covariance 与 pseudo-covariance |
| 正权原支持求积 | 64 点保留 13 点，权重和 64 | 特征 rank 13 的构造例，无速度结论 |
| 求积锚点输出 | 最大误差 \(1.98\times10^{-16}\) | 匹配锚点 \((Z,U)\) |
| 求积 query 导数 | 最大误差 \(8.02\times10^{-17}\) | 匹配 query jets |
| 求积源方向响应 | 补入方向特征后误差 \(1.73\times10^{-17}\) | 只匹配 query jets 时该方向误差为 0.0592 |
| 邻近 query | \(y=y_0+0.1\) 输出误差 \(6.17\times10^{-7}\) | 单个合成局部案例 |
| 单平面谐波恢复 | 12 阶，分母误差 \(1.93\times10^{-10}\)，尾界 \(2.38\times10^{-8}\) | 固定内容、一个活跃旋转平面 |

最有区分力的结果是：相同的锚点输出和 query 导数，仍允许源模态方向响应不同；加入相应方向特征后，可以用原 token 子集和正权精确恢复这一局部响应。这给“功能保护”提供了明确的实现接口。

## 11. 对候选方法的具体建议

首先建立三个可独立比较的版本：

1. **相位联合矩 + 正二阶尾部**：验证第一阶相消、二阶质量、key–value 相关各自解决什么误差，按 logit 偏移而非纯空间距离选择精确块。
2. **原 token 正权求积**：以当前 \((Z,U)\) 和 query 响应作为特征，量化达到给定误差所需的支持数与构建成本。
3. **源方向约束的正权求积或矩恢复**：加入明确的音频→视频、视频→音频、条件中继方向，检验同预算下功能响应是否改善。

把数学存在性、构建时间、代表点读取时间、共同 softmax 归约、来源方向提取、后缀读出成本分别记录。对于每个版本同时报告输出误差、写回误差、指定方向响应误差与总延迟。

这样，文献迁移的贡献落在明确操作上：群表示提供保持相对相位的坐标变换；Fourier 矩保留位置与内容的关联；指数族导数给出需保护的功能统计；正权求积把这些统计变成原 token 子集上的可执行读取；原生几何决定集合与可解析矩，完整计算图决定哪些方向值得保护。


## 13. 条件中继怎样从低维表示走到少算？

只用低维变量表示条件状态，如果仍执行全部条件 attention 与 FFN，非线性成本就仍在。DEIM 的思路是进一步只观测部分实际更新，再恢复其余更新。原论文的出版页说明了这一目标；本节给出可直接核验的插值代数与 H3 迁移。[DEIM 出版页与摘要](https://doi.org/10.1137/090766498)

将 $N_C$ 个条件行、每行 $D$ 维的完整更新按行展平为 $F_C(c,x)\in\mathbb R^{N_C D}$。离线恢复基取 $U\in\mathbb R^{N_C D\times r}$，并令 $U^\top U=I_r$。令 $P_{\mathrm{rows}}\in\{0,1\}^{N_C\times s}$ 为原行索引选择矩阵，用 $P=P_{\mathrm{rows}}\otimes I_D$ 选择 $s$ 个完整条件 query 行的全部输出分量，使 $P^\top U$ 满列秩；这要求 $sD\ge r$，还需检查其最小奇异值。计算

$$
\widehat F_C=U(P^\top U)^\dagger P^\top F_C(c,x).
$$

若原更新恰好属于 $\operatorname{range}(U)$，就严格恢复；其余部分构成基外误差。由于 $U$ 的列正交，观测扰动的恢复放大由 $\|U(P^\top U)^\dagger\|_2=\|(P^\top U)^\dagger\|_2$ 控制；使用未正交化的基时应保留完整恢复算子的范数。原 H3 对每个 query 的 attention 与随后 FFN 可以在完整 K/V 给定时独立求值，所以 $P^\top F_C$ 对应可执行的整行采样。恢复后的状态仍放回原条件行，后续使用原位置产生 K/V。

固定 $U,P$ 时，指定源方向的响应也经过同一个恢复算子。只有相应 $D_\eta F_C$ 也属于 $\operatorname{range}(U)$，才能由这条代数推出该方向响应的精确恢复；仅在当前点重建状态并不足以推出这一点。更换基或观测行时，应另行检验策略切换及后续传播。

这项候选需要分别测量原条件 K/V、选定 query、恢复基应用和刷新成本。基可按后续音画读出的敏感度选择；真实后缀响应决定它保住了什么功能。本文没有把这一代数构造标为已实现的 H3 加速。

## 14. 接回全结构研究谱

24 项机会现已各自补上具体后果、恢复过程和数学结构。先沿 [整模型研究谱](08_FULL_STRUCTURE_RESEARCH_SPECTRUM.md) 找到算子，再选择需要保存的读取函数或状态；完整操作表见 [全结构解法表](https://github.com/Qesire/FFNDS/blob/research/wan-learning-tree/research/learning_tree/09B_FULL_SPECTRUM_SOLUTIONS.md)。

文献在这里提供可迁移的操作：部分求值用于固定入口，原位置映射用于内容复用，核特征与联合矩用于尾部读取，正权求积用于有限功能匹配，经验插值用于动态条件更新。每次迁移都记录原对象、保留的量、可执行过程和真实成本。
