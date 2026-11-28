# FFNDS：核心功能拓扑、恢复后的张量几何与原始40步重设计

2026-11-28，北京时间。证据基线：FFNDS `5765907e020e2c2ac26026710b9288618e6e2919`。对象为当前 BF16 wide8192、high OUT-ABS、low mass-centered OUT-D，以及仓库已有 original40 模型历史。本文用 operator-tensor-analysis、active-abstraction 和 literature-novelty 推进构造；没有新的模型前向、GPU 作业、视频或质量评分。

## 1. 当前最值得推进的两个具体改变

**四步：把缓存编码与线上恢复组成同一个算子，按恢复后及后续模块中的作用误差选择表示。原始40步：在保持逐层观测的适配方案之外，建立以整网 guided flow 为读出的输入响应近似。** 前者已有精确的局部差分恒等式；后者有明确的计算图旁路、有限历史的可辨识条件和完整求解器状态约束。

最近五源实验已经确定了本轮的着力点：staged FFN 的输出一致而速度约0.999倍；联合图变体约0.816倍；r512 FFN、joint64 attention 和联合状态压缩出现质量损失。它们分别提示实现调度、状态维数和任务作用是三个独立对象。此前 joint endpoint Φ48 也没有给出优于独立恢复的结果。本轮因此直接推导新表示如何被当前教师观察、如何经过 FFN 和下一层 attention，未把已有失败变体换名为新机制。[E1]

两个可以进入实现的研究假设为：

1. 保留低噪声 attention 的31维设计特征与质量标量，仅改变128维 C 的存储；让 P64 拟合读取同一种解码后的 C。首先比较全坐标 INT8 与同码字预算的 rank64 BF16。
2. 对真实 original40，先明确双 CFG、15/25 专家段和 UniPC 历史，再比较逐层长复用与整网输入响应。整网方案的候选是当前 latent／实际模型时间驱动的向量割线响应，不能把“预测最终输出”本身作为新颖性主张。

## 2. 用功能关系缩减计算图

固定去噪步 s、层 ℓ、CFG 分支 b；p=(f,y,x) 是视频 latent 时空位置，h 是 attention head，i 是通道。去噪步、视频帧和程序执行时间是三种轴。当前真实形状 N=31668、d=5120、40 heads、每头128、40层、FFN隐藏13824、selected FFN通道2560；wide8192 为 FFN hit 的执行行块上限。

| 功能 | 当前机制 | 必须保留的信息边 | 可改变的对象 |
|---|---|---|---|
| 跨位置交互 | self-attention | 当前全位置 K/V → 每条原生 P query | selected支持、交互近似、整网旁路边界 |
| 逐位置响应 | Wo、gate、residual、cross、LN、FFN | 当前行输入与固定文本条件 → 当前行输出 | 可融合的执行与正确的作用误差 |
| 当前观测 | P64 原生全键attention与原生FFN | 当前教师 → 当步恢复系数 | 采样位置、观测尺度与拟合对象 |
| 时间记忆 | anchor状态 → 后续hit | 同expert、同layer、同branch、同条件身份 | 编码、精度、有效期与状态更新 |
| 生成闭环 | guided输出 → UniPC → 新latent | 当前latent和积分器历史 → 下一调用 | 全网输出的近似、刷新、完整状态回放 |

```mermaid
flowchart TD
    U["当前全位置输入"] --> I["当前交互与廉价特征"]
    U --> P["P64 原生观测"]
    M["解码后的历史状态"] --> I
    M --> B["P64 使用同一种解码底座"]
    I --> B
    P --> E["教师减解码底座"]
    B --> E
    E --> R["当前恢复系数"]
    R --> O["全位置恢复与 P 覆写"]
    I --> O
    O --> T["逐行块尾与 FFN"]
    T --> N["下一层全位置 K/V"]
```

同一层内，当前 K/V 一旦可用，P64 的原生 attention 可经过逐行块尾提供真实 P64 FFN 输入。两个 P 覆写使该层 P 输出在实数语义下对同一输入保持原生值。跨层时，下一层 P attention 又需要上一层全部行的 K/V。因此逐层原生 P 教师有真实计算成本；不能在跳过全网时仍把它当作免费观测。[E2]

这也解释 attention 与 FFN 的联合作用：修改非 P 的 attention 误差，在当前层不必改变 P FFN 教师和拟合系数，但会改变非 P 的 FFN 输入及响应；到下一层，变化进入全位置交互。任务几何应沿这条链计算。

## 3. 三种底座分别覆盖什么

统一写为

\[
\widehat F=B(M_a,U_s)+\mathcal R_{\Phi_s}P(F-B),
\qquad P\widehat F\leftarrow PF.
\]

这只是接口统一。FFN 的底座保存原生 anchor 输出、selected 非线性变化和遗漏通道的固定斜率作用；high attention 的底座为当前 selected 条件均值，历史主要决定支持；low attention 保存标准化遗漏贡献，显式运输当前全 V 的均值与逐通道尺度。每种机制保留的信息与剩余误差不同。[E2]

对 low attention 的每个 head，采用行向量约定：

\[
C_a\in\mathbb R^{N\times128},\quad
X_s=[1,A_s-A_a]\in\mathbb R^{N\times32},\quad
D_s=\operatorname{diag}(\sigma_s^V).
\]

这里 \(\sigma_s^V\) 是 V 的通道标准差，和 scheduler 噪声尺度不同。质量标量 \(\widetilde\rho_a\in\mathbb R^{N}\) 沿通道广播，当前底座为

\[
B_s=(1-\widetilde\rho_a)S_s+\widetilde\rho_a\mu_s+C_aD_s.
\]

它已覆盖当前 V 的平移和逐通道正比例尺度变化；当前遗漏质量及标准化交互形状的变化由 P 恢复。保留31维设计特征，可以在改变 C 的编码时使恢复器设计矩阵 X 固定，从而得到下面的精确差分。

## 4. 新的局部构造：让压缩误差进入观测

令 \(P\in\mathbb R^{64\times N}\) 为行选择，\(H=I-P^\top P\) 为最终非 P 掩码。冻结实现的逐头 ridge 为

\[
\Gamma=(X_P^\top X_P+\alpha I)^{-1}X_P^\top(Y_P-B_P),
\quad\alpha=6.4,
\]

\[
\widehat O=H(B+X\Gamma)+P^\top Y_P,
\qquad K=X(X_P^\top X_P+\alpha I)^{-1}X_P^\top.
\]

将 C 编码解码为 \(C+\delta C\)，保持 X、rho、当前 S、V 矩和教师 Y_P 相同。底座缺陷为 \(\delta B=\delta C D_s\)。

### 4.1 保留精确 P 缓存的旧压缩路径

P侧仍使用未压缩缓存，则 \(\delta B_P=0\)，系数 Γ 不变，非 P 输出差为

\[
\delta\widehat O_{\rm sidecar}=H\delta C D_s.
\]

这种接口适合隔离编码误差。它也意味着线上教师没有机会估计该编码造成的偏差。

### 4.2 P侧也使用解码缓存

同一个编码用于全位置和 P底座，原生 Y_P 保持精确。重新拟合给出

\[
\Gamma'-\Gamma
=-(X_P^\top X_P+\alpha I)^{-1}X_P^\top\delta B_P,
\]

\[
\boxed{\delta\widehat O=H(I-KP)\delta C D_s.}
\]

这是固定当前输入与设计矩阵时的精确实数恒等式。它把“编码误差”改写为“经过已有观测与恢复后剩余的编码误差”。不需要新增原生教师、增加 P 或引入额外的大块拟合；改变的是 P底座与全位置底座的状态接口。

\(H(I-KP)\) 是斜向恢复算子，一般不收缩所有误差。CPU证书使用真实 CAL 投影和合成激活：特征可解释缺陷的非 P 范数降为原来的约2.01%；一个一般 SVD64 缺陷从保留精确旁路时的55.91变为重新拟合后的75.47，反而增大。两项共同说明：**可改善的对象是 P 可观测且能向非 P 正确延拓的压缩缺陷。** 原生视频的结果仍需真实 C、X 和后继模块来判断。[C1]

### 4.3 为什么暂时保留 A31

如果 C 和 A 一起压缩，设计也变成 \(X'=X+\delta X\)。记

\[
E_P=Y_P-B_P-X_P\Gamma,\quad
G'=X_P'^\top X_P'+\alpha I,\quad
K'=X'G'^{-1}X_P'^\top.
\]

精确差分为

\[
\delta\widehat O=H\left[(I-K'P)(\delta B+\delta X\Gamma)
+X'G'^{-1}\delta X_P^\top E_P\right].
\]

最后一项说明设计特征的损伤会与原拟合残差耦合。C-only 的第一个候选把这个效应移出比较，获得更清楚的因果辨识。它保留更多字段，因此必须按总字节比较，不能直接与已测 joint64 的峰值节省混为一谈。

## 5. 同一存储预算内，先比较精度和维数

在每个 token、head 上保留 A31 BF16和rho FP32，C 的两个候选为：

| 方案 | C码字 | 主状态字节／token／head | 40层单分支含所列元数据 | 新增的主算术 |
|---|---:|---:|---:|---|
| 原始 C128 BF16 | 256 B | 322 B | 15.195 GiB | 基线 |
| C-rank64 BF16 | 128 B | 194 B | 9.179 GiB | anchor编码、hit解码各约0.830 TFLOP |
| C128 INT8 | 128 B | 194 B | 9.344 GiB | 按128个token分组求scale，逐坐标量化／解码 |

rank64项包含逐head BF16 basis；INT8项包含每128行、每通道的FP32 scale。两者主码字相同，元数据不同。以上是主体容量和指定运算计数，不是峰值显存或实测延迟。[C1]

INT8保留128个坐标，采用逐组步长 q_j 时有理想实数量化界 \(|\delta C_{pj}|\le q_j/2\)。FP32 scale 和实际解码舍入须另计。rank64消去部分方向，代价包括全量矩阵编码与解码。这个比较可以判断当前 C-only 接口更适合保维降精度还是降秩。若要解释旧 joint64 的失败，还须保持 A、拟合目标和 sidecar 接口相同，进一步分离这些因素。

可独立讨论的已知成分是无正则截距：若仅截距免除ridge，对任意常数行场 \(\delta B=1c^\top\)，重新拟合可精确吸收它。因此可以在量化前减去 C 的逐通道 token均值，不必把这个均值当成永久缓存状态。SparsePR v1/v2 已有无正则偏置和居中操作；这里将它用作当前编码接口的可验证性质，不主张该成分新颖。[E3,C1]

## 6. 真正相关的张量几何：恢复、块尾和下一次交互

### 6.1 原生网络中的精确规范自由度

在已核对的无adapter、pre-LN残差、末端LN的后缀中，逐token通道平移满足

\[
\operatorname{LN}(X+c1^\top)=\operatorname{LN}(X),
\quad \mathcal B(X+c1^\top)=\mathcal B(X)+c1^\top.
\]

因此最终含LN的后缀对该平移不变。它给每个位置一个精确不可见方向。5120维中只消去一维，单靠此对称性不能解释大幅压缩。LN的径向缩放只在单个归一化算子有条件成立；残差相加使它不成为整段网络的一般对称性。真实拓扑上的合成多块证书分别验证了平移与缩放反例。[C1]

softmax 对每行 logits 加同一标量不变，是另一个确切商结构。它消除的是无作用的 logit偏置，不能推导 K/V 本身具有任意大的可压缩零空间。

### 6.2 压缩目标中的恢复与尾部拉回

对固定输入的编码差分，令 \(\mathcal T_{s\ell}\) 是该位置之后实际网络与求解器状态对扰动的局部线性响应。其输入包括经过 Wo/gate/residual、cross、LN、FFN 和后续层传播的误差。目标应考察

\[
\mathbb E\left\|
\mathcal T_{s\ell}H(I-K_sP)\delta C_aD_s
\right\|^2.
\]

这比裸 \(\|\delta C\|_F^2\) 更贴近生成任务。\(\mathcal T\) 是局部线性化，有限变化仍有高阶余项；同一样本的编码误差、设计矩阵、V尺度与未来敏感度一般相关，应保留联合期望。该目标没有声称完整 Jacobian 可免费获得，也不自动等于一个128维PCA闭式问题。

算子skill的任务状态证书可精确表述一个受限结论：对线性目标读出 \(y=Gm\) 和线性编码 E，存在精确恢复当且仅当 \(\ker E\subseteq\ker G\)。多个未来读出须堆叠 G；给定变化子空间 U 时，必要线性状态维数由 \(\operatorname{rank}(GU)\) 决定。这里应将 G 定义成恢复后和尾部后的作用，而非凭缓存张量的名字或展平方式指定低秩。

### 6.3 一个无需 N×N attention 矩阵的有限差分诊断

在同一批真实中间量上比较参考与候选的下一层 Q/K，令 \(\Delta Q=Q_1-Q_0\)、\(\Delta K=K_1-K_0\)，下标 c 表示沿key位置减均值。行中心化的 logit差为

\[
E_L=\frac{\Delta QK_{1,c}^\top+Q_0\Delta K_c^\top}{\sqrt{d_h}}.
\]

其精确平方范数可用head宽度Gram计算：

\[
\|E_L\|_F^2=\frac1{d_h}\{\operatorname{tr}[(\Delta Q^\top\Delta Q)(K_{1,c}^\top K_{1,c})]
+\operatorname{tr}[(Q_0^\top Q_0)(\Delta K_c^\top\Delta K_c)]
+2\operatorname{tr}[(\Delta Q^\top Q_0)(\Delta K_c^\top K_{1,c})]\}.
\]

诊断只需要可用的两组 Q/K 与若干128×128 Gram，不需要保存 N×N logits。它直接考察注意力误差经过当前块尾后，对下一次跨位置交互造成的变化。V变化和后续softmax作用仍是另一些误差来源，因此这个量是有辨识力的局部诊断，不是成片质量证书。[C1]

## 7. 原始40步的真实时间和容量约束

仓库 original40 历史与官方模型配置给出：40个积分步、每步两条CFG分支，high为0…14，low为15…39，guidance=3.5。历史全局anchor10是0,10,15,20,30。当前D4权重/CAL不能仅通过更改infer_steps成为原始40；实际实现需绑定原始权重、当前CAL、CFG和原生UniPC的收据。[C2]

同一active expert的直接缓存：FFN单分支30.201 GiB，low attention单分支15.195 GiB；双CFG合计90.792 GiB，尚未包括权重与工作区。两个专家切换可以复用槽，两条CFG分支的历史仍需支持下一步各自的读取。该容量约束决定压缩或改变旁路边界属于40步核心设计。

延长窗口确实改变FFN因子化的摊销。设完整40步有A个native anchors、H个hits、A_live个有未来读者的建锚，A0因子秩为r，16维模式保持原定义，则完整路径省指定矩阵乘法的条件为

\[
r<\frac{Hd-16A_{\rm live}}{A_{\rm live}+2H}.
\]

| 每expert窗口W | native A | H | A_live | r严格上界 | 所列全网主GEMM剩余 |
|---:|---:|---:|---:|---:|---:|
| 2 | 21 | 19 | 19 | 1701.33 | 73.87% |
| 4 | 11 | 29 | 10 | 2181.18 | 58.12% |
| 8 | 6 | 34 | 5 | 2383.56 | 50.25% |
| 10 | 5 | 35 | 5 | 2388.27 | 48.78% |
| 每expert一次 | 2 | 38 | 2 | 2493.95 | 44.02% |

最后一列保留当前QKV/O、cross与hit结构，取3968个selected keys，省去无未来读者的建锚；未计完整route/fit/readout/缓存/激活/VAE/offload。它是指定主GEMM的算量比例，不是延迟预测。r2048在四步单hit周期不省A0总算术，在W4及以上已有算术空间；这提供了更高秩、更小压缩损伤的候选余地。[C2]

**窗口加长不同时消除状态交通。** 每个anchor写一次、每个hit读一次的主体状态逻辑流量仍约3.10 TiB／样本；W4/W8省去死建锚后约3.01 TiB。这不是额外PCIe流量实测。P64原生FFN教师仍需完整W1/W2，block-offload时即使全网格FFN少算，也须解决教师权重的可用性。实际收益需要同时兑现计算量、状态交通和权重调度。[C2]

## 8. 40步的第一条路线：有时间动力学的逐层观测器

保持当前原生P教师，对低维状态 \(c_s\in\mathbb R^r\) 建立

\[
c_{s+1}=A_sc_s+w_s,\quad y_s=H_sc_s+\eta_s.
\]

有限窗的可观测Gramian为

\[
W_{a:b}=\sum_{s=a}^b\Phi_{s,a}^\top H_s^\top R_s^{-1}H_s\Phi_{s,a},
\quad \Phi_{s,a}=A_{s-1}\cdots A_a.
\]

先在没有未知过程扰动，或过程输入已知的条件下考察初态可观测性：\(W\) 的有效秩和最小特征值决定初态能否由窗口观测识别以及观测噪声的放大。未知的 \(w_s\) 另进入当前状态的滤波误差。CPU证书中，旋转观测将可辨识秩由2增至4；新的任意不可见创新仍不能由过去观测确定。[C3]

因此40步允许利用多次互补P观测，但需要识别实际残差状态的演化。现有P64固定模式未覆盖所有视频帧，也不因步数增多自动变成更多独立信息。可执行的适配包括：按真实模型时间／latent位移标定缓存年龄；在已可用特征上选择互补P；以已观测残差更新状态；专家、CFG、条件变化时正确失效。此路线继续承担每步QKV/O、cross和P教师的成本。

## 9. 40步的更大幅度重设计：把状态移到 guided flow

### 9.1 读出边界的精确简化

固定当前latent、条件与guidance w，求解器消费

\[
v_s^g=(1-w)v_s^u+w v_s^c.
\]

这是从两份D维输出到一份D维任务量的精确线性读出。对中间层扰动，下一段两分支Jacobian一般不同，不能用末端CFG的零空间直接消去中间状态。CPU证书验证了这一区别；若需要任意改变guidance，两种不同w的联合读出一般又需恢复2D方向。[C4]

对当前w=3.5，令m=(v_c+v_u)/2、d=v_c-v_u，则v_g=m+3d。误差平方包含 \(\|\delta m\|^2+9\|\delta d\|^2+6\langle\delta m,\delta d\rangle\)。共同／差分和相关性需要一起保留。仓库旧40步记录已有联合CFG表示的线索，此代数不作为新首创主张。

当前latent形状16×21×58×104，D=2026752；一份FP32 guided flow为7.731 MiB。整网旁路的持久状态可以围绕这个输出定义，而不必保存两条分支全部层的hidden缓存。

```mermaid
flowchart TD
    Z["当前 latent、实际模型时间与 UniPC 历史"] --> D["判定输入覆盖与刷新时点"]
    D --> F["双 CFG 原生全网求值"]
    D --> S["当前输入驱动的低秩响应"]
    M["历史输入与 guided 输出割线"] --> S
    F --> G["当前 guided flow"]
    S --> G
    F --> M
    G --> U["原生 UniPC 更新"]
    Z --> U
    U --> NEXT["下一 latent 与完整积分器历史"]
```

这里真正被跳过的可以包括全部attention、QKV/O、cross和FFN。这种图改变相对于现有逐层方法有更大的成本空间；其教师来自间歇双CFG完整求值，内部P64不再被假定免费存在。

### 9.2 当前输入驱动的向量割线构造

将latent和实际送入time embedding的模型时间归一化后拼成 \(\xi_s\in\mathbb R^{D+1}\)。记固定expert、条件和guidance的连续模型映射为 \(G_e(\xi)\)。原生solver的sigma及历史另行保留；如果实际模型时间由sigma截断得到，应使用真实模型时间坐标，避免把截断映射误当光滑函数。

在同一expert内收集原生输入／输出割线

\[
S=[\xi_{i_1}-\xi_a,\ldots,\xi_{i_r}-\xi_a],\qquad
Y=[v^g_{i_1}-v^g_a,\ldots,v^g_{i_r}-v^g_a],
\]

\[
\boxed{\widehat v_s^g=v_a^g+YS^\dagger(\xi_s-\xi_a).}
\]

若G在该邻域仿射、割线精确且当前输入差位于range(S)，则预测精确。对局部光滑G，令 \(a=S^\dagger\Delta\xi\)、\(r_\perp=(I-SS^\dagger)\Delta\xi\)，Jacobian的Lipschitz常数为L，有

\[
\|G(\xi_a+\Delta\xi)-\widehat v\|
\le\|J_a\|\|r_\perp\|
+\frac L2\|\Delta\xi\|^2
+\frac L2\sum_j|a_j|\|S_j\|^2.
\]

三个项分别对应未覆盖输入方向、当前曲率和历史割线曲率。实际模型中未知的L和Jacobian范数不能由一个检查点误差自动认证；可直接记录的是正交缺陷、割线条件数、系数范数和刷新时的原生输出缺陷。[C3]

仅用原生轨迹获得状态时，每expert有K_e次完整求值就最多获得K_e−1个独立割线方向。high段只有15步，不能把rank16当作免费可学习配置。初始候选应从rank2–4增长。rank4的S/Y、anchor和小Gram主体约0.0755 GiB，预测主收缩约32.4 MFLOP；这些数不含权重、原生激活、UniPC历史、更新工作区或回放快照，也不是速度测试。[C3]

### 9.3 闭环执行必须带上积分器历史

状态应写为

\[
\mathcal Z_s=(z_s,\mathcal H_s,M_s,e_s,\text{权重/条件/guidance身份}).
\]

\(\mathcal H\) 含UniPC历史model_outputs、last_sample、阶数与时间。expert变化使响应模型失效，但原生UniPC历史按原生逻辑继续。新原生输出是在当前候选latent上的准确函数值，不会把轨迹自动搬回Dense。若实施回放，必须恢复整个积分器状态并重算受影响的历史；一次端点输出吻合不能证明区间累计误差为零。CPU的多步与端点反例已逐项验证。[C3]

## 10. 新颖性按实际机制收窄

| 已有机制 | 本轮核对范围 | 对候选主张的约束 |
|---|---|---|
| SparsePR：当前稀疏特征＋少量原生行恢复 | 已存原始v1/v2与代码审计 | P64 affine/ridge、无正则bias、居中不能单独主张新颖 |
| RFC：当前输入变化的模长调节历史输出预测方向 | 原始全文§3.2，式15/16/22 | 泛称“输入感知缓存”已有；候选差别需落实到当前输入方向驱动的向量响应 |
| D3-Cache：短历史exact velocity做DMD，预测scheduler输出 | 本轮检索到arXiv官方索引摘要；全文未成功获取 | 输出级缓存、低内存、检查点自适应窗口已有；不能作为新机制名称 |
| PoSTCache：后续anchor反馈回溯修正 | 原始索引摘要线索，全文核查仍待完成 | 回放／后验修正的新颖性保持开放，不将其单独列为贡献 |

RFC式16仍以时间预测确定输出方向，再用当前输入变化的一个标量模长缩放；多割线候选让当前输入在不同方向上的分量选择不同输出响应。合成同模长、不同方向输入的证书区分了两个接口，但不等于真实轨迹上的质量优势。[L1,C3]

此外，在自治仿射映射和等步长Euler等条件下，速度DMD与输入割线可在同一Krylov空间等价。因此本轮能提出的研究问题是：**在同等短历史、低阶状态和原生调用预算下，真实40步的时变输入、非均匀调度和候选轨迹偏移，是否使显式读取当前latent方向提供增量预测约束？** 当前latent可由初始状态、完整历史velocity与积分器执行重建；这里研究的是有限表示中的可访问约束，不声称相对于完整执行历史创造了新信息。真实优越性和算法新颖性都需进一步证据。

## 11. 下一步执行应由少数可判别量决定

| 候选 | 先固定的条件 | 最小决定性观测 | 可以支持的结论 |
|---|---|---|---|
| decoded-P C编码 | 同一C码字、P、当前输入、A31、rho、teacher、ridge | 真实nonP误差经H(I−KP)后变化，以及块尾和下一attention变化 | 线上恢复能否吸收该编码缺陷 |
| INT8与rank64 | 同等主码字预算，分别计scale/basis和编解码 | 恢复后作用误差、完整anchor+hit耗时、峰值 | 当前瓶颈更适合保维降精度还是降秩 |
| 40步逐层适配 | 原始权重/CAL/CFG/UniPC、同预算full calls | 质量随sigma/输入位移及窗口变化、完整交通和延迟 | 长复用摊销能否在实际分布兑现 |
| guided输入响应 | 相同原生full-call预算和warmup，专家分段相同 | 相对DMD/RFC输入模长基线的增量预测信息、轨迹与最终质量 | 输入方向响应是否值得形成独立机制 |

保留双P原生教师的四步接口已经有可操作的改进定义。原始40则有两种清楚的成本边界；整网输出边界提供更大的旁路空间，同时将关键难题变成有限历史对当前输入响应的覆盖。是否形成新方法应由这两个具体机制的真实作用证据来确定。

## 12. 资产、复算和来源

运行根目录 `python run_all.py`：验证真实CAL字节、局部恢复恒等式、规范与下一attention Gram、40步时间与成本、时间可观测性／割线／求解器历史、CFG任务读出。全部为CPU数学与静态证书。

- [C1 几何、编码与作用证书](geometry/TOPOLOGY_GEOMETRY.md)，[JSON](geometry/GEOMETRY_CERTIFICATES.json)。
- [C2 原始40契约与完整预算](forty/CONTRACT_AND_COST.md)，[JSON](forty/COSTS_RECOMPUTED.json)。
- [C3 时间观测与整网重设计](temporal/REDESIGN.md)，[JSON](temporal/TEMPORAL_CERTIFICATES.json)。
- [C4 CFG读出CPU证书](TASK_GEOMETRY_CERTIFICATES.json)。
- [E1 最新五源复核](../graph_state_implementation/five_source_pilot/review/REASSESSMENT.md)。
- [E2 当前方法与完整因果图](../method_causal_formalization/METHOD_AND_CAUSAL_GRAPH.md)。
- [E3 SparsePR机制重合审计](../../20261124/attention_wide8192/results/joint39/analysis_20261127/sparsepr_overlap/SPARSEPR_CORE_OVERLAP.md)。
- [L1 RFC原始全文](https://arxiv.org/html/2602.19506v1)，重点§3.2、式15/16/22。
- [L2 D3-Cache](https://arxiv.org/abs/2611.25689)，本轮官方索引摘要可读，全文未完成核查。
- [L3 PoSTCache](https://arxiv.org/abs/2610.25664)，只保留近邻线索，进一步公式核对开放。

本轮原创推导与计算的依据是明确写出的算子和假设。相关文献只支持对应机制描述；不把论文报告的异模型速度直接用于本仓库性能比较。
