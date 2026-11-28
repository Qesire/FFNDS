# 四步 FFNDS 的功能拓扑、张量几何与下一条可区分路线

## 结论与证据范围

目前最有价值的下一步，是让**历史表示的误差也进入当前原生探针所监督的恢复过程**，并在同一主码字预算下比较“截断通道方向”与“降低全坐标精度”。这给出两个明确、可独立实施的变化：

1. low attention 保留完整 `A31` 与 FP32 `rho`，压缩 `C128`。当前 P64 的近似基底也读取解码后的 C，而原生 P64 教师与最终覆盖保持原定义。在线拟合于是可以修正它在探针上看到的存储缺陷。
2. 比较 `C-rank64 BF16` 与 `C128 INT8`。两者 C 主码字均为 128 bytes/token/head，但前者舍弃固定方向并增加编码、解码矩阵乘法，后者保留所有坐标、增加有界舍入和 scale 元数据。

这两轴改变了当前失败候选的原理与资源转换，不依赖继续调高已有 rank。它们仍须通过真实缓存、原生探针和相同后继模块的配对重放获得准入证据。当前证据已经确认：原来的 joint64 不是可默认升级的速度／质量方案；不能把下述数学恒等式当成新视频质量或延迟成绩。

本报告绑定当前方法审计与原生 Wan 源码结构，使用 `operator-tensor-analysis` 的类型、商空间、可观测性、有限差分与数值边界，以及 `active-abstraction` 的“改变问题对象并给出可判别预测”规则。真实 CAL 文件的字节、SHA256 与列空间参与了 CPU 核验；全部当前激活、标签和小模型权重为合成数值。新增完整模型 forward 为 0，新增 GPU 作业为 0。具体证据与绑定见本目录 `GEOMETRY_CERTIFICATES.json`、`SOURCE_BINDING.json`。

## 1. 先框定真实功能拓扑

固定去噪步 s、层 l、条件与 expert。残差流为 `X:[N,5120]`；自注意力内部按头为 `[40,N,128]`。宽度 8192 是 FFN 执行的 token tile，不能与 head 宽度、特征数或观测数互换。当前 N=31668，P64 的原始 token 坐标不变。

一个真实块可写为

\[
u^A=\operatorname{Mod}^A(\operatorname{LN}_1(X)),\quad
Q=\operatorname{RoPE}(\operatorname{QNorm}(u^AW_Q)),\quad
K=\operatorname{RoPE}(\operatorname{KNorm}(u^AW_K)),\quad V=u^AW_V,
\]
\[
R=X+\widehat O W_O D_{g_A},\quad
T=R+\operatorname{Cross}(\operatorname{LN}_3(R),c),\quad
X'=T+\widehat F(\operatorname{Mod}^F(\operatorname{LN}_2(T)))D_{g_F}.
\tag{1}
\]

偏置可并入各仿射算子；这里的行向量约定明确了 gate 在投影之后作用。原生实现读取了 Q/K normalization、RoPE、cross attention 和最终 LayerNorm，不将它们省略为同一个任意黑箱。其三类功能如下。

| 功能 | 实际对象 | 可做的合法改写 | 必须保存的依赖 |
|---|---|---|---|
| 残差载体 | X、R、T、X'，每行 5120 通道 | 按行／tile 传递；研究全后缀的不可见方向 | 原始行号、幅值、当前层输入与残差加法 |
| 全 token 交互 | self-attention 的 Q/K/V、全 key P64 教师、selected 路由 | 压缩历史读出；改变选定的近似表示；全 key 分块归约 | 当前完整 key/value 的贡献、原始 RoPE 坐标 |
| 固定条件下的行内尾部 | Wo、gate、cross、LN2、FFN 与其 gate | 同一行的尾部重放；P 链提前；非 P tile 执行 | 当前 P 原生输出、当前拟合系数、固定文本 K/V |

因此当前核心割集不只是 attention 输出。至少需要区分：**当前 K/V 信息割集、当前 P 教师与拟合系数割集、全行输出进入下一层的状态割集**。所有当前 Q/K/V 足以确定完整 attention；P64 是在有限计算预算下选择的观测器，并不构成原始输入的信息缺失。P64 教师最终仍需要全 key 贡献，但全 K/V 必须一次完整物化是当前 API 选择，不是所有算法的存储下界。

在同一当前输入上，P attention 原生覆盖后，P 的 Wo→cross→LN2→原生 FFN 链不依赖非 P 的预测输出。这是新缓存机制仍能保持当前 P FFN 教师与拟合定义的关键。进入下一层后，非 P 的改动会改变下一层 K/V，并重新影响全局交互，不能把这一局部条件扩展为整条轨迹的“所有 Gamma 始终不变”。

源码和审计依据：`joint_graph/native_transformer_infer.py`、`joint_graph/transformer_weights.py`、`joint_graph/layer_norm_weight.py`、`joint_graph/post_infer.py`；round23 的 `METHOD_AND_CAUSAL_GRAPH.md`、`graph/CAUSAL_EXECUTION_GRAPH.md`、`attention/ATTENTION_FORMAL.md`。

## 2. 几何中确实存在什么可删自由度

### 2.1 LayerNorm 的局部核与完整残差后缀的对称性

对一行 x，令 \(c=x-\bar x\mathbf1\)、\(v=\|c\|^2/d+\epsilon\)、\(\Pi_d=I-\mathbf1\mathbf1^\top/d\)。无仿射部分的 LayerNorm 导数为

\[
J_{LN}(x)=\Pi_d/\sqrt v-cc^\top/(d v^{3/2}),\quad
J_{LN}\mathbf1=0,\quad J_{LN}c=\epsilon c/v^{3/2}.
\tag{2}
\]

仿射 scale 不破坏平移方向的零导数。径向方向只在忽略 epsilon 的局部归一化中成为零方向；完整残差块还保留未经归一化的 X，不能据此删去其幅值。

更强且精确的结构来自全后缀。对每个 token 自由取标量 \(b_n\)，普通 pre-LN 残差块满足

\[
\mathcal B(X+b\mathbf1_d^\top)=\mathcal B(X)+b\mathbf1_d^\top.
\tag{3}
\]

因为所有非线性分支首先读取去均值后的行，分支输出相同，原始平移仅沿残差携带。原生网络最终再次 LayerNorm，所以从该残差边界至 noise prediction 的后缀满足

\[
\mathcal D_{l:}(X+b\mathbf1_d^\top)=\mathcal D_{l:}(X).
\tag{4}
\]

条件是当前 plain Wan 的 pre-LN／final-LN 读出拓扑、固定时间与条件，且没有新增未经归一化的旁路 reader 或 adapter；实数恒等式不声称 BF16 逐位相等。这个商空间每 token 只删去 **5120 通道中的一个方向**。不能将它重复到每个 head，也不能从它推出 rank64 历史缓存足够。

若误差在 FFN gate 之前注入，可保证最终不可见的充分条件为

\[
e_F D_{g_F}\Pi_d=0.
\tag{5}
\]

当 gate 各坐标非零时只给出一个方向；某些 gate 恰为零会增加核，但目前没有真实 gate 张量来声称它存在。对 concat attention 输出，充分条件改为

\[
\delta O_{concat} W_O D_{g_A}\Pi_d=0.
\tag{6}
\]

W_O 混合各 head，所以独立按头的低秩优化不自动尊重此后缀几何。一般满秩投影与非零 gate 下，式 (6) 仍只有一个全残差方向，而不是每头都有大量自由方向。

CPU 小模型沿真实拓扑构造三个合成块。最终平移不变性误差为 \(1.33\times10^{-15}\)，单块等变性误差为 \(8.88\times10^{-16}\)；对相同模型整体放大输入 1.5 倍，最终输出差范数为 1.44364。后者是“局部 LN 缩放不变可以替代全残差幅值”的明确反例，不是实际 Wan 灵敏度测量。

### 2.2 Softmax、概率质量与 values 必须一起看

Softmax 对每行 logits 的常量平移精确不变；它不是 values 的不变性。所有 values 加上共同向量 b 会令 attention 输出加上 b，后续是否不可见取决于式 (6)，不能单凭 softmax 删除它。

对固定 selected key 集 R，真实分解为

\[
O=(1-\rho)S+\rho U,
\tag{7}
\]

其中 S 是在 R 内独立归一化的条件输出。当前 low 基底实际为

\[
B_s=(1-\widetilde\rho_a)S_s+\widetilde\rho_a\mu_s+C_aD_s,
\quad D_s=\operatorname{diag}(\sigma_s),
\tag{8}
\]

\(\mu_s,\sigma_s\) 来自当前全 V；\(\widetilde\rho_a\) 是真实存储的 FP32 字段，不自动等于理想概率质量。保留 rho 是保留遗漏质量的门控信息；保留 C 是保留标准化遗漏 value 场；保留 A 是保留历史特征坐标。它们属于不同空间与不同函数角色。

## 3. 从最新失败结果定位下一条机制

round22 五源结果已明确：attention joint64 完整请求速度比为 **0.975248×**，峰值减少 7.50611 GiB，成像均值下降 1.77301 pp、美学下降 0.56660 pp，两维均为 5/5 下降。组合状态的请求比为 0.793939×，成像下降 6.43452 pp、美学下降 3.33423 pp。继续声称这些具体配置已得到质量保持加速，与当前证据不符。

该 attention builder 确实用了三条真实 CAL 轨迹和 8 步 paired objective，但每层每源只取 128 个非 P 行，没有 Wo、后继尾部和实际编码量化损失。更决定性的结构是：**P64 的 C/A 使用精确 sidecar**。在固定当前 Q/K/V 下，fit 的全部输入保持相同，因此 Gamma 不变。非 P 上的历史缺陷只能直接进入读出，当前教师看不到它。

这种保护原生教师与保护近似基底是两件事。以下机制继续使用原生教师；仅将同一解码器产生的近似历史基底放到 P 上，让教师监督它的缺陷。

## 4. 机制一：让解码历史与当前观测闭合

### 4.1 C-only 的精确误差公式

固定一个 head，保持完整 \(A_a\in\mathbb R^{N\times31}\)、rho 和当前 selected 输出。令

\[
X=[\mathbf1,\phi_L(S_s)-A_a]\in\mathbb R^{N\times32},\quad
P\in\mathbb R^{64\times N},\quad \mathsf H=I_N-P^\top P.
\]

P 按真实固定行号取样，\(\mathsf H\) 将 P 行置零。令 \(Y_P\in\mathbb R^{64\times128}\) 为当前 native 全 key attention；原有拟合为

\[
G=X_P^\top X_P+\alpha I,\quad
\Gamma=G^{-1}X_P^\top(Y_P-PB),\quad
K=XG^{-1}X_P^\top,\qquad\alpha=6.4.
\tag{9}
\]

对任意 codec \(C'=\operatorname{Dec}(\operatorname{Enc}(C))\)，所有行包括 P 均使用 C'。因此 \(\delta B=(C'-C)D_s\)，X 不变，当前教师 Y_P 不变。重新拟合有

\[
\Gamma'-\Gamma=-G^{-1}X_P^\top P\delta B.
\tag{10}
\]

最终两者都覆盖 P 为同一 native 教师，所以输出差精确为

\[
\boxed{\Delta\widehat O=\mathsf H(I-KP)\delta B.}
\tag{11}
\]

原来的精确 P sidecar 相当于在拟合处置 \(P\delta B=0\)，导致输出差直接为 \(\mathsf H\delta B\)。新原则是优化 **当前恢复器作用之后的存储缺陷**，不是只优化裸 C 或固定 Gamma 的 ZG。

### 4.2 正面保证与可操作的反条件

若存储缺陷可由当前特征预测，\(\delta B=X\Theta\)，且 \(\alpha=0\)、X_P 列满秩，则式 (11) 为零。有限正则时变为

\[
\Delta\widehat O=\mathsf H X\alpha G^{-1}\Theta.
\tag{12}
\]

这明确给出收益来源：压缩误差里能通过当前特征外推的那部分，可以被重新拟合吸收。它与原本的当前遗漏残差恢复共用同一组 native 标签，并没有新增全图教师。

\(\mathsf H(I-KP)\) 通常是斜向外推算子，**没有一般性的范数收缩保证**。若缺陷只出现在 P，即 \(\mathsf H\delta B=0\) 但 \(P\delta B\ne0\)，原 sidecar 非 P 无误差，新方案反而产生 \(-\mathsf HKP\delta B\)。探针处的缺陷必须能代表非 P 处的相关结构，codec 校准应同时含 P 与非 P。

CPU 证书特意保留了成功与反例：合成 feature-predictable 缺陷的非 P 范数经恢复后为原来的 **0.02012**；P-only 缺陷却在非 P 产生范数 **12.4151** 的输出变化。合成随机 C 的 SVD64 误差也从 sidecar 55.9062 增至 decoded-P 75.4719。因而报告没有把更好的可观测结构写成自动更好的所有误差。

### 4.3 同时压缩 A 时的额外耦合

若也压缩 A，令 \(X'=X+\delta X\)、\(B'=B+\delta B\)，\(E_P=Y_P-PB-X_P\Gamma\)，以及

\[
G'=X_P'^\top X_P'+\alpha I,\qquad K'=X'G'^{-1}X_P'^\top.
\]

由两次正规方程相减得到

\[
G'(\Gamma'-\Gamma)
=\delta X_P^\top E_P-X_P'^\top(\delta B_P+\delta X_P\Gamma).
\]

所以最终差为

\[
\boxed{\Delta\widehat O=\mathsf H\left[(I-K'P)(\delta B+\delta X\Gamma)
+X'G'^{-1}\delta X_P^\top E_P\right].}
\tag{13}
\]

压缩特征还会改变外推器，并通过原拟合残差 E_P 引入额外项。先保留 A31 是有因果意义的隔离：固定恢复几何，先回答“当前教师是否可以承担部分 C 存储误差”。这也付出比旧 joint64 更大的缓存预算，不能隐去。

当前 attention alpha I 也惩罚截距。若改为不惩罚截距，常量 token 场 \(\delta C=\mathbf1c^\top\) 可对任意当下 D_s 被 intercept 精确吸收。但加权标准化、残差中心化和未惩罚偏置已出现于 SparsePR v1/v2。它们应作为已知的可选数值成分单独对照；本报告不将其作为新机制或胜出来源。证据见 round15 的 `SPARSEPR_PRIMARY_AUDIT.md` 和 `OURS_RECOVERY_CODE_AUDIT.md`。

### 4.4 可执行时序与信息可用性

锚点 low 原生执行得到 C、A、rho 后，按已固定 codec 编码 C，并保留 A/rho。此时未来 hit 的 sigma、Gamma、native 教师尚不可得，不能利用它们现场选择当前样本的编码基。codec 可以由此前独立 CAL 轨迹训练，也可用锚点自身可得的尺度确定量化步长。

hit 上依次执行：当前 Q/K/V 与 selected attention；当前全 V moments；解码当前 P 的 C 并构造 B_P、X_P；原生 P 全 key 教师；使用式 (9) 对解码基底重新拟合；按原非 P tile 解码 C 并生成 B+XGamma；覆盖 P 为 native；沿原 Wo→cross→LN2→FFN 图继续。改变的是历史读取和拟合目标，P native 调用数量与 32×32 solve 规模不增加。

如果使用 tiled direct decode，校准与生产必须保留实际 BF16 cast、量化 scale、运算结合次序。式 (11)–(13) 是实数算子恒等式；浮点尾差需要单独记录。

## 5. 机制二：同码字预算比较方向截断与全坐标量化

对每 token/head 的 C128，`rank64 + BF16 code` 和 `128×INT8` 的主码字均为 128 bytes。共同保留 `A31 BF16` 的 62 bytes、rho FP32 的 4 bytes，所以总主字段为 **194 bytes/token/head**；原 C128 BF16+A31 BF16+rho 为 322 bytes。

考虑固定每头 BF16 的 rank64 解码基；INT8 使用每 128 token、每通道一个 FP32 scale。对每个组／通道取 \(s=\max|C|/127\)，\(q=\operatorname{clip}(\operatorname{round}(C/s),-127,127)\)。实数 scale、无饱和下

\[
|sq-C|\le s/2.
\tag{14}
\]

真实 FP32 scale 舍入和 BF16 后续读出还需加相应误差。C 的标准化已去掉当前历史 values 的通道尺度，却不自动证明所有组均适合 INT8；真实 group range 和离群值必须从缓存统计。

| 存储方案 | 主字段 GiB | 额外元数据 GiB | 合计 GiB | 锚点编码／单 hit 解码的额外矩阵乘法 |
|---|---:|---:|---:|---|
| C128 BF16 + A31 BF16 + rho | 15.194857 | 0 | 15.194857 | 无压缩矩阵乘法 |
| C-rank64 BF16 + A31 BF16 + rho | 9.154665 | 0.024414，BF16 解码基 | **9.179080** | 各 **0.830158 TFLOP**，40 层合计 |
| C128 INT8 + A31 BF16 + rho | 9.154665 | 0.189209，FP32 分组 scale | **9.343874** | 逐元素编码／解码和分组 max，无新增 N×64×128 GEMM |

以上用 N=31668、40 heads、40 layers 计算一套 low attention 锚点状态；它不是“40 个去噪步”的预算。rank64 的编码与 hit 解码合计 **1.660315 TFLOP**。实际核可能融合解码与后继读出，表中列的是这一 C-only 构造额外引入的直接代数量，不据此推断毫秒数。

表中均未含路由、模型、当前 QKV、scratch、allocator、可选诊断 sidecar 和其他模块缓存。旧 joint64 同时压缩 159 维 C/A，主码字更少；新方案保留 A31 因而预算较大。若与旧 joint64 对比，必须明确这个资源差；两条新分支则在相同 C 主码字预算下比较，只差已列元数据。

量化的明确潜力是保存全部通道方向，避免任意读出可能需要的方向被固定 rank64 投影消除，同时省去该编码／解码 GEMM。它的代价是幅度相关的舍入、range 统计、scale 读取和实现开销。这里没有实际 INT8 Wan 视频与延迟结果；合成证书仅验证舍入界以及量化缺陷仍遵守式 (11)。

## 6. 从后继模块选择目标，而不重做失败的端点低维拟合

joint39 的 Phi48 直接 block/flow endpoint 拟合曾丢失原有每头、特征和行内恢复结构，低噪声上的历史误差远高于独立恢复。当前建议保留既有 native P、每头 fit 与 FFN 恢复器，只把 codec 损失改为其实际组合函数。

令 \(\mathcal T_n\) 为当前行 attention 输出经 Wo、gate、cross、LN2、当前 FFN 恢复器及 gate 到块输出的真实尾部。在固定当前输入的 paired replay 中，attention P 覆盖不变，因此 P FFN 输入与当前 FFN fit 也不变；可重用该拟合而对非 P 变化重放真实行内函数。可执行目标为

\[
\mathcal L_{tail}=\mathbb E_{a,s}\sum_n
\|\mathcal T_n(\widehat O_n+\Delta\widehat O_n)-\mathcal T_n(\widehat O_n)\|^2,
\quad \Delta\widehat O\text{ 使用式 (11) 或 (13)}.
\tag{15}
\]

这比裸 ZG 更接近执行结果；也不需要假装已经免费取得最终视频的 Jacobian。可以用有限差分直接评估候选，或以实际自动微分得到局部 pullback 度量 \(J_{tail}^\top J_{tail}\)。当前已有上传资产缺少这些尾部权重／激活，不能声称该目标已经在真实模型上计算完成。

### 下一层 attention 的一个可执行几何诊断

块输出还会改变下一层的全局 token 交互。对配对重放实际得到的下一层 Q0/K0、Q1/K1（包括 Q/K norm 与原始 RoPE），令 \(\delta Q=Q_1-Q_0\)、\(\delta K=K_1-K_0\)、\(\Pi_N=I-\mathbf1\mathbf1^\top/N\)。去掉 softmax 精确不敏感的每行常量后，有限 logits 差严格为

\[
\Delta L\Pi_N
=\frac{\delta Q K_{1c}^\top+Q_0\delta K_c^\top}{\sqrt{d_h}},\quad
K_{1c}=\Pi_NK_1,\quad\delta K_c=\Pi_N\delta K.
\tag{16}
\]

使用 K1 保留了二阶交叉项，故不是忽略 \(\delta Q\delta K^\top\) 的线性化。其平方 Frobenius 范数可由 head-width Gram 矩阵精确求出：

\[
\|\Delta L\Pi_N\|_F^2=\frac1{d_h}\big[
\operatorname{tr}((\delta Q^\top\delta Q)(K_{1c}^\top K_{1c}))
+\operatorname{tr}((Q_0^\top Q_0)(\delta K_c^\top\delta K_c))
+2\operatorname{tr}((\delta Q^\top Q_0)(\delta K_c^\top K_{1c}))\big].
\tag{17}
\]

它只需要 \(O(Nd_h^2)\) 收缩，不物化 N×N logits，CPU 显式矩阵对照误差为 \(2.84\times10^{-14}\)。这里节省的是诊断的 N² 中间场；实际下一层配对 Q/K 仍要计算。该量测到概率 logits 的变化，未完整包含 softmax 非线性、V 变化和输出投影；后者要由真实 value/output 探针或进一步尾部重放测量。它是比裸头输出误差更贴近全局交互的诊断，不是完整未来 Jacobian 或最终质量保证。

## 7. 最小的判别闭环

先在同一真实锚点、同一当前输入上做两个轴的配对：C-rank64 BF16／C128 INT8 × 精确 C_P sidecar／decoded C_P。所有单元保持 A31、rho、原路由、native 教师、alpha、FFN 配置、P 坐标及采样来源相同。默认只改 codec 与拟合处是否暴露其缺陷；未惩罚 bias 另列为已知成分，避免把数个改变混为一个机制。

最有区分力的记录是：同一存储缺陷 \(\delta B\)、式 (11) 预测的恢复后缺陷、实际 paired 输出差、\(K\delta B_P\) 的非 P 外推误差、尾部误差与下一层 centered-logit 能量。若 decoded P 仅降低 P 拟合残差，却放大非 P 误差，就直接识别为误差相关性／可外推性不成立；它不支持追加视频资源。若 INT8 在相同主码字预算下保留更小的恢复后／尾部误差，则它为全坐标精度路线提供真实状态层证据，之后才有理由测完整延迟与视频。

若配对重放达到可接受边界，才检查自由轨迹：先前层误差会改变当前 Q/K/V、路由来源、low anchor 和后续拟合；这里的同输入恒等式无法代替自由轨迹测试。四步每 expert 只有一个 hit，编码成本必须在完整请求内计入。不能用长期缓存摊薄的假设包装当前四步收益。

## 8. 可复核资产

- `verify_geometry.py`：NumPy CPU 证书，读取提供的真实 CAL bundle，校验 SHA256，不需要 GPU 或模型权重。
- `GEOMETRY_CERTIFICATES.json`：本次运行结果及范围标签；C-only 恒等式最大误差 \(6.91\times10^{-15}\)，joint-design 恒等式最大误差 \(9.95\times10^{-15}\)。
- `SOURCE_BINDING.json`：原生拓扑与各轮审计文件的路径、字节数、SHA256。

运行方式：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python verify_geometry.py \
  --cal-assets /path/to/CAL_ASSETS.json \
  --out GEOMETRY_CERTIFICATES.json
```

所需 CAL bundle 来自现有 `research/20261128/graph_state_theory/CAL_ASSETS.json`。脚本无工作区绝对路径。它验证代数、拓扑条件和静态资源量，不输出真实模型品质、峰值或加速指标。
