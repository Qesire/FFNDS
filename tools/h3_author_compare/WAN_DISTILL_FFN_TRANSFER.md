# 从 H3 的受保护读者回到 Wan Distill FFN

日期：2026-12-16。对象是当前 FFNDS 的四步 `wide8192` 与 `J11`，不是泛指所有 Wan、所有 FFN 或所有蒸馏模型。本文新增的是结构推导、数学验算与待实施方案；生产数值路径保持原版本，尚无这些新方案的真实模型或 GPU 结果。

## 1. 这次迁移的起点

H3 研究提供了一个具体操作：先确定候选动作保持哪些状态不变，再利用这些状态产生的真实后继读取，比较候选对模型功能的影响。Wan 已有一个可以承接它的结构：每个命中点都重算 P64 的完整 FFN，并把这 64 行逐值写回。

不过，两者的真值来源不同。H3 的 dense warmup 已经支付当前共同输入上全部行的计算；Wan 的当前 hit 正是要省略非 P 行的完整 FFN。当前 P64 真值存在，当前非 P 真值仍需额外计算。后继读取能构成观测器，并不会自动产生一个免费的正确目标。

现有结果也支持把研究重点移到这种功能误差：50 个既有开发来源的单种子复核中，wide8192 与 J11 的光流幅度相对原生分别为 83.95% 与 73.99%；这批数据不是新的泛化集。在独立的 Wan2.1 回放诊断中，156 格里有 56 格的两个 FFN 分量经门控后内积变号。后者说明门后度量确实不同于隐藏空间度量，不能直接当作 Wan2.2 四步的发生率。

依据：[实验回顾](../../EXPERIMENTS.md)、[诊断范围](../../evidence/DIAGNOSTICS.md)、[实际命中实现](../ffnds_fourstep/fourstep_hit.py)、[J11 缓存实现](../j11/source/u0_int8.py)。

## 2. 固定研究对象和坐标

当前冻结配置为 N=31,668 个视频 token，原网格 21×29×52；残差宽度 D=5,120，FFN 宽度 F=13,824，实际保留的隐藏通道数 S=2,560，探针数 P=64，增益方向数 r=16。`wide8192` 中的 8,192 是执行分块行数。

四步按 high、high、low、low 执行，每个专家有一次全场建锚和一次命中，共 80 个建锚点、80 个命中点。当前 FFN 为

\[
Y(U)=\operatorname{GELU}_{\tanh}(UW_1+b_1)W_2+b_2.
\]

采用行向量约定。令当前后交叉注意力残差为 X，FFN 外门控为 G_i=diag(a_i)，则写回是 X_i+Y_iG_i。这里 a 是模型外门控，g 是 FFNDS 的 16 维拟合增益，二者始终分开。

真实视频 token 有 (t,h,w) 几何。FFN 隐藏通道的相邻编号没有同等含义：同时置换 W1 的输出通道和 W2 的输入通道可保持函数。不能把 H3 的模态分块直接翻译成保护相邻 FFN 通道。J11 的 FFN INT8 按每行通道分组，注意力历史按不同张量轴分组；同为 128 的组大小也不代表同一种几何。

依据：[方法定义](../../METHOD.md)、[固定官方 Wan 模型](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/model.py)、[A14B 配置](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/configs/wan_i2v_A14B.py)。

## 3. 最先可以改的量：门控与 LayerNorm 决定的写回度量

### 3.1 一个实数精确的规范自由度

定义通道中心化矩阵

\[
\Pi=I-\frac{\mathbf1\mathbf1^T}{D}.
\]

LayerNorm 对每行增加常数保持不变，包括带 epsilon 和带仿射参数的情况：LN(x+c1)=LN(x)。官方 A14B 使用 cross_attn_norm=True；后续 self-attention、cross-attention、FFN 均从 LayerNorm 读取残差，最终输出头也经过 LayerNorm。因此，在固定条件、时间与状态的原生执行中，某层残差的逐行平移 c_i1 会沿 skip connection 保留，却不会改变后续分支更新，最终被输出头的 LN 消除。

这是 remaining-model 在实数算术中的不变性。若后续存在读取未归一化残差的 adapter、自定义缓存决策或 norm3=Identity，就必须重新判断。浮点加法与归一化不保证逐位不变；幅度很大的平移还会损失有效位数。LayerNorm 的尺度性质也不能替代这里的平移证明。

FFN 原始误差 e 写回后成为 eG，所以需要首先比较

\[
\|eG\Pi\|_2^2=e\,M_{out}\,e^T,
\qquad M_{out}=G\Pi G.
\]

先对 e 去均值、再门控一般不等价。若 G 可逆，这个度量恰好增加一个 raw-FFN 零方向：eG∝1。它不会凭空产生大规模低秩压缩；价值在于剔除一个确切不可观测方向，并正确计入门控对通道的重加权。其余中心化方向仍会被下一层 LN 的方差、投影、注意力和非线性进一步区别对待。

### 3.2 把该度量接到现有 16 维求解中

用现有实现中的符号：B 是底座；Q 为 N×r 特征；V 为 r×D 输出基；K 为 N×P 核；H=K_PP+M_probe^{-1}。令当前 P64 的真值残差 T=Y*(P)−B_P，并定义

\[
R(g)=T-Q_P\operatorname{diag}(g)V.
\]

现有 gain 求解对应 profile 目标 tr(H^{-1}R R^T)。若 P64 共用一个门控 G，可以改为 tr(H^{-1}R M_out R^T)，从而仍只解 r×r 系统：

\[
A=(Q_P^TH^{-1}Q_P)\odot(VM_{out}V^T),
\]

\[
b_a=\sum_p(H^{-1}Q_P)_{pa}(TM_{out}V^T)_{pa},\qquad Ag=b.
\]

实现无需建立 D×D 矩阵。计算 V_w=VGΠ、T_w=TGΠ，使用 V_w V_w^T 与 T_w V_w^T 即可。V_w 的 Gram 量级为 O(r²D)，64 行目标的投影量级为 O(PDr)；无需再求一份完整 FFN teacher。现有 hit 接口没有外门控，需要从 block 调用处传入 G；这一度量本身不需要拿回 X。

这是一项有明确新增信息、改动范围较小的候选，但目前仍是 surrogate 的改进。现有实现把核系数取为 C(g)=H^{-1}R(g)，并以 η=1/2 乘回核项。实际覆盖前 P64 的误差是

\[
E_{pre}(g)=(I-\eta K_{PP}H^{-1})R(g),
\]

它与 R(g) 不相同。最终 P64 又被精确覆盖，因此最终 P64 输出损失恒为零，不能用它选择 g。若要直接比较有限扰动下的 LN 结果，应在覆盖前的实际候选上计算，并直接取得 X 的中心化状态或充分统计及 G。现有 BF16 的 u=LN(X)·scale+shift 不足以稳定重建这些量。严格实数下，若 Ada 可逆且 epsilon>0，令 z=(u−shift)/scale、v=mean(z²)，可形式上恢复中心化残差 z·sqrt(epsilon/(1−v))；v 接近 1 时该反演病态，实际舍入使其不可靠。后继读者评估则在覆盖后的完整候选上进行。

门控共享需由本次真实调用确认：Wan 模型接口也支持 per-token timestep。若 G_p 随行变化，不能继续套同一个 output Gram。可以保持现有 C(g) 候选族，按实际行门控形成每个增益方向的测量向量，再直接构造 16 维最小二乘系统；这不等于原来可分离核目标的同一闭式扩展。半正定新度量若使系统奇异，应在研究实现中显式处理零空间，例如保留旧解的零空间分量；不应把求解失败解释为模型机制失败。

## 4. 现有解族本身就是一个 16 维动作空间

固定共同当前输入、缓存、P、Q、K、V 和 η，当前候选为

\[
\widehat Y(g)=B+Q\operatorname{diag}(g)V+\eta K C(g).
\]

消去 C 后得到

\[
\widehat Y(g)=B+\eta KH^{-1}T+
\underbrace{(Q-\eta KH^{-1}Q_P)}_{S_g}\operatorname{diag}(g)V.
\]

因此两个 gain 候选之差严格满足

\[
\Delta\widehat Y=S_g\operatorname{diag}(\Delta g)V.
\]

最终 P64 覆写对应把动作矩阵的 P 行置零。实数算术下，候选差的矩阵秩至多 16；这不要求真实 FFN、所有激活或所有残差低秩。若同时自由修改核系数，动作空间会扩大；若修改 S、probe 或核特征，也必须重建这一分解。

直接用途：一次算好昂贵的 selected-W1/GELU、底座和核特征后，可复用它们审查多个 g，避免重复完整 hit 构造。对固定 η，这是对现有求解器的代数重写。若把 η 也当候选，则产生 ηg 交叉项，需要显式处理，不能仍算作同一组 16 个线性参数。

### 4.1 真实 LayerNorm 可以保留，而不必把它线性化

候选的 postgate 状态在每行可写成 z_i(c)=z_i0+Σ_a c_ia d_a。沿用行向量约定，定义 u_i=z_i0Π、v_a=d_aΠ，则

\[
\sigma_i(c)^2=\epsilon+\frac{\|u_i\|^2+
2\sum_a c_{ia}\langle u_i,v_a\rangle+
\sum_{a,b}c_{ia}c_{ib}\langle v_a,v_b\rangle}{D}.
\]

这是完整有限候选的方差，保留二次交叉项。归一化输出为 (u_i+Σ_a c_ia v_a)/σ_i(c)，再执行原 LN 仿射和 Ada 调制。因此候选变化落在该行的基态方向与 r 个动作方向张成的至多 r+1 维空间内。

当外门控、下一层 Ada scale 等按行共享或按少量已知组共享时，可预先将这些基向量乘 W_K/W_V。此后每个候选的投影重建主要是 O(NrD)，并重算每 token 真实 LN 分母。设置好基态的开销仍须支付；不能将一次性 O(ND²) 工作抹去。

以 r=16 比较基投影加组合与一次全场 D×D 投影，形式上的比值为 r/N+r/D≈0.363%。它只描述这一段线性投影的运算量，不含基态建立、softmax、下游 FFN、BF16 控制和数据搬运，不能当成整层或整片加速比。

Wan 的 Q/K RMSNorm 在完整 5,120 维上执行，再拆成 40 个 head。这里必须从候选完整 K 重算全宽分母，不能套 H3 的 per-head 归一化假设。RoPE 继续绑定各 token 原 (t,h,w) 位置；我们重用的是通道动作基，不合并 token、不平均旋转相位。

BF16 的舍入一般打破严格秩界。结构化求值是候选筛选/摊销路线，最终有意义的候选应按原 GEMM、cast、归一化、位置与执行形状复核，记录 span residual 与同候选重算误差。

## 5. J11 的 INT8 历史误差可以写成一个明确的有效算子

固定共同当前输入和其他缓存，只把输入历史 U_a 替换为 decode(U_a)，令 ε=decode(U_a)−U_a。J11 保留精确 BF16 的 P64 输入历史副本，因此 probe 求得的 gain g 和核系数 C 不变。当前 selected 预激活和其锚点 z_aS 也未改，核 K 不变。

由 B=Y_a+ΔU A0+ΔH_S W2S 和 Q=ΔH_S L−ΔU J 直接得到，在非 P 行的实数模型中

\[
\boxed{\Delta\widehat Y=-\varepsilon\,[A_0-J\operatorname{diag}(g)V].}
\]

P64 因最终覆写，扰动为零。这一等式只覆盖当前 u0-only 量化、相同当前输入和其余缓存固定的局部比较；不能外推到同时量化 Y_a、z_aS 或自由演化后的两条不同轨迹。实际代码还区分 FP32 ΔU 与 BF16 ΔU 的分支，需单独计入 cast/GEMM 残差。

定义 L_eff=A0−J diag(g)V，首先相关的量化损伤是 ε L_eff GΠ，而非 ε 自身的 MSE。若下游真实读取的局部作用为 A_R，则进一步是 A_R(−εL_eff G)。这给出两个具体方向：

1. 比较量化器/分组时，以该有效写回误差预测损伤，并用原生下游读者或 velocity 留出验证。单独缩小输入历史 MSE 不再是唯一排序标准。
2. 在静态 pack 或离线校准中找 L_eff GΠ 的主要作用方向，研究少量精确/高精度投影 sidecar 是否比整体提高缓存精度更合算。g 在 hit 才确定，anchor 时不能预知完整 L_eff；可用已固定的 gain 分布或分解 A0/J 两部分，必须保留这个时间依赖。

若直接存 εA0 来做精确误差反馈，需要支付全宽乘法和 N×D 存储；它可能吃掉 INT8 的收益。只修正 εJ 的小投影也不保证改进，因为它与 εA0 可能抵消。更小的 sidecar 需按联合有效算子选择，并把构造、读出、显存与完整请求耗时一并计算。

## 6. 受保护 P64 到底给了什么后继信息

在同一当前输入上，候选的 P64 FFN 输出相同，postgate 残差也相同。由于下一层 Q 投影、LN/Ada 与 QK norm 在行内执行，下一层 Q_P 可以固定。候选在非 P 行改变 K/V，真实保护读者遂成为

\[
O_P(g)=\operatorname{softmax}(Q_P K(g)^T/\sqrt d)V(g).
\]

这里仍要经过输出投影、门控、下一层 cross-attention 和 FFN，才能确定所选的后继功能读数。Wan 的 cross-attention K/V 来自固定文本；FFN 扰动主要改变其 query，不能把 H3 的所有模态行互为 K/V 的叙述照搬过来。

一阶式说明为什么单独看每行/每头误差不够：

\[
dO_a=\sum_i p_{ai}dV_i+
\sum_i p_{ai}(V_i-O_a)\frac{\langle Q_a,dK_i\rangle}{\sqrt d}.
\]

所有来源先加和再取范数，损失含跨行交叉项；不同 head 还会经 W_O 混合。只累计各边范数或各 head 的独立 MSE 是另一种近似，不是这个真实功能量。对于仅 16 维的候选族，可在离线共同输入上用原后继函数或 Jacobian-vector products 构造小的功能 Gram，保留这些交叉作用。

### 6.1 目标可获得性是部署边界

只有 Y*(P) 不能决定 Y*(非P)，因而不能唯一确定原生 O*_P。把当前 wide8192/J11 的后继输出当 teacher，会让它在自身目标上零误差；这个事实不能证明它接近原生。可行的教师来源是离线共同输入上的完整原生 FFN、少量明确付费的当前 full-FFN 位点，或经过独立验证的估计目标。

建锚时间的 Y_a 也不是命中时间的真值。两者的 U、timestep、门控与状态不同；在 ΔU=0 的锚点上，hit 候选族还可能退化，不能无代价用锚点筛出下一步最好的 g。

首个实际实施应因此分层：在线继续使用已存在的 P64 truth，先验证 GΠ 写回度量；更完整的 next-reader 目标先放在离线共同输入实验上，确认它能排序出真正更好的候选后，再决定如何压缩成便宜的选择规则。

### 6.2 最后一层需要另一种读者

层 39 的 FFN 后面是逐行输出头和采样器更新。固定 P 的情况下，非 P 扰动不会立即改变 P 的输出头读数；此时用相同 next-P 目标会出现结构性盲区。

若后面还有一次 DiT 调用，要跨过实际 scheduler、patch 和下一步注意力，才重新出现空间混合；step1 到 step2 还会切换专家。最后一步则应读取非 P 的原生 velocity/终端输出，或解码后的视频量。层、去噪步、视频时间分别建模，不能将其混作一个“连续时间”。

这个终端接口同时提供了更便宜的真实教师：选择少量不属于 P 的观测行 H，只在这些行额外计算原生 FFN，再通过该行原 residual、gate 和 final head，就得到相同当前入口下真实的模型 velocity 目标。因为到 velocity 之间没有跨 token 混合，此处无需补算全部非 P 行。选择用的 H_train 与只报告的 H_heldout 应预先分开；额外行的 FFN 与上下文读取仍计入成本。它证明的是这些行的终端预测误差，不是整段视频误差。

16 维动作还能把这里的有限非线性目标缩小。对一条观测行，令 U_i 的 17 行依次为中心化基态和 16 个中心化 postgate 动作，c=(1,Δg)；令 A_i 为 final LN 仿射、时间 scale 与输出投影的合成线性读取，b_i 为固定偏置，则实数下

\[
v_i(c)=\frac{c^TU_iA_i}{\sqrt{\epsilon+c^TU_iU_i^Tc/D}}+b_i.
\]

对真实教师 v_i*，其平方误差仅需预计算 17×17 的 U_iU_i^T、U_iA_iA_i^TU_i^T，17 维的 U_iA_i(v_i*−b_i)^T 和常数范数。这样保留完整有限 LN 分母，可以在小参数空间审查候选；原生 BF16 路径仍要验证最终选择。这是两处最后层可单独实施的功能目标，早层的 attention 混合不能被这个公式省略。

## 7. H3 的工程结构还带来哪些准确的启发

新的 H3 执行器用固定时间集合预计算 AdaLN：这是只依赖时间、层、模态标签的子图可提前求值。迁移到 Wan 时，仍应先标记函数依赖，再讨论近似。

Wan 的 time projection 主要是模型级共享计算加各层 modulation，结构和 H3 每层的大型模态 AdaLN 不同，因此不能承诺同量级的权重缩减。固定 prompt 的每层文本 K/V、固定 timestep 的调制等也可按真实生命周期检查现有 runtime 是否已经缓存。缓存键至少绑定专家、层、权重、输入条件和 dtype；模型级或请求级常量与当前 token 内容相关量分开。

这个方向能提供数值保持的基础优化，但四步每专家只有一个 hit，很多准备工作只能摊销一次。任何新功能评分必须满足

\[
T_{build}+T_{observe}+T_{choose}+T_{hit}<T_{dense}
\]

或给出完整轨迹的对应收支。H3 warmup 后冻结路由的 23 次调用不能作为 Wan 四步的摊销次数。降低某个 GEMM 或压缩显存也不能替代整片时间测量。

## 8. 按信息增量排序的最小研究路线

| 顺序 | 只改变什么 | 有区分力的观察 | 成本与结论范围 |
|---|---|---|---|
| W1 | 固定 selected、P64、核、η 和缓存；把现有 gain profile 的输出度量换为 GΠ | 非 P 留出行的门后/LN后误差和后继读取是否改善；P64 最终误差不作优化指标 | 需要传入当前 gate；共享性和 rank 问题按实际输入处理；不新增 teacher |
| W2 | 对固定共同输入回放 BF16-u0 与 INT8-u0 | −εL_eff 对真实代码误差的解释残差；其门后功能误差是否比 raw ε MSE 更能解释失败 | 使用已有 P64 sidecar；先归因，再决定投影 sidecar，不直接新增全宽修复 |
| W3 | 固定一个 16-gain 候选族，用真实当前原生 FFN 和后继块作离线 teacher | raw、GΠ、真实 next-reader 三种排序在留出位置/来源上的差异；BF16 重算是否保留排序 | 利用 affine+LN 闭包摊销候选；完整 teacher 与基态成本明确记账 |
| W3-terminal | 仅两处最后层，增设少量非 P 原生 FFN 观测行并读取真实 final head | 小矩阵 finite-LN velocity 目标与原路径一致；训练观测的改善是否迁移到独立留出行 | 不需要全场 FFN teacher；额外行、基态和原生复核费用单列，不能与早层教师成本混用 |
| W4 | 仅将已通过前三项的一个候选策略放入原四步轨迹 | 同卡配对时间、峰值、既有运动曲线/方向、纹理与盲审；wide8192 与 J11 分别验证 | 需要完整视频；最后层另选观测器；保留专家切换与全部 80 个位点计数 |

不先把所有研究点组合成一个新方法。W1 回答已知当前门控是否提供低成本的额外信息；W2 回答缓存损伤究竟经过什么算子；W3 回答下游目标是否值得其教师和执行成本；W4 才回答整体收益。

training-free 可以改变推理的观测、拟合目标、候选选择、缓存表示和精确子图提前求值；它不让原权重自动适应一个新的误差分布。若之后训练增益预测器、低秩读出或原模型，目标应是让便宜可获得的状态预测好的功能动作，或让模型在新执行图上保持轨迹。训练也不能凭空增加 P64 中没有的当前非 P 真值；其信息来自训练数据和已学先验。当前阶段先建立这些可检验的迁移收益，不宣称已训练或已改善视频。

## 9. 验证和来源

独立数学检查见 [wan_transfer_algebra.py](../../research/h3_author_compare/wan_transfer_algebra.py) 与 [结果](../../research/h3_author_compare/WAN_TRANSFER_ALGEBRA.json)。消去核系数、加权增益解、有限 LN 投影、history 误差替换的 Float64 最大差均小于 4×10⁻¹⁴；终端 finite-LN 小 Gram 的平方损失与直接完整投影相差不超过 3.64×10⁻¹²。仅模拟最终 BF16 输出舍入，就将该合成例子的候选差秩从 4 提高到 64。这些检查不加载 Wan/H3 checkpoint，不能替代实际模型的 gate 共享性、接口和速度验证。

本推导由上述代码的依赖关系与代数得到；尚不据此宣称文献独创。H3 新分支已有以目标端影响分配预算的工作，后续查重应比较双方作为核心的实际计算图，而不是把“功能影响”“低秩”或“adjoint”词汇本身作为独创或重复的证据。

固定证据入口：

- [FFNDS 主线方法定义](https://github.com/Qesire/FFNDS/blob/9a282134fc7963ffafc2f7dc63f7061b28323ec7/METHOD.md)。
- [FFNDS 原 gain/核/覆写实现](https://github.com/Qesire/FFNDS/blob/9a282134fc7963ffafc2f7dc63f7061b28323ec7/tools/ffnds_fourstep/fourstep_hit.py)。
- [J11 u0-only INT8 与 exact-P sidecar](https://github.com/Qesire/FFNDS/blob/9a282134fc7963ffafc2f7dc63f7061b28323ec7/tools/j11/source/u0_int8.py)。
- [官方 Wan LayerNorm、门控、全宽 QK norm 与输出头](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/model.py)。
- [官方 Wan A14B 的 cross_attn_norm=True](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/configs/wan_i2v_A14B.py)。
