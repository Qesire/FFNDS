# 下一层真实接收者方法的独立数学审查

日期：2026-12-15。审查对象为 `dynamics_oracle.py`、`math-proposal.md`，以及 `geometry-proposal.md` 中的 RoPE 观察场。源码依赖对照为本地固定版 `tower-research/h3/source/transformer_minimax_h3.py`，对应 Diffusers `7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9`。本次没有搜索文献，没有修改被审查文件。

## 1. 结论与需要补入主文的限定

**当前两项核心等式成立：在固定本层共同入口、仅修改当前 VV 输出的条件下，下一层受保护的 Q 可以先算且保持不变；对独立视频行替换，下一层受保护 attention 的未归一化 Z/U 差分严格可加。** 这确实给出了一个可执行的局部 dense 对照，不需要先完成所有视频 query 的 dense attention。

新的正二次能量训练构造也成立。它可以用少量完整 query 行产生非负样本损失，其对固定 student 输出的梯度、以及满足下述条件的 router 参数梯度无偏，不需要把随机 U/Z 比值当作 teacher 标签。它没有自动解决离散支持不可微、student backward 成本或多层闭环的总梯度问题。

建议主文明确补入以下四项：

1. oracle 的能量权重实际是原指数权重除以冻结的基线分母 Z₀。这个正尺度不改变每个接收者的最优输出，但在多接收者联合训练中会改变相对权重，且训练时必须明确是否 stop-gradient。
2. teacher 行抽样只减少 dense teacher 的计算；student 的输出及其 Jacobian 不能不加校正地只保留同一条抽样行。完整稀疏 student backward 是最清楚的正确版本。
3. hard Top-k 的支持选择不是靠能量目标自动可微。软 gate、随机离散策略梯度和 straight-through 是不同训练问题，必须分别说明。
4. 缺边补全函数只适用于保存了原支持集合精确 o/LSE 的基线。若基线还包含尾部代理、合并 token 或软 gate，必须先减去对应代理贡献，或按其补权定义处理，不能直接再把 missing keys 加一次。

## 2. 对真实下一层 Q 的因果审查

固定一层输入 X、原位置、调制表和权重，S 表示当前保留完整 query 读取的行，V 表示近似 VV 的视频 query 行。源码实际执行顺序为：

\[
X_i\xrightarrow{\text{RMS/Ada}}Q_i,K_i,V_i
\xrightarrow{\text{head RMS/RoPE}}\text{attention}_i
\xrightarrow{W_O,\text{gate,residual,RMS/Ada,SwiGLU}}X_i^+.
\]

attention 之后没有混合 token 行的算子。所有当前 K/V 都来自旧 X，而不是已经更新的 X⁺。因此，先完成 S 当前行，再生成下一层 Q_S 是原计算图的合法拓扑排序。修改当前 V query 的支持不会改变 S⁺，也不会改变 Q_S⁺。

这里有三个不同的“固定”，不能混写：

| 被改变的对象 | Q_S⁺ 是否固定 | 结论范围 |
|---|---|---|
| 同一 X 下，改变当前 VV 支持或精修当前 V 输出 | 是 | 本方法的严格局部命题 |
| 改变当前 X 中的音频、视频或条件输入 | 通常否 | 必须重新计算 S⁺ 和 Q_S⁺；有 δQ 分支 |
| 改变前层/前一步稀疏策略，使本层入口随之改变 | 通常否 | 原局部命题仍可在新入口重新成立，但不能恢复原 dense 轨迹 |

Q_S⁺ 是实际模型下一层会消费的 query，不是人工摘要。另一方面，保护当前 S 行的成本只证明这个 query 可得，不证明 S 小、Q_S 低秩或该观测足以保证所有视频质量。

代码的 `source_direction_response` 明确验证了第二种情形：扰动共同入口时，忽略 query 分支会丢失范数约 0.40956 的响应；重新生成真实 query 后，完整有限差分可恢复。这是正确的作用范围区分。

提交顺序也有实质约束：下一层 S 的暂存 attention 可以先算，但其来源 V⁺ 的修复完成之前，不能把这个暂存结果当作已定状态继续向更深层传播。否则必须追踪更深层失效与重算，已超出当前一层前视算法。

## 3. 局部 dense query completion 的审查

设一条当前 query 的已保留来源集合为 A，待补来源为 B，A∩B=∅，且 A∪B 等于原可见来源全集。保存的是 A 上的精确输出 o_A 和 LSE_A=log Z_A。选择共同缩放 c 后，完整行可由

\[
o_{A\cup B}=
\frac{e^{\mathrm{LSE}_A-c}o_A+
\sum_{j\in B}e^{\ell_j-c}v_j}
{e^{\mathrm{LSE}_A-c}+\sum_{j\in B}e^{\ell_j-c}}
\]

精确恢复。随后按原行执行 W_O、门控、残差和 FFN，即得到这条 query 在当前共同入口下的 dense 输出；其他 query 是否 dense 不影响它。

`repair_rows_by_missing_edges` 实现了这一等式。测试中三条 query、每条九个缺失视频 key、两头，共 54 个缺失 QK 对；补全状态与直接 dense 对照的最大误差为 4.44×10⁻¹⁶。

实现扩展需要区分以下情况：

- 当前硬块稀疏：上述公式直接成立，前提是基线缓存与补全使用相同的原 Q/K/V、scale、位置、可见性和数值语义。
- 软 gate g_j∈[0,1]：补项应为 (1−g_j)e^{ℓ_j}，不能将所有 j 再按完整权重加入。若 g_j>1 或包含负代理，正性和简单补缺的解释随之变化。
- 低秩尾部、摘要 token 或其他代理：先准确移除旧代理的 Z/U，或直接独立计算完整 query 行；单凭已有归一化输出无法识别每个代理的来源贡献。
- 已经完整的行：当前函数对空 missing 数组执行 `ell.max()` 会报错。现有 fixture 不触发它，生产版本需要直接复用原行结果。
- 重复精修同一行：增量台账必须按行 ID 去重，或维护从上一次状态到新状态的变化；不能把同一份“相对基线的差分”重复累加。

此 oracle 为检验方便先计算了完整 dense block，但局部补全函数的输入不依赖该 dense block。验证和在线算法的成本应该分别陈述。

## 4. ΔZ/ΔU 与有限变化修补

固定实际下一层 query q_a。每个当前视频行在经过当前 FFN 及下一层原映射后，产生来源贡献

\[
\phi_{ai}(x_i)=e^{q_a^Tk_i(x_i)/\sqrt d}
\begin{bmatrix}1\\v_i(x_i)\end{bmatrix}.
\]

原映射可以包含任意逐行非线性。只要替换行 i 不改变别的行状态和 q_a，所有来源贡献在下一层 softmax 前仍可相加。因此

\[
(Z',U')=(Z,U)+\sum_{i\in I}(\Delta Z_i,\Delta U_i),
\qquad
o'-o=\frac{\Delta U-o\Delta Z}{Z+\Delta Z}.
\]

这两个等式不是一阶近似。代码以基线 Z₀ 作为共同尺度，使用

\[
p_i=\frac{e^{\ell_i}}{Z_0},\qquad r_i=e^{\ell_i'-\ell_i},
\]

\[
\frac{\Delta Z_i}{Z_0}=p_i(r_i-1),\qquad
\frac{\Delta U_i}{Z_0}=p_i(r_iv_i'-v_i)
\]

实现相同关系。受保护的 S 来源保持不变，包含在基线总和中。不同 head 分别维护分母，不能跨头合并分母。

精确性是对实际选定的混合视频状态而言：选中行使用局部 dense 状态，其他行保持稀疏状态。它不意味着有限修复集合已经恢复全 dense 接收者，也不意味着修复必定减小 dense 误差。不同来源误差会相互抵消，主稿给出的非单调反例是必要且正确的。

### 数值与缓存

`finite_replacement` 当前依赖完整的 `base_prob`，这是验证实现，不是生产必需缓存。生产可保留每个 S query/head 的 LSE 和输出，以及旧、新来源 K/V，按需重算选中行的旧概率。于是不必保存 M×N×H 概率矩阵，但会增加旧来源 logit 的读取和计算。

实数中最终 Z′ 为正；浮点相减未必稳定。小 δℓ 可用 `expm1` 改善 r−1 的消去误差；大 δℓ 时，p·exp(δℓ) 可能出现下溢乘上溢，不能只靠 `expm1`。需要对新旧贡献采用共同可用缩放，或重扫受影响的稳定归约分区。移除旧主导项造成的灾难性抵消也不能仅靠增加一个 epsilon 修复，因为那会改变真实分母。

## 5. RoPE 观察场的作用与边界

令 κ_i 为原 KNorm 后、RoPE 前的 key，q_a 已含接收端原 RoPE，则

\[
\Delta\ell_{ai}=
\left(R(p_i)^Tq_a/\sqrt d\right)^T\Delta\kappa_i.
\]

这是固定 query 下的有限差分等式。若 P_Q 为所有真实接收者 q_a 的行空间投影，则源位置 i 的可观察 key 方向为

\[
P_i=R(p_i)^TP_QR(p_i).
\]

这个位置相关投影在数学上成立。它只刻画 key logits，不自动刻画 value 变化；key 变化不可见也不表示来源内容不可见。P_Q 满秩时，没有可丢弃的 key 方向。大量音频/条件 token 完全可能让 128 维 head 满秩，媒体几何维数不能推出内容秩。

还需区分 κ_i 的有限变化与原投影输入 u_i 的微扰。对 learned RMSNorm，

\[
\kappa(u)=\gamma\odot u/\sigma,
\qquad \sigma^2=\|u\|^2/d+\epsilon,
\]

\[
D\kappa(u)^Tr=
\frac{\gamma\odot r}{\sigma}
-\frac{u\,[u^T(\gamma\odot r)]}{d\sigma^3}.
\]

该拉回必须保留径向项、原维数、gain 和 epsilon。任意投影后再做低维 RMSNorm 会改变原模型的 logit。完整行精修再映射下一层 K/V 的做法避免了这里的线性化误差。

H3 的原 96/128 rotate-half 布局与 t/h/w 分轴运输允许少缓存重复相位。它不要求内容可分离，也不省去任意 key 内容的逐 token 点积。4³ 原逻辑块有 64 个来源点，分轴四组旋转减少的是方向生成，而不是自动把 64 次任意内容交互压成 12 次。

展平、分块和重排必须随行保留原 ID、position_ids、媒体时间、声道、role、token/modulation 标签及逆映射。新物理地址不能生成新 RoPE 位置。4³ 是对原网格集合的选取，不等于连续 64 个物理行，也不是 H3 原 patch 大小。下一层的“下一”是计算层序，与媒体时间的先后无关。

## 6. 正二次能量的完整定理

固定当前共同输入、teacher 骨干与原位置，并按前述因果切口取得固定 q_a。对每个来源 j，定义 teacher 的正权重 z*_{aj} 和 value v*_j。它们来自“当前视频 query 完整读取，再执行原逐行后处理与下一层 K/V”的局部 dense 对照。S 来源可直接精算，V 来源可按 query 行独立取得。

令

\[
L_a(o)=\frac12\sum_j z^*_{aj}\|o-v_j^*\|^2,
\quad Z_a^*=\sum_jz^*_{aj},\quad U_a^*=\sum_jz^*_{aj}v_j^*.
\]

则

\[
\nabla_oL_a=Z_a^*o-U_a^*,\qquad
\nabla_o^2L_a=Z_a^*I,
\]

\[
o_a^*=U_a^*/Z_a^*,\qquad
L_a(o)=\frac{Z_a^*}{2}\|o-o_a^*\|^2+C_a.
\]

因此 dense attention 输出是唯一极小点。C_a 是 teacher value 的加权方差项，通常不为零；正确输出的原始 energy loss 也通常不为零。不能用“loss 未趋近零”判断拟合失败，也不能跨不同 target 方差直接比较损失大小。

从 V 按固定 π_j>0 有放回独立抽取 B 个来源行 J_b，定义

\[
\widehat L_a(o)=
\frac12\sum_{s\in S}z^*_{as}\|o-v_s^*\|^2
+\frac{1}{2B}\sum_{b=1}^B
\frac{z^*_{aJ_b}}{\pi_{J_b}}
\|o-v_{J_b}^*\|^2.
\]

每个样本损失非负，且

\[
\mathbb E\widehat L_a=L_a,\qquad
\mathbb E\nabla_o\widehat L_a=\nabla_oL_a.
\]

若 student 输出 o_θ 及其 Jacobian 在条件化后不依赖本次 teacher 抽样索引，则

\[
\mathbb E\nabla_\theta\widehat L_a(o_\theta)
=J_{o_\theta}^T(Z_a^*o_\theta-U_a^*)
=\nabla_\theta L_a(o_\theta).
\]

这里估计的是线性梯度关系，没有计算随机目标比值，因此不受“U、Z 各自无偏但 U/Z 有偏”的障碍。若用不放回抽样，应换成相应包含概率的 Horvitz–Thompson 权重。若按 tile 抽样，先对该 tile 内各原来源求和；tile 必须分割总体，或对重叠计数做明确校正。

### 现有 oracle 与该定理的对应

oracle 只验证了一个 receiver/head/channel 的能量。其 z* 实际为

\[
z^*_{aj}=\exp(\ell_{aj}^*)/Z_{a,0},
\]

其中 Z_{a,0} 是基线稀疏视频状态给出的下一层受保护行分母。S 部分对应基线概率，V 部分对应 `z_true_atoms`。这正是统一除以 Z₀ 的能量，极小点不变；代码报告的梯度是原始 energy 梯度除以 Z₀。

训练可采用任何固定正尺度 c_a，例如冻结的 exp(−LSE₀)，以改善数值稳定性。但若这个尺度来自 student 且参与求导，就会新增 L_a∇c_a 项，已不再是上述 teacher 输出拟合梯度。多个接收者不能同时达到各自极小点时，选择不同 c_a 也会改变参数折中结果；应把它作为明确的接收者权重选择。

## 7. Fine key-block router：stop-gradient 与可微条件

最清楚的第一版 trainable 实现是冻结 backbone，只训练当前 VV 的块支持控制器。下列契约使上节定理可直接使用：

| 对象 | 在一次 router 更新中的处理 | 原因 |
|---|---|---|
| 本层共同入口 X、原 positions、调制表 | 固定；若来自上游网络则从局部 teacher 目标切断反传 | 定义一致的局部 dense 总体 |
| teacher 当前精算行及其下一层 K/V | detach | 保持 teacher z*/v* 为标签，而非另一条可优化分支 |
| 实际下一层 q_S | router 只作用 VV 时本来与 router 无关；teacher 路径仍显式 detach | 防止扩展训练范围后无意改变目标 |
| teacher 抽样概率 π | 抽样时记录；重要性权重中 stop-gradient | 避免只求导 1/π 而遗漏抽样分布项 |
| 能量正尺度 c_a，如 1/Z₀ | 固定或 detach，并说明其接收者权重含义 | 保持声称的目标梯度 |
| student 输出及其原算子链 | 对被训练的 router 保留可微路径 | 梯度需要经过当前行 FFN、下一层 K/V、真实 S attention |
| 用 probe 生成的评分标签、选择次序 | 第一版可作为固定监督或明确的离散操作处理 | 防止把选择依赖混入不成立的无偏声明 |

π 可以在不同训练步重新估计，甚至来自当前 student，只要每次条件化后使用实际概率、满支持、并正确处理梯度。固定一次更新内的 π 是最简单版本。如果既对 1/π 求导又不加入相应抽样分布的 score-function 项，通常有偏。

### 软 gate 的明确导数

对某个当前 video query，把原 key 集分为 source blocks B，保存原块统计 Z_{iB},U_{iB}。令受保护来源 gate 固定为 1，VV gate g_{iB}(θ)≥0，则

\[
o_i(\theta)=
\frac{U_{iS}+\sum_B g_{iB}U_{iB}}
{Z_{iS}+\sum_B g_{iB}Z_{iB}},
\qquad
\frac{\partial o_i}{\partial g_{iB}}
=\frac{U_{iB}-Z_{iB}o_i}{Z_i}.
\]

保留的 S 来源使分母为正。把该导数与原逐行 F_i、下一层 K/V 及实际接收者读取的 VJP 连接，得到 router gate 的梯度。全部 target 块统计在 probe 行上可由已有 dense completion 得到；未观察块的统计不能被当作免费已知数据。

hard Top-k 在固定排序区域内对选择分数的支持导数为零，在边界处不可微。训练选择器需要另行指定：软 gate 松弛、离散策略的 score-function 梯度，或者有偏的 straight-through 近似。正 energy 对这些方案都可作为损失，但其“无偏 teacher 梯度”不意味着任意离散选择梯度也无偏。软 gate 训练所需的候选块计算量，也不能冒充部署时 hard sparse 的计算量。

## 8. 抽样 teacher 行不等于抽样 student 反传

这是训练成本最容易漏掉的条件。对于固定输出 o_θ，teacher 行抽样给出

\[
\widehat g=\widehat Z^*o_\theta-\widehat U^*,
\quad \mathbb E\widehat g=g.
\]

完整 sparse student 图仍需计算 J_{o_θ}ᵀĝ。ĝ 来自少量 teacher query，但 o_θ 依赖的所有当前 video student 行，通常都应接收该梯度。只对抽中的 teacher 行反传，会丢失其他 student 行如何改变同一个受保护输出的路径。

若还想抽样 student Jacobian，并把它分解为 J=Σ_iJ_i，则需要正确估计乘积 Jᵀg。独立的 student 索引 I 与 teacher 索引 J 可以保证

\[
\mathbb E[\widehat J^T\widehat g]=J^Tg.
\]

复用同一个索引一般不成立。一个标量反例为 J₁=1、J₂=3、g₁=2、g₂=5，均匀抽样概率 1/2：真实乘积为 (1+3)(2+5)=28；同一索引的两个重要性估计乘积的期望为 34；两个独立索引的期望为 28。

另一个失效情形是先用抽样 teacher 行修复 student 状态，再用同一行构造其 loss。此时 o_θ 已依赖该抽样，不能直接提出条件期望中的固定 o_θ。可以保留未修复 student 作为训练输出，使用独立 teacher 样本，或重新推导随机修复策略的目标；不能沿用原定理而不加说明。

## 9. 哪些闭环训练解释不成立

以下是本局部定理不自动提供的结论：

- 同时训练 backbone、teacher 与 student 共用会变化的参数，却声称得到对双方总目标的完整梯度。detach teacher 后得到的是冻结快照目标的半梯度；若不 detach，则必须计算 target 权重和值本身的导数。
- 把本层 X 也当作可变化的上游状态，但仍将 Q_S 当常数解释对整个模型的导数。局部 VV 切口的 Q 固定不等于对上游参数的 Q 固定。
- 仅优化下一层 S 的 attention 输出，就保证更深层视频、音频、去噪轨迹和 decoder 指标保持稳定。当前目标只约束一个真实接口；匹配所有 head 输出足以使同一 S 残差状态下的随后行算子输出一致，但有限误差的进一步放大仍需测量或额外界。
- 用后验挑选的高误差 probe 当作均匀总体样本，或者让某些未见行的抽样概率为零，仍声明估计完整 dense 目标无偏。
- 把不同步骤或不同权重快照产生的 teacher 来源混在同一 Z*/U* 中。它们可能不再对应某个一致的原模型前向。

训练可以学习从既有特征预测应保留的块，也可以让 backbone 改变误差进入后续真实接收者的方式。这是两种不同的改变。上节严格结论只需要前一种；后一种需要重新定义共同输入、teacher 快照、总目标和跨层评估。

## 10. 算力与生命周期审查

以 N=|V|、M=|S|，H 头、每头 d，残差宽 D、FFN 宽 D_ff 计，额外精算 r 个当前 video query 的数量级

\[
O(rNHd+rDD_{ff}+rDHd+rMHd)
\]

成立。各项包含：当前未计算 VV 的 QK 和 AV、当前 W_O/FFN 的重算、下一层 K/V 重算，以及向实际未来 S 的旧/new 来源读取。公式省略了投影数目与 QK/AV 等常数，不能直接转成测得的 GPU 开销。

下一层 q_S 和所有 V 的下一层 K/V 若最终复用，提前计算本身不增加这些算子的总理论工作量。但 GEMM 被切小、下一层权重更早驻留、TP collective 与 offload 次序改变，都可能增加实际时间。额外重扫 S→V 需另计 MNHd；若精修支持已选定，原下一层 V query 可以等待最终状态再执行，避免对其做无用重算。

主文 N=16384、M=512、r=256 的比值核算正确：r/N=1.5625%，rM/N²≈0.0488%，额外 MN/N²=3.125%。它们是相对于完整当前 VV 的交互数量比例，没有包含 FFN、投影、backward、访存与利用率。

需要长期保持的最小身份/状态包括本层只读 X/Q/K/V、固定 S⁺/q_S⁺、当前视频候选及其下一层 K/V、S 的稳定归约状态、修复行旧贡献或重算所需的旧 K/V。大规模保存每个 source tile 对每个 S/head 的完整 U 向量会达到 tile数×M×H×d 的存储量，不应隐藏在“统计量”一词中。

training 版本的 dense teacher 成本仍是上述少量完整 query 行，而 student backward 至少需要对实际 sparse 图进行反传。能量构造省的是全视频 dense teacher，不保证省去真实受保护接口 MN 级前后向，也不保证在线探针成本低于直接增加一些 VV 密度。

## 11. 本次独立数值复核

首先核对结果 JSON 的 `source_sha256` 与当前 oracle 文件一致。随后在内存执行同一 oracle 的全部计算和断言，截去文件写出段，未改写原结果文件；所有断言通过。

| 核查 | 结果 | 证据范围 |
|---|---:|---|
| 当前 S⁺ 与下一层 Q_S 的 dense/稀疏差 | 均为 0 | 固定入口、仅改 VV |
| 三条当前 query 缺边补全后的状态误差 | 4.44×10⁻¹⁶ | 小型 Float64 合成算子 |
| 下一层 S attention 增量修复误差 | 3.33×10⁻¹⁶ | 与同一混合状态的直接重算比较 |
| 下一层整个 S block 修复误差 | 4.44×10⁻¹⁶ | 包含原行后处理 |
| 全部视频行替换后与局部 dense 对照差 | 6.66×10⁻¹⁶ | 不是全程 dense 轨迹 |
| 输入扰动完整导数与 Q/KV 两分支之和 | 3.89×10⁻¹¹ | 中心有限差分、步长 10⁻⁵ |
| 原 oracle 正能量梯度期望误差 | 1.11×10⁻¹⁶ | 单 receiver/head/channel、固定 target |

另独立构造三维输出 o_θ=tanh(Aθ)、二维参数、四个正来源权重及非均匀抽样，用 seed=61437 检验向量与参数链式版本：

- 样本损失最小值 0.08707，期望损失误差 0；
- 参数梯度精确枚举期望误差 8.88×10⁻¹⁶；
- 与中心有限差分的最大误差 7.57×10⁻¹⁰；
- 仅对重要性分母求导、遗漏抽样分布项时，梯度偏差范数 2.27462；
- 共用 teacher/student 抽样索引的乘积反例为真实 28、错误期望 34、独立抽样期望 28。

上述核查证明算式及其限定的必要性。没有加载真实 H3 checkpoint，没有生成媒体，没有执行 GPU 稀疏 kernel；它们不能支持低秩、质量收益或速度收益的实测声明。

## 12. 可直接进入下一阶段的版本

保留主稿的 training-free 局部 query completion 与实际下一层 Z/U 台账作为参照。训练版先固定 backbone、共同输入和 target，用同一未修复 sparse student 图定义 o_θ，以少量独立 dense query teacher 行估计正 energy loss，对完整 sparse student 图反传。fine key-block router 先明确采用何种可微 gate 或离散梯度机制，再报告相应部署稀疏度和实际成本。

这保留了本构造最清楚的结构贡献：利用已经受保护的原行计算提前获得实际接收者，通过可独立求出的 dense query 行建立跨过 FFN 与下一层位置映射的 teacher，最后以不需要随机比值标签的目标训练当前稀疏选择。在线策略是否有效和训练是否改善质量仍是待验证问题；已证实的局部因果、有限修补和能量梯度不依赖对这些问题的预先乐观判断。
