# H3 的精确接收者前沿与跨层稀疏修复

日期：2026-12-15。构造来自固定 H3 源码与已有结构推导，未搜索新论文。源码绑定 Diffusers `7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9` 的 `transformer_minimax_h3.py`。CPU 证据为合成参数；没有 H3 checkpoint、GPU 或成片结果。

## 1. 结构带来的可用信息

固定本层完整入口 $X_\ell$。$V$ 是稀疏的生成视频 query，$S$ 是完整执行的其余角色：图文条件、左右音频、参考。角色与 modality tag 分开，参考视觉也可能使用 video tag。

H3 在本层用同一个入口生成全部 Q/K/V。Attention 以后，WO/gate、第二次 RMSNorm/Ada、SwiGLU/gate 都逐行执行。只近似 $V\to V$ 而 S query 读取所有原 K/V，则

$$X_{S,\ell+1}^{\sigma}=X_{S,\ell+1}^{*},\qquad Q_{S,\ell+1}^{\sigma}=Q_{S,\ell+1}^{*}.$$

星号指同一 $X_\ell$ 上当前层完整 VV 的局部 dense 对照，sigma 为 provisional sparse。第二个等式来自下一层 Q 的逐行生成；包括原 RMSNorm、Ada、head RMSNorm 和 RoPE。S 的下一层 K/V 也相同。因此，完整 dense 视频更新还未知时，下一层一组真实接收者已经确定。

这条结论包含当前层完整 FFN。若 $X_\ell$ 来自之前的稀疏层，它仍只比较同一切口的两种后续计算，不等于原模型从头 dense 的轨迹。成立条件是 S query 完整、只改 V query 的 VV、attention 后处理逐行、下一层 Q 生成逐行。

## 2. 原视频行的 dense 更新可按需查询

视频行 j 的当前 attention 只依赖原 $q_{j,\ell}$ 和全量本层 K/V，其后处理只依赖该行。保存 sparse 的 $Z_j^\sigma,U_j^\sigma$ 后，只补缺失的 VV：

$$Z_j^*=Z_j^\sigma+\sum_{k\in V\setminus\Omega_j}e^{L_{jk}},\qquad U_j^*=U_j^\sigma+\sum_{k\in V\setminus\Omega_j}e^{L_{jk}}v_k.$$

再按原残差、WO/gate、norm/Ada/FFN 求 $x_{j,\ell+1}^*$，并生成下一层原 K/V。不能把 attention 差分直接当成下一层 K/V 差分；完整 FFN 的非线性已被行求值器包含。

## 3. 跨过 FFN 的有限通信增量

以下 q/k/v 属于下一层，并完成原位置处理。固定 $a\in S$，provisional 读取为 $p_{aj}=e^{q_a^Tk_j/\sqrt d}/Z_a$，输出 $o_a$。修复当前视频行集合 T 后，得到下一层 $k_j^*,v_j^*$，而 q 不变。令

$$r_{aj}=\exp(q_a^T(k_j^*-k_j)/\sqrt d),\qquad d_a=\sum_{j\in T}p_{aj}(r_{aj}-1).$$

精确的有限变化为

$$o_a'-o_a=\frac{\sum_{j\in T}p_{aj}[(r_{aj}-1)(v_j-o_a)+r_{aj}(v_j^*-v_j)]}{1+d_a}.$$

这里没有 Taylor 近似。Key 改变检索和共同分母，value 改变传递内容。各 head 分别更新后，拼接通过原 WO/gate；最后一次性执行 S 的下一层 FFN。更新后的读取等于在修复状态上重算下一层 S。

这给出实际有限影响，不自动给出相对全 dense 的改进。两个修复可能相互抵消。对修复方向，一阶式为

$$\delta o_a=\sum_jp_{aj}[\delta v_j+(v_j-o_a)q_a^T\delta k_j/\sqrt d].$$

在后面接上原 WO/gate 与 S-FFN Jacobian，得到当前切口的观察算子。其核只表示这些接收者当前的一阶不可见方向。外部音频/条件内容变化还会改变 q，必须另加 $(\delta q_a)^Tk_j/\sqrt d$；固定 q 定理不能替代全源方向响应。

## 4. 完整局部 dense 接收者目标逐行可加

令

$$\Delta Z_{aj}=e^{q_a^Tk_j^*/\sqrt d}-e^{q_a^Tk_j^\sigma/\sqrt d},$$

$$\Delta U_{aj}=e^{q_a^Tk_j^*/\sqrt d}v_j^*-e^{q_a^Tk_j^\sigma/\sqrt d}v_j^\sigma.$$

则

$$Z_a^*=Z_a^\sigma+\sum_{j\in V}\Delta Z_{aj},\qquad U_a^*=U_a^\sigma+\sum_{j\in V}\Delta U_{aj}.$$

目标跨过一个完整 residual/FFN 边界，却仍可通过独立视频行求值器获得加法贡献。这里不要求低秩、局部平滑或 RoPE 小相位差。原非线性发生在各行内部，然后才由已经确定的 q 读取。

## 5. 延迟行补全的可执行时序

1. 当前层生成原 Q/K/V，先完成 S query 及其完整 FFN。
2. V 使用便宜稀疏基座并完成 FFN，生成 provisional 下一层状态。
3. 从精确 S 状态生成下一层 S query；从 provisional 全体状态生成下一层 K/V。
4. 提前执行下一层 S 的读取，保留 o/LSE 和可选的来源份额统计；这是原保护策略本来要做的计算。
5. 在修复预算内，为选中视频 query 行补当前层缺失的 VV，再重做该行原后处理与下一层 K/V。
6. 用有限增量更新 S 读取；选点结束后再执行 S 的 WO/FFN。
7. 当前视频状态定稿以后，再执行下一层 V attention，并释放前层 K/V 缓冲。

对最后确定的 mask，这个过程在实数代数下等于重新运行相应原算子。已经提前执行的下一层 V attention 不能只修 S 而沿用旧输出，因此它必须等当前层行补全结束。可把所有付出 dense 行成本的探针都留下，避免算完又丢弃。未探测行的贡献仍未知；proposal 的预测作用与已求得的实际影响必须分开。

## 6. 对行增量抽样：无偏、正性与比值分别成立

按正概率 $\pi_j$ 抽 r 个视频行，并独立求其原 dense 行更新：

$$\widehat Z^*=Z^\sigma+\frac1r\sum_t\frac{\Delta Z_{J_t}}{\pi_{J_t}},\qquad\widehat U^*=U^\sigma+\frac1r\sum_t\frac{\Delta U_{J_t}}{\pi_{J_t}}.$$

固定当前切口与 proposal 时，两项无偏；重复抽中行可缓存。若 proposal 由已见样本更新，应使用每次实际条件概率。它不证明有限样本比值无偏，差分分母也可能为负：$Z_S=1,z_V^\sigma=(8,1),z_V^*=(0.1,1),\pi=(1/2,1/2)$ 时，真 $Z=2.1$，单抽差分估计为 $-5.8$ 或 $10$，期望仍为 2.1。正值截断会改变估计器。

一个正性对照是直接抽真实 dense 行：

$$\widehat Z^+=Z_S+\frac1r\sum_t\frac{z^*_{J_t}}{\pi_{J_t}},\qquad\widehat U^+=U_S+\frac1r\sum_t\frac{u^*_{J_t}}{\pi_{J_t}}.$$

其分母为正、读出为正凸组合，但舍去了稀疏基底的方差缩减，比值仍有有限样本偏差。

### proposal 的来源和代价

下一层 S→V 本来要读 provisional 视频。可在 context、reference、audio-L、audio-R 等角色与每个 head 内单独归一化曝光，再混合并加均匀底：

$$\pi_j=(1-\epsilon)\sum_{g,h}\alpha_{gh}\frac{\operatorname{mean}_{a\in g}p^\sigma_{ajh}}{\sum_{k\in V}\operatorname{mean}_{a\in g}p^\sigma_{akh}}+\epsilon/N.$$

分组避免稀有接收者被长文本或其他 head 的平均掩盖；探索底保证每个原来源有机会被检查。当前小 p 不是重要性上界：$Z_S=1,z_V^\sigma=(0.001,1),z_V^*=(100,1)$ 中，第一来源从约 0.0005 升到 0.9804。探索底只解决覆盖，有限预算仍可能漏掉它。

若行增量向量为 $g_j$，抽样方差包含 $\sum_j\|g_j\|^2/\pi_j-\|\sum_jg_j\|^2$。已知全部 $g_j$ 时最优 proposal 与其范数成正比，但这些未知增量需要付行求值成本；不能直接作为免费 router 输入。

该估计首先适合诊断与训练监督。若直接把反事实 dense 接收者估计写入 S，而实际视频仍 sparse，就定义了通信补偿算子：S 读取的内容包含反事实视频状态。这是允许研究的新近似，但不再等于前节纯执行重排；需验证音画一致性。

## 7. 由共同分母导出的训练目标，不使用随机比值标签

固定当前公共输入 X、target 骨干与真实下一层接收者 q，令目标原行的正权为 $z_j^*$，value 为 $v_j^*$。定义

$$\mathcal L(o)=\frac12\sum_j z_j^*\|o-v_j^*\|^2.$$

则 $\nabla_o\mathcal L=Z^*o-U^*$、Hessian 为 $Z^*I\succ0$，唯一极小点正是 dense 接收者输出 $U^*/Z^*$。S 来源精算，V 来源抽样：

$$\widehat{\mathcal L}(o)=\frac12\sum_{s\in S}z_s\|o-v_s\|^2+\frac1{2r}\sum_t\frac{z^*_{J_t}}{\pi_{J_t}}\|o-v^*_{J_t}\|^2.$$

每个样本损失非负，曲率为正；对 o 的梯度无偏，且从未除随机分母。稀疏基底可以构造控制变量梯度

$$\widehat g=Z^\sigma o-U^\sigma+\frac1r\sum_t\frac{\Delta Z_{J_t}o-\Delta U_{J_t}}{\pi_{J_t}},$$

它也无偏，但单次样本曲率可能为负，应与正权能量分开。

$o_\theta$ 可以就是下一层 S 的真实稀疏读出。当前 VV 的可微 block gate 改变视频 attention，再经过完整 WO/gate/FFN、下一层 norm/K/V，最终改变 $o_\theta$。该损失因此把下一层真实接收者的功能需求传回当前细粒度 VV 支撑。

目标支路冻结；target probes 只查询教师原子，不把探针精算状态替换进 student 前向。proposal 及共同数值尺度 stop-gradient。若 router 同时改变更早 X 或适配整网权重，不能把这里的固定切口无偏梯度当作整体训练梯度。多个 head 各有分母，先按原 head 定义目标；不把它们混成一个公共分母以声称跨头 WO 损失同样无偏。

实际源方向训练可以在固定行身份的成对内容扰动上共用抽样行，各自重新计算真实接收者。这样 q 的源响应被包含。其代价是成对 sparse 前向和所选行求值，仍要按实际预算核算。

## 8. 成本与数据生命周期

视频 N 行、保护 M 行、总头宽 $D_A=Hd$、VV 基座密度 rho。基础 attention 规模是 $\rho N^2+2NM+M^2$。补 r 行新增约 $r(1-\rho)N$ 对匹配，另有 r 行 WO/FFN、下一层 K/V 投影和约 $rMD_A$ 的跨模态增量读取。下一层 S 的扫描若复用为最终执行，不是额外完整扫描。其 FFN 可在修复全部结束后只执行一次。

| 缓冲 | 作用与取舍 |
|---|---|
| 本层全部 K/V | 任意视频 query 行补全，约 $2(N+M)D_A$ 个数；可用重算换容量 |
| 本层视频入口 | 修复行的原 residual/FFN，约 ND 个数 |
| 本层 Q | 可全部保存，或只重算选中行 |
| sparse 的 o/LSE | 允许只补缺失边；若不存 o，可改为整行重算，多算已有边 |
| 下一层 S 的 q/o/LSE | 有限替换与最终提交，按 M 规模 |
| 下一层 K/V | 正常下一层也需要，修复行就地更新 |

无需保存 M×N 完整概率矩阵：proposal 在扫描中归约，已选来源的 p 可由 q、旧 k、LSE 重算。关键开销是本层 K/V 驻留到下一层接收者扫描之后；通常会同时持有相邻两层部分状态。

原位置、角色、声道、时间索引与硬件地址分别保存。query gather 不改变逻辑位置，新增 padding 不进入分母。缓冲只绑定本层/本次调用。稳定实现使用 log-sum-exp 共尺度与 FP32 累加；抽样分母为负属于数学事件，与下溢分开。拆分行后 GEMM 的 BF16 舍入仍需实机验收。

## 9. 与 Wan 的结构区别

Wan 的外部文本不会作为 video self-attention 的 query 行被更新；其视频 self-attention 后由视频 query 读取静态文本。因此没有 H3 这组“保护行完成本层更新后，在下一层继续查询视频”的内生接收者。

Wan 可额外挑选视频 query 行令其本层完整执行，再把它们作为下一层探针。这会重建前沿条件，但精算行预算是新引入的。H3 保护音频/条件时本就支付了相应成本，而且接收者直接承载多模态功能。定理不是单流模型独占，研究命题是 H3 原联合图为该构造提供较低额外成本与明确语义对象。

## 10. 已执行证据与反例

`dynamics_oracle.py`：NumPy Float64，seed `20261216` 仅为随机种子，执行日期为 2026-12-15；7 个保护行、12 个视频行、D12、2头×8维、三轴6维RoPE+2维直通、FFN32。算子次序与 H3 一致，各层参数独立随机。

| 检验 | 结果 |
|---|---:|
| 保护行完整状态、下一层 Q | 误差均为0 |
| 同时的视频状态差异范数 | 3.47676 |
| 补三行缺失 VV 后，完整行状态与 dense | 最大误差 $4.44\times10^{-16}$ |
| next-S 有限 attention 更新与重算 | $3.33\times10^{-16}$ |
| 更新后完整 S block 与重算 | $4.44\times10^{-16}$ |
| 全行增量和恢复 dense-next-S | $6.66\times10^{-16}$ |
| 枚举抽样 Z/U 期望 | 误差不超过 $1.11\times10^{-16}$ |
| 正权能量期望损失、梯度 | 误差0、$1.11\times10^{-16}$ |
| 外部音频扰动的 next-Q 分支范数 | 0.40956 |
| 对每个扰动重算 receiver 后的方向恢复 | $2.78\times10^{-11}$ |

JSON 含八个事先固定补全集合及逐行 local_error/receiver_effect。两种补一半行的完整 S 误差为0.3412与0.5332；它们是同一合成例的不同支持，不是优化曲线或 H3 质量结论。局部误差排序从 `[15,12,16,7,…]` 开始，接收者效应排序为 `[15,16,7,12,…]`。没有重新挑 seed。

必须保留的反例：两个 dense 值 +1/−1、sparse 都0、读取各半时，dense与sparse输出都0；只修第一行产生0.5。因此实际有限影响不等于dense改进。相同+1/−1差分在新读取0.9/0.1下产生0.8，当前不可见不等于后续不可见。低p来源可因key修复变成主来源。抽样Z/U无偏也不推出比值无偏或差分分母为正。

最应优先测量的是：真实 H3 的逐行增量是否集中、原接收者 proposal 是否有效、行求值与延长缓冲是否优于同预算的 VV block精算。若增量弥散，前沿仍可提供训练监督，但少量免训练补偿不应被假定为有效。

## 11. 已验证：真实稀疏 student 的当前 VV gate 收到接收者梯度

独立文件 `fine_block_gradient_oracle.py` 只用 NumPy 中心有限差分和 12 个目标视频行的精确枚举。它经 runpy 复用冻结脚本的原始确定性前缀，没有重跑 MC，没有修改冻结脚本或 JSON。新增结果为 `fine-block-gradient-results.json`。

当前层原 query 行 `[7,8,9,10]` 对 key-block `[7,8,9,10]` 与 `[11,12,13,14]` 的已有稀疏边，分别加 log-gate 0.17 与 −0.11。每个 4×4 tile 每头有四条原已保留边；其余原 mask 不变。student 从原输入经有门的 VV、WO、完整 SwiGLU FFN、下一层 norm/K/V/RoPE，产生下一层 S 的真实读出 $o_\theta$。teacher 探针只用于损失原子，未把精算行写回 student；前后 student 状态哈希一致，下一层 S 的 Q 对 gate 的变化误差为0。

| 检验 | gate 0 | gate 1 |
|---|---:|---:|
| 完整正权能量的中心差分梯度 | −0.02273110 | 0.00230937 |
| 枚举抽样损失梯度期望与完整差分之差 | $1.24\times10^{-10}$ | $7.32\times10^{-11}$ |
| $(Z^*o-U^*)^T(\partial o/\partial\theta)$ 的差分链式对照误差 | $1.37\times10^{-10}$ | $3.69\times10^{-10}$ |
| 差分步长从 $10^{-5}$ 减半的梯度变化 | $3.55\times10^{-10}$ | $3.55\times10^{-10}$ |

完整损失与枚举单样本损失的期望数值误差为0。期望恒等式在每个参数值处是代数恒等式；表中梯度只是中心有限差分的数值近似，未声称 autograd 或闭式导数实测。

这证实目标可以训练“当前 VV 的细粒度权重经完整 FFN 后，对下一层真实跨模态读取的作用”。正曲率只对输出 o 成立，不能推成对非线性 gate 参数的凸性。严格为零的硬裁剪边没有这种连续梯度；若要让训练增加原来不存在的支撑，仍须选择可微松弛、非零探索支撑或离散 router 的梯度估计。这是训练参数化的额外选择，不被本验证隐含解决。
