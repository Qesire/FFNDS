# 正权接收者能量与功能稀疏的机制查重

核查日期：2026-12-15。核查对象为 `10A_RECEIVER_ENERGY_AND_BLOCK_TRAINING.md`，与同入口、当前 VV 可变而 S 支路精确的执行定理配套。这里记录的是文献边界；没有训练或 H3 权重实验结果。

## 结论

正权平方能量、重要性抽样和块 log-gate 的梯度，均已有明确数学或技术先例。尤其是 **Test-time regression 的 Eq. (50)** 与我们的加权均值极小化公式相同；**SAS 的附录 D.1** 经 `a = log g` 换元后，与我们的块门梯度相同。因此，方法应收束为一个更窄的、可实际检验的贡献：

> 在共同当前入口处，利用受保护 S 行的精确执行取得真实下一层查询；仅补算被抽中的当前视频 query 行，经过原 FFN、下一层归一化及原 RoPE，取得下一次跨模态读取的稠密来源原子；由这些可独立取得的原子，形成不需要完整稠密教师前向的局部监督。

“以输出而不是 attention mass 为目标”“下一层监督”“稀疏目标的无偏梯度”各自都不能单独承担新颖性。已核原文尚未展示上述整个访问机制；这表示存在明确的待验证研究命题，不表示已经证明首创。

## 1. 被查重对象的精确边界

固定当前入口 X、原骨干与位置，以及由精确 S 行得到的真实下一层查询 q。局部补全当前视频 query i 后，经完整逐行后处理取得下一层 `k_i*、v_i*`。定义

\[
z_i^*=\exp(q^\top k_i^*/\sqrt d),\quad
Z^*=\sum_i z_i^*,\quad U^*=\sum_i z_i^*v_i^*,\quad
o^*=U^*/Z^*.
\]

拟采用的目标与梯度是

\[
\mathcal E(o_\theta)=\frac12\sum_i z_i^*\|o_\theta-v_i^*\|^2,
\qquad
\nabla_\theta\mathcal E=J_{o_\theta}^{\top}(Z^*o_\theta-U^*).
\]

按正概率 π 抽取来源块，把每个块项除以其概率，即得到该能量及其梯度的无偏估计。学生前向及其 Jacobian 在条件意义上固定；教师探针不写入本次学生状态。这里真正需要新的执行设计的是 **如何低成本取得 z_i*、v_i***，而不是有限求和的抽样恒等式。

## 2. 原文核查表

| 文献与读取范围 | 已有操作及输入 | 重合判定 | 与本方案仍需区分之处 |
| --- | --- | --- | --- |
| [Test-time regression](https://jmlr.org/papers/volume27/25-0903/25-0903.pdf)，JMLR 27(169), 2026；§4 的局部常数回归，Eq. (48)–(51) | 给定查询、keys、values，最小化加权常数回归；极小点为加权均值 | **核心能量形式精确重合**。其径向核到 softmax 的解释另用归一化 QK | 我们使用正权平方恒等式无需径向核假设；研究差异在跨层教师原子的局部获取。该论文不能被记作 ICML 2025 |
| [Noise2Noise](https://proceedings.mlr.press/v80/lehtinen18a/lehtinen18a.pdf)，ICML 2018；§2 Eq. (2)–(6) | 平方损失的最优预测是条件均值；目标替换为同条件均值的随机变量保留最优解 | **共享统计原理** | 本方案面对未知归一化的正测度，抽样其未归一化损失项；不是已经能直接从归一化教师 attention 分布抽样 |
| [Sparse Logit Sampling](https://aclanthology.org/2025.acl-long.885.pdf)，ACL 2025；§1、§4、附录 A.6–A.7、K | 完整教师先产生词表概率；以教师概率采样 token ID，缓存稀疏目标，保留期望梯度 | **“稀疏教师监督 + 无偏梯度”已有明确先例** | 它从已知 full teacher distribution 抽样，节省存储、I/O 与反复运行教师的成本；没有给出首次教师前向的局部行求值机制 |
| [Value-aware Approximate Attention](https://aclanthology.org/2021.emnlp-main.753.pdf)，EMNLP 2021；§3 | 对真实 attention 输出做稀疏凸组合逼近；显式纳入 values | **输出感知目标已有先例** | 其 oracle 可优化稀疏凸组合系数 β，且分析暂不计取得 oracle 的成本；不等同于固定 softmax 下只删边，更不含上游 FFN 后果 |
| [SAS](https://arxiv.org/html/2609.13141v1)，2026-09-11；§4、算法 1–2、附录 D.1–D.3/E | 把 selector 的 log-gate 放入 attention logits，从最终 LM loss 反传块排名；训练后按硬 Top-K 运行 | **门控操作与梯度公式精确重合；下游任务感知也已有先例** | 本方案定义的是实际 next-S 读出的局部目标，且用稀疏教师查询获得监督。特定下游 cotangent 来源有差别，链式法则没有新颖性 |
| [SSA](https://arxiv.org/html/2511.20102v2)，2026-01-30 版；§5 Eq. (5)–(8)、附录 K | 随机使用 full/sparse 主流，在各层计算 counterpart attention，以双向 stop-gradient 输出对齐训练 | **full/sparse 输出对齐已有先例** | 它求同层两个 attention 输出；本方案的目标原子穿过当前 FFN 后成为未来来源，且只补算少量当前 query |
| [MiniMax Sparse Attention 2](https://arxiv.org/html/2612.07395v1)，2026-12-04；§3.2.2 Eq. (9)–(11) | 在已经选中的来源集合上归一化 Main/Index 两分支分布，用 sparse KL 训练 indexer，避免 dense teacher | **无需稠密教师的 indexer 训练已有先例** | 其目标就是 selected-set 分布。本方案抽样正权目标在固定 cut 上对应全来源教师读出能量；目标与无偏陈述不同 |
| [SpargeAttention2](https://arxiv.org/html/2602.13515v1)，2026-02-13；§4.2 与算法 2 | 同 noisy input 下运行完整 frozen dense teacher 与 sparse student，匹配 velocity 输出 | **保持原模型功能的蒸馏目标已有先例** | 这是全模型输出目标，需要完整 teacher；本方案局部目标成本更低的可能性需实测，不能据此宣称最终质量更高 |
| [VATP](https://arxiv.org/html/2406.12335v1)，2024-06-18；§3.2 Eq. (4) | 历史 attention score 乘 value 的 L1 范数作 KV pruning 分数，并保留 sink tokens | **value-aware 重要性已有先例** | 不是有符号下游功能梯度；value 范数也未包含 FFN、next-Q 或选择之间的抵消 |
| [S²Q-VDiT](https://papers.neurips.cc/paper_files/paper/2025/file/31ed129feae64a7e44a15b148c15558d-Paper-Conference.pdf)，NeurIPS 2025；§3.3 Eq. (9)–(11) | 用完整 attention 图的列和构造 token 权重，重加权 full-precision/quantized block 输出差 | **按 attention 重要性重加权局部蒸馏已有先例** | “Sparse Token Distillation”在这里主要是损失重加权；已读方法不提供按需重算未来教师来源的无偏目标接口 |

ALLOT 的原摘要及先前研究记录说明它按输出试验分配层—步稀疏预算，是功能目标的重要近邻；本次直接打开完整 PDF/HTML 未成功，不据本轮摘要阅读追加公式级判断。DWE（arXiv:2611.27131）仅得到检索摘录，原文访问未成功，本轮不将其算作已核覆盖。

## 3. 三项精确重合应怎样表述

### 3.1 正权能量已是标准加权回归

对任意正权重 z，无论是否来自 RoPE、是否跨模态，恒有

\[
\frac12\sum_i z_i\|o-v_i\|^2
=\frac Z2\|o-U/Z\|^2
+\frac12\sum_i z_i\|v_i-U/Z\|^2.
\]

最后一项与学生输出无关。因此，“不求完整均值也能通过来源平方损失学习均值”有成熟的回归与随机目标训练基础。跨多个接收者求和时，Z 的不同会改变接收者权重；它不自动等于各接收者等权的归一化 MSE。

### 3.2 Sparse KD 保留梯度，不代表完整 KL 数值无偏

其默认 q=t 时，\(\hat t_i=c_i/N\)，有 \(\mathbb E\hat t_i=t_i\)。KL 对学生 logit 的梯度为 \(p_i-\hat t_i\)，故梯度期望正确。但

\[
\mathbb E D_{\rm KL}(\hat t\|p)
=D_{\rm KL}(t\|p)
+\mathbb E\sum_i\hat t_i\log\hat t_i-\sum_i t_i\log t_i.
\]

后两项与学生参数无关，通常不为零。应把论文的无偏结论记为目标概率/梯度以及交叉熵部分，而不扩成完整 KL 数值无偏。本方案的能量估计因为直接抽样可加损失项，能量值本身也无偏；这一点仍由普通重要性抽样给出。

### 3.3 SAS 已有完全相同的块门梯度

SAS 附录 D.1 给出

\[
\frac{\partial\mathcal L}{\partial g_B}
=\frac1{g_B}\left(\frac{\partial\mathcal L}{\partial o}\right)^\top
\sum_{j\in B}p_j(v_j-o).
\]

令 \(a_B=\log g_B\)，即是我们的 log-gate 公式。我们的 \(h_i\) 是通过当前 FFN、下一层 KV 与保护读者传回的特定 cotangent。应研究这个监督的成本与判别能力，而不把 `p(v-o)` 的微分再作为新发现。

## 4. 剩余命题与能推翻它的对照

目前可以保持的最窄命题是：**被保护支路使目标查询精确且提前可得；逐 query 独立性使完整未来教师读出的来源原子可按需访问；由此能在同入口处，以稠密 query 探针预算换取跨 FFN 的功能监督。**

这条命题有两层评价。

1. **结构与成本评价。** 比较获得同等监督信息需要的 dense 当前 query 数、FFN 重算量、next-KV 映射量、缓存生命周期及实际 GPU 延迟。若常规同层/两层蒸馏也能在同等成本下取得相同目标，应缩小或撤回成本优势。
2. **研究价值评价。** 固定 router、候选集合、硬块预算、训练样本与教师探针计算量，对比当前输出重建、next-S 正权能量、二者联合；另设置完整 next-S 教师 MSE 作为昂贵上界。若 next-S 目标没有改善实际跨模态响应或最终生成质量，结构仍可作为观测接口，压缩方法的优势尚未成立。

特别需要避免把比较写成“旧方法只有 mass，我们有功能”：VAA、SSA、SAS、SpargeAttention2、ALLOT 已经覆盖了不同程度的输出/任务目标。可解释的差别必须落在 **原子从哪里来、何时可以知道、为了知道付出多少计算、监督究竟约束哪个函数**。

## 5. 检索范围与未覆盖项

本次按能量/局部常数回归、随机教师目标、importance sampling KD、输出感知稀疏、block log-gate、跨层蒸馏及视频稀疏训练检索，并读上表所列原文位置。文献中性能数字没有用于推算 H3 收益。调度、精确 softmax 补算及 Foreign Sparse Attention 由并行的 `novelty-schedule-audit.md` 覆盖。

仍需在正式方法成型后核查：是否存在完全相同的“冻结受保护 query + 上游 query 局部教师 + 穿过非线性后的全来源随机目标”实现；真实 H3 上这一低成本监督是否比相同预算的普通重建更有效。本次已足以排除将一般能量、IPW、门梯度或输出感知作为独立创新点的写法。
