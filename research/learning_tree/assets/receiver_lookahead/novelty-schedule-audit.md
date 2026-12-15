# 接收者方法的调度、局部 teacher 与精确修复查重

核查日期：2026-12-15。本记录仅审查上一轮已经从 H3 计算图推出的对象；不把检索到的工作组合成新方法。核查范围包括下列主源的方法章节、公式和指定的作者说明。真实 H3 收益及训练效果仍未测量。

## 1. 把待查命题缩成一个接口

固定当前层入口及原模型参数。令 S 为完整执行的 query 子集，V 为采用稀疏读取的 query 子集；只干预 VV 边，其他边保持原算子。在 attention 后所有操作逐行的前提下：

1. S 行可以先执行到当前层出口，由此提前生成**真实**下一层查询 `Q_S^{l+1}`。这不是预测下一层查询，也不是复用上一层索引。
2. 当前任意 V query 行都能从同一份当前 K/V 独立完整执行。只补缺边，然后穿过原输出投影、残差、归一化、调制、FFN，得到该行的局部 dense 层出口。
3. 该行在下一层成为一个 K/V 来源；在已知且固定的 `Q_S^{l+1}` 下，来源贡献可写成 `phi_ai(x)=exp(q_a^T k_i(x)/sqrt(d)) (1,v_i(x))`。
4. 对多个局部替换，下一层分母 Z 与分子 U 的差分可直接相加。原 FFN 的非线性通过实际求值处理，不要求 FFN 线性或跨层表示近似。
5. 局部完整行还可作为正权能量目标的可查询 teacher 原子，从而为当前稀疏决策提供下一次真实读取处的监督。能量及抽样梯度的详细查重由独立记录覆盖。

适用条件来自计算依赖，适用于任何满足上述条件的 Transformer。S 的身份可以由模态、参考角色或明确选择的 query 子集决定；H3 是一个有实际研究动机的落点，并非此结论的独占模型。所谓局部 dense 精确性均相对于共同当前入口，不能推出恢复了此前整条 dense 轨迹。

**最窄的待验证贡献是 teacher 信息的可得方式和评价位点：以可提前完整执行的接收者为观察接口，把当前局部 query 的精算结果变成穿过原非线性后的下一层来源目标。**

## 2. 已有工作覆盖了哪些构件？

| 主源及实际阅读范围 | 输入与可用时点 | 动作与目标 | 重合及精确差别 |
| --- | --- | --- | --- |
| [EarlySelectKV](https://aclanthology.org/2026.emnlp-main.229.pdf)，§3.2–3.4，式1–5 | 当前层入口或 post-attention/pre-FFN 的中间状态 | 经目标层 Q 投影形成代理 query，提前计算下一层 KV 索引；最后 attention 使用真实 query | 已覆盖“路由时间前移”。没有先完整计算某些行来取得精确未来 query，也不测量上游删边经过 FFN 后对接收者的影响。 |
| [SparDA](https://arxiv.org/html/2606.04511v1)，§4.1–4.2，式3–7及算法1 | 当前层输入产生额外 Forecast；缓存的下一层压缩 K 已可访问 | Forecast 预测下一层块索引；以原 selector 的分布训练，配合 KV 预取 | 已覆盖可训练跨层选择器与预取。预测信号、监督目标和昂贵 teacher 查询的位置均与本接口不同。 |
| [MiniMax Sparse Attention 2](https://arxiv.org/html/2612.07395v1)，§3.3.1–3.3.3，式14，附录D | 目标层 indexer 使用较早层 pre-MoE residual，经目标层自身 RMSNorm/投影/RoPE | 提前2层生成索引，目标层主 attention 仍读自己的输入；训练对齐目标层自己的主分支分布 | “更早状态＋目标层投影”和 lookahead 不是新意。这里 indexer 的输入是代理 residual；没有上述完整 S 支路产生实际 next-Q 的机制。该报告发表于2026-12-04，属于本次截止日前来源。 |
| [PRR](https://arxiv.org/pdf/2606.30389v1)，§3、§4.1–4.4，式6–8；[作者实现](https://github.com/Tianyu9748/Incremental_FlashAttention) README | 当前真实 query 与历史块重要性预测 P；真正 selector 集合 A 稍后可得 | 先执行 P，后只算 A\\P，用 online-softmax 状态合并；目标是缩短 selector→attention 串行路径 | **直接覆盖当前层缺边补算与状态合并原语。** 它停在本层 attention/FFN 入口，不把上游行补算接成下一层 observer 目标。论文把 P\\A 也保留，所以修复输出覆盖 A∪P；不能将其“全覆盖”说成严格等于仅在 A 上执行。 |
| [FlashInfer attention-state 说明](https://docs.flashinfer.ai/tutorials/recursive_attention.html)，完整 merge 定义与应用 | 固定 query 对各个不交 KV 子集的 `(output,LSE)` | 按稳定缩放归并局部 attention 状态 | **直接覆盖 Z/U 可加与局部 softmax 合并。** 替换一个来源等价于减旧原子、加新原子，是此代数的直接延伸；它本身不构成新数学。有限精度减法稳定性仍需处理。 |
| [SparsePR 作者项目页](https://pardistaghavi.github.io/SparsePR-website/)，Method、RCP/PFRR 说明及消融表 | 当前同一次 attention 的 query/K/V 及少量 exact query probes | 根据响应分组；用探针的当前 attention 残差拟合仿射修正 | **已覆盖少量完整 query 探针与当前调用的残差校准。** 我们的局部 teacher 跨原 FFN 和 next-KV 后，以真实下一层 S 读取为对象；不是把当前 residual 再作一次仿射拟合。其 arXiv HTML/PDF 本轮工具未能打开，因此对其完整附录的排除仍未完成。 |

### 两个更广的已有谱系

[TeraPipe](https://proceedings.mlr.press/v139/li21y/li21y.pdf) §3.1–3.2 已明确利用 token 的依赖关系和逐位置 FFN，把一个序列的不同片段安排在不同层并行执行。它依赖自回归前缀闭包；H3 全局非因果 attention 需要当前完整 K/V 才能完成 S，且不能让 S 在未知下一层 V 状态时无限前进。**按依赖图提前执行部分行属于成熟程序思想，不宜单独包装成新调度原理。**

[Foreign Sparse Attention](https://openreview.net/pdf/9945acb85d763b702fd9834e828e9970cbf5a7fc.pdf) §3.2 的原 PDF 搜索摘录说明：以 teacher 上一组输出作为 student 组入口，组内 student 连续传播；采用 pre-WO 的逐头输出 MSE，并可缓存 teacher 激活。这表明“固定切口、局部蒸馏、冻结其余部分”已有直接先例。此处完整 PDF 打开遇验证页，只把可核对的§3.2摘录作为证据；没有据此声称看过整篇。

## 3. 哪些表述应当收回或收窄？

以下宽表述不能承担新颖性：

- “用下一层的信息帮助当前稀疏。”方向过宽，lookahead、跨层预测、蒸馏已经覆盖大量相邻机制。
- “局部补算少量 dense 行。”SparsePR 等已使用完整 query 探针。
- “用 softmax 分子分母增量修复。”FlashInfer 和 PRR 已给出同构构造及实现。
- “保留多模态边。”这是约束选择，单独既不是几何结论，也不是新的最优性准则。
- “在后续功能处监督。”需进一步明确实际监督数据怎么获取、是否只需局部 teacher 查询及如何计入成本；一般输出蒸馏的表述不足以区分。

本轮已读主源**没有覆盖完整的这条因果接口**：

`先完成受保护 query 行 → 真正的 next-Q → current-query 局部 dense → 原 FFN/next-KV → 固定 next-reader 的 teacher 原子/实际通信误差`。

这是一项有限范围的“未找到同机制”判断。它支持保留这个窄命题继续验证，不能支持“首次”“从未有人”“新 softmax 数学”等结论。

## 4. 应把什么作为下一步有区分力的比较？

同一模型、同一当前层输入、同一稀疏 router 家族、同一完整成本预算，比较三个监督位点：

1. 当前 attention 输出误差；这是局部 reconstruction 范式。
2. 当前完整 block 出口的 hidden-state 误差；纳入原 FFN 非线性。
3. 本接口的下一层真实 S 读出误差/能量；允许 hidden-state 偏差落在接收者不敏感方向。

三者使用相同的局部 dense 行 teacher 预算，报告 probe 的缺边 QK/AV、额外 FFN、next-KV、S 读出、状态生命周期及真实时延。若(3)在跨模态一致性上不能优于(1)/(2)，仅凭更复杂的执行接口还不足以主张方法贡献。若出现差异，则需要分析跨层读取为何改变块选择排序，并验证这种差异对完整生成的影响。

训练免计算目标与推理期 repair 也应分开评估：前者可把昂贵局部 teacher 查询仅留在训练阶段；后者每次推理都实际付出 probe/refinement 成本。现在可证明执行合法和目标可构造，尚未证明任一选择器优于等成本基线。

## 5. 来源定位与审查记录

下列 ref 供本轮主代理重新打开来源后引用；它们不是永久 bibliographic ID。

| 来源 | 关键定位 | 本轮 ref |
| --- | --- | --- |
| EarlySelectKV | PDF pp.4–5，§3.2–3.4；式3代理 query、式4 ES-Mid | `turn265093760view1`、`turn908185328view2` |
| SparDA | §4.1式3–5、§4.2式6–7、算法1 | `turn265093760view2`、`turn722344936view1` |
| MSA2 | §3.3式14、2-layer pre-MoE tap；附录D复用与lookahead区分 | `turn737646959view0`、`turn420666444view1` |
| PRR | §4.3式6–8，PDF p.6；P\\A保留见PDF p.2 | `turn722344936view0`、`turn391730887view0` |
| FlashInfer | attention state定义、disjoint merge、结合交换性质 | `turn401370320view4` |
| SparsePR | 作者页Method/PFRR，完整论文未成功读取 | `turn980577337view2` |
| TeraPipe | §3.1–3.2，PDF p.4，token与FFN依赖 | `turn401370320view5`、`turn737646959view2` |
| FSA | 原PDF第2–3页方法搜索摘录，完整打开受验证阻挡 | `turn129003475search24`、`turn129003475search26` |

补充核查而未作为最窄对照展开的原文：DejaVu §4.3（[PMLR PDF](https://proceedings.mlr.press/v202/liu23am/liu23am.pdf)，`turn420666444view2`）以层间表示缓变支持异步预测；ScoutAttention §3.3（[arXiv](https://arxiv.org/html/2603.27138v1)，`turn722344936view2`）使用预测 next-query 在 CPU 提前计算；PipeFusion §3.3（[arXiv v4](https://arxiv.org/html/2405.14430v4)，`turn737646959view1`）使用上一去噪步的 stale 激活打开跨层 patch 管线。它们说明提前执行、近似状态和调度已有丰富研究，也分别显示与本接口“共同当前入口下真实 S next-query”假设的差别。
