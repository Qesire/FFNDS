# 第十讲的针对性查新边界

日期：2026-12-15。对象是 [10的具体构造](10_H3_CAUSAL_RECEIVER_SPARSITY.md) 与 [10A的训练目标](10A_RECEIVER_ENERGY_AND_BLOCK_TRAINING.md)。先形成原图推导记录 `assets/receiver_lookahead/DERIVATION_FREEZE.md`，再对照相关工作。下列文献负责定位已有数学与机制，不作为本方法的拼装来源。

## 0. 扩展查重后的收束

后续核查已经覆盖上一轮列出的局部 teacher、分支调度与随机目标缺口。完整比较与模态分块推导见 [第十一讲](11_H3_METHOD_CORE_AND_MODAL_GEOMETRY.md)；逐源阅读范围见 [调度核查](assets/receiver_lookahead/novelty-schedule-audit.md)与[目标核查](assets/receiver_lookahead/novelty-energy-audit.md)。

| 直接近邻 | 已明确覆盖的部分 | 应保留的精确差别 |
| --- | --- | --- |
| [Test-time regression, JMLR 2026](https://jmlr.org/papers/volume27/25-0903/25-0903.pdf)，Eq.50 | 正权平方能量以 attention 加权均值为极小点 | 昂贵教师来源原子如何从上游局部 query 跨 FFN 取得 |
| [Sparse Logit Sampling, ACL 2025](https://aclanthology.org/2025.acl-long.885.pdf)，§4、A.6–A.7 | 随机稀疏教师目标与期望梯度 | 它先完整运行教师；本构造研究首次目标求值的局部访问 |
| [SAS](https://arxiv.org/html/2609.13141v1)，D.1 | 块 log-gate 及其下游梯度；换元后公式相同 | 特定 next-S 监督的取得成本与作用位点 |
| [Value-aware Approximate Attention](https://aclanthology.org/2021.emnlp-main.753.pdf)，§3；[SSA](https://arxiv.org/html/2511.20102v2)，§5 | 输出感知目标、full/sparse 输出空间对齐 | 原子是否跨原非线性、是否需要整份教师前向 |
| [PRR](https://arxiv.org/pdf/2606.30389v1)，§4.3；[FlashInfer](https://docs.flashinfer.ai/tutorials/recursive_attention.html) | 缺边补算、attention 状态合并 | 下一次实际读取的目标构造；加法原语本身不新 |
| [SparsePR 作者方法页](https://pardistaghavi.github.io/SparsePR-website/) | exact query probes、响应分组、当前调用仿射残差校准 | 当前 query 精算穿过原 FFN/next-KV 后成为下一层教师原子 |
| [MSA2](https://arxiv.org/html/2612.07395v1)，§3.2.2、§3.3 | selected-set sparse KL 无 dense teacher、早层 residual 驱动 lookahead | 原完整 S 行产生真实 next-Q；抽样目标对应全来源能量 |

据此，正权回归、IPW、门控导数、少数 dense query probes、补缺块与广义 lookahead 都不承担独立新颖性。最窄的待验证命题是：**受保护支路使真实下一层 query 提前可得；当前 query 的独立求值使穿过原 FFN 的完整未来教师原子可按需取得；这种访问机制能否以较低实际成本提供更有用的稀疏监督。** 此条件可出现在其他 Transformer 中，不能称为 H3 独占定理。

已读来源没有覆盖整条访问链；这仍是有限检索结论。SparsePR 的本轮完整论文访问未成功，作者方法页支持的比较范围已在独立记录注明。相同 router/硬预算/probe 成本下，当前 attention 重建、当前 block 出口重建与 next-S 目标的比较，是最直接的贡献检验。

## 1. 要查重的是哪个完整对象？

共同入口固定，只近似当前VV；S行精算后使实际next-Q_S提前可得；当前任意视频query行可独立执行局部dense；跨原FFN/next-norm/RoPE得到其下一层来源贡献；按ΔZ/ΔU修补真实接收者，或用局部dense来源原子训练当前VV的功能目标。

单独的“下一层”“抽样”“控制变量”“输出蒸馏”都是宽泛标签。查重需要逐项比较查询来源、被近似的算子、在线可得信息和实际优化目标。

## 2. 最邻近的机制与区别

| 主源与读取范围 | 已有机制 | 已覆盖的部分 | 与本轮具体构造的关系 |
| --- | --- | --- | --- |
| [EarlySelectKV, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.229.pdf)，摘要、方法图与前置query说明 | 由更早hidden state形成代理query，提前选择下一层KV，最终attention使用真实query | 路由时间前移、跨层代理与系统调度 | 本轮利用完整S支路获得实际next-Q；用它观测当前VV补算穿过FFN后的后果，不只是提前KV索引 |
| [SparDA](https://arxiv.org/html/2606.04511v1)，§4.1–4.2 | 增加Forecast投影，训练预测下一层块选择；以原selector分布作监督，配合offload预取 | 可训练lookahead选择与隐藏通信延迟 | 本轮query无需Forecast；10A监督是下一次真实跨模态读出所定义的能量，目标来源由局部current-query精算取得 |
| [Efficient Attention via Control Variates, ICLR 2023](https://arxiv.org/pdf/2302.04542)，摘要、问题定义与控制变量视角 | 从random-feature attention分析控制变量，构造更灵活局部估计 | 控制变量作为attention近似的一般统计工具 | 本轮差分估计对象是完整上游行经非线性后对固定未来读者的贡献。控制变量本身不应作为创新点 |
| [vAttention](https://arxiv.org/html/2510.05688v2)，§4与理论说明 | 确定性重要来源加长尾抽样，分别估计当前attention分子、分母，并用误差预算控制采样 | 对softmax求和进行抽样、关注分母和输出误差 | 本轮昂贵查询发生在前一层视频query，之后跨原FFN成为下一层来源；正权能量使用抽样目标梯度，避免随机比值标签 |

vAttention的公开正文用CLT近似和估计方差设置部分预算，文中亦讨论保守Hoeffding替代。其“verified”名称不能直接作为任意小样本、未知重尾或本方法跨层补算的严格有限样本证书。

这些来源没有在已读部分给出本轮的整条H3因果构造。上面的第0节扩展了分支提前执行、局部teacher求值、跨层函数蒸馏及随机二次目标的核查。有限查新不能推出领域内从未有人提出相同方案。

## 3. 哪些数学不主张独创？

程序依赖允许重排、softmax分子分母按来源可加、重要性抽样无偏、正权平方损失的极小点是加权均值、链式法则与RoPE正交运输，均是一般数学/程序结构。

本研究可形成的具体贡献应是：在原H3保护策略已支付的S支路中，识别并实现实际future-query接口；证明current-query局部dense能够提供跨FFN的可加通信目标；以该目标学习细粒度VV支持；在相同完整成本下证明比仅看即时attention统计更有效。

目前前两项有结构证明与合成数值证据；训练目标已推导并验证能量/块门梯度；训练、真实H3质量和GPU速度没有本轮结果。文献中的LLM吞吐或质量数字不转写成本方法的预期效果。

## 4. 研究谱的收束

| 原研究枝 | 本轮具体落点 | 下一个能改变判断的证据 |
| --- | --- | --- |
| S03/S09 条件中继、双向通信 | 实际next-S queries与来源ΔZ/U | 当前误差排序与下一次/最终功能排序是否分离 |
| S07/S10 原位置、时间覆盖 | 随原位置运输的观察场；原query tile抽样 | 不同原几何区域中缺陷方向与抵消的实测 |
| S12/S13 FFN近似 | 原逐行FFN替换后同一接收者接口 | FFNDS的局部误差经后续读取是否具有新的低成本判别 |
| S22 稀疏适配训练 | 正权来源能量与current-VV块门梯度 | 同router/预算/teacher查询成本下的硬稀疏收益 |

主线收束到这一条计算链。其他摘要、低秩与通用稀疏方法保留为清楚的对照，不以数量增加替代这个对象上的证据。
