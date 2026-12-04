# 原始40步实验族：五源配对、时间观测与整网旁路

2026-11-28。使用 experimental-design skill。本文建立待运行的实验族与资产契约，没有新增 GPU 作业或成片。**一个实验族严格定义为一个冻结方法 recipe × 同一组5个来源 × seed42，共5条质量原片。** 引用多个实验族来回答一个问题的集合称为“比较组”。重复计时不增加独立来源数，也不增加质量原片数量。

## 1. 共享对象与已有证据

五个来源沿用最近五源筛查：`vbi_0632`、`vbi_0016`、`vbi_1095`、`vbi_0440`、`vbi_0616`。前3个来自已有50源评分尾部，0440来自明显运动幅度差，0616接近端点latent距离中位数。它们是已接触的开发筛查来源，不能记为未见泛化集。所有族使用同一原图、完整提示、负提示、seed42、81帧、832×464、16fps；原图与提示身份从旧五源manifest导入，禁止靠ID猜测路径或重写提示。

原始40绑定为 Wan2.2 I2V A14B 原始权重、15H+25L、双CFG3.5、shift5、原生order2 UniPC。与D4的checkpoint、CAL、scheduler和参考视频分别建身份。原始时间表取本轮已核对的40个model timesteps及41个FP32 sigmas。模型时间坐标为实际 timestep/1000；solver独立使用原生sigma，不把trunc后的组合函数当作光滑sigma函数。

参考：[原始40契约](https://github.com/Qesire/FFNDS/blob/8ddfeeab7e531249b662c72fb7987368d933aa6c/research/20261128/topology_geometry_40step/forty/CONTRACT_AND_COST.md)、[整网响应推导](https://github.com/Qesire/FFNDS/blob/8ddfeeab7e531249b662c72fb7987368d933aa6c/research/20261128/topology_geometry_40step/temporal/REDESIGN.md)、[五源选择](https://github.com/Qesire/FFNDS/blob/8ddfeeab7e531249b662c72fb7987368d933aa6c/research/20261128/graph_state_implementation/five_source_pilot/EXECUTION_PLAN.md)。

## 2. 实验族与比较组

### 2.1 主实验族：7族、35条质量原片

| 实验族 | 五条视频的方法 | 冻结原生完整步数/源 | 目的 |
|---|---|---:|---|
| `n40_dense` | 原始双CFG40步Dense | 40，80次分支求值 | 所有native40族共享的参照 |
| `n40_layer_w4_host` | 当前逐层selected/P64结构，expert-local W4，无损host状态 | 11个anchor步；其余29步逐层hit | 原始40下逐层机制的起点 |
| `n40_layer_w8_host` | 同一机制和状态，仅改为W8 | 6个anchor步；其余34步逐层hit | 长复用收益与误差增长 |
| `n40_flow_hold_s18` | 整网guided flow最近原生值复用 | 18，36次分支求值 | 保留同样调用预算的零阶参照 |
| `n40_flow_vgen_s18` | 实际模型时间上的velocity generator reference | 18，36次分支求值 | 速度历史的低维动态参照 |
| `n40_flow_scalar_s18` | 时间方向＋当前输入模长校正 | 18，36次分支求值 | 输入模长是否已足够 |
| `n40_flow_ms_r2_s18` | 当前输入方向驱动的rank2多割线 | 18，36次分支求值 | 输入方向是否带来增量预测约束 |

比较组 `N40_LAYER_REUSE` 引用 Dense、W4、W8三族；`N40_FLOW_DIRECTION` 引用 Dense、hold、vgen、scalar、MS-r2五族。Dense只生成一次5条并通过身份复用。全部主族独立原片共35条，而不是每个比较组再复制一套Dense。

条件推进族 `n40_flow_ms_r3_s18` 增加5条，用相同4个历史原生观测，仅放宽有效秩。压力预算 `S14` 预先固定，只有S18机制与质量达到推进条件时，才为MS-r2和velocity参照分别新增5条。主阶段不自动启动这些扩展；全部列出时上限为50条独立质量原片。

### 2.2 逐层比较的存储边界

直接BF16迁移的双CFG low阶段主体缓存约90.792GiB，尚未含权重与工作区。W4/W8比较为隔离窗口效应，固定**无损host cache＋有界layer staging**，原生P教师权重可用性与所有host/device传输均进入计时。cache键至少为`request/expert/branch/layer/anchor_step`，两分支分开。

这是资源可行的待实现布局契约，不代表现有runtime已经具备该能力。启动前必须验证host内存、锁页预算、GPU staging/workspace和异步事件顺序。若实际机器容量不足，两个族都保持`RESOURCE_BINDING_REQUIRED`；不得只为某一族静默切成INT8或r512以强行运行。压缩策略另建新recipe，避免与窗口变化混淆。校准的A0、selected通道与attention transforms必须来自对应original40权重；D4的学习资产不得直接冒用。

W4原生步为`[0,4,8,12,15,19,23,27,31,35,39]`；W8为`[0,8,15,23,31,39]`。末步39没有未来hit，执行原生输出但不构建未来缓存。两族所有40步仍执行网络各层，不能把anchor数量称为全部network调用数。

## 3. 整网预测器的共同时间预算

主时间表S18固定为：

```json
[0,1,2,3,9,14,15,16,17,18,24,28,31,33,35,37,38,39]
```

它包含6个high、12个low完整步；每expert前4步完整，支持rank2/rank3的共同冷启动。其余22步只预测guided flow。实际模型时间的同expert相邻原生跨度最大0.128。所有预测器使用同一个表，不自适应多查询、不回退重算、不使用候选内部P教师。solver历史依原生规则继续，expert切换仅隔离预测器状态。

压力S14为：

```json
[0,1,2,3,8,14,15,16,17,18,24,30,35,39]
```

它包含6H+8L，14个完整步、26个预测步，28次分支级原生求值/源；同expert模型时间跨度最大0.303，明显强于S18。它作为预登记压力扩展，避免首轮所有预测器都因过长外推而失去辨别力。

每一步在调用native或修改预测器历史之前生成forecast；若该步原生执行，可免费记录forecast与该候选当前latent处的原生guided flow之差。结果只能更新未来状态。最后39步原生执行并不清除以前的latent与UniPC历史误差。

## 4. 三个预测器与一个零阶参照的精确定义

四个族最多读取最近4个**同expert、同request、同条件**原生输入输出对。预处理、指导权重及数值格式冻结。输入坐标为`xi=[vec(z)/sqrt(D), model_timestep/1000]`，D=2026752，时间系数固定为1；这里是本次预登记的量纲选择，后续改动须形成新版本。所有Gram/小矩阵分解使用FP64，向量存储与主要作用使用FP32，模型本体保持原生精度。预测flow在进入solver前转换为所绑定的原生guided读出dtype，不能借dtype改动改变比较分母。

### Hold

使用最近一次原生guided flow，四个冷启动点和全部S18原生点仍照常执行，维持相同调用预算。

### Velocity generator reference

这是自建的数学对照，**不是D3-Cache官方实现复现**。最近4个原生输出按生成调用顺序排列，并保留严格下降的真实模型时间，令`q_i=[v_i/sqrt(D),1]`，用相邻时间差拟合

\[
L\approx[ (q_{i+1}-q_i)/(t_{i+1}-t_i)] [q_i]^\dagger.
\]

最多保留3个有效方向，相对奇异值截断1e-4；对当前时间差计算`exp((t_s-t_a)L)q_a`，再取flow分量并恢复尺度。采用低秩因子的小矩阵指数作用，不物化D×D矩阵，不把相隔多个非均匀步的anchor转移误当单一步的DMD映射。原生时间严格单调，不应出现零分母。出现非有限值时记录失败，不增加native查询来隐藏失败。一个恒定flow、一个自治仿射flow的数值验收应先通过。

### Scalar-input-response control

这是受RFC式16启发的**guided-flow边界对照**，不是官方RFC全模块复现。用最近4个原生输出，对真实模型时间做经过跨度归一化的二阶时间拟合，得到当前预测变化方向`d_time`；用最近两次原生观测的`||delta_v||/||delta_xi||`乘当前`||xi_s-xi_a||`确定幅度。方向范数或输入分母小于1e-12时按预登记规则退化为hold，不增加调用。它与MS使用同样的当前输入定义，区别集中在是否利用输入方向。

### Input multisecant rank2 / rank3

最近4个原生对以最新原生点为anchor，形成3列输入割线S和3列输出割线Y，按S的SVD截断到rank2；rank3族只改变rank上限。输出为`v_a+Y S_r^dagger (xi_s-xi_a)`。相对奇异值阈值同样固定1e-4；秩不足时使用可识别的较低秩，无有效方向时hold。每步记录有效秩、奇异值、系数范数、正交缺陷与实际时间跨度。使用4对原生历史的实际状态容量单独记载，不套用仅存r个割线的最小内存表。

该组固定的是native-call预算、可用原生历史池和当前输入定义。不同算法的实际状态与收缩成本仍按各自实现报告；有4条历史不意味着状态字节完全相同。它检验有限表示预算内的预测效用，不声称当前latent超出了完整执行历史的信息。

## 5. 资产树：一次收集可以服务什么

| 资产层 | Producer | 核心字段与形状 | 可复用范围 |
|---|---|---|---|
| 请求输入 | 冻结cohort+原生预处理 | source、prompt、seed、图像/条件身份、初始latent、geometry | 同一native40请求所有族；不能跨checkpoint当作同轨迹 |
| 原生40绑定 | native runner preflight | weights、CAL、model_class、dtype、expert、sigma、model_timestep、UniPC字段、版本 | 所有同绑定族 |
| Dense视频与指标 | `n40_dense` | 5原片、final latent、固定VBench输出、热计时 | native40比较组共享；D4视频不可替代 |
| Dense轨迹 | 单独标记的采集pass | 41个latent、40个guided flow、实际时间、solver状态schema | 开环回放、表示检查、图示；不得向候选闭环注入未来标签 |
| 学习资产 | 独立CAL原图/提示与original40权重 | FFN A0/selected/modes，attention projection/transform，训练recipe | 同算法版本的逐层族；不由五源评分反复调参后宣称确认性 |
| 候选轨迹 | 每族自己的闭环执行 | 当前z、v_pred、原生刷新值、expert、scheduler状态与响应history摘要 | 本族诊断；不得替代另一族的当前teacher |
| Shadow teacher | 候选的保存输入＋原生denoiser-only调用 | 原生v_u/v_c组合后的v_g、预测误差、查询次数 | 只作事后机制诊断，不回写预测器/solver |
| 聚合与对照 | 固定评测版本 | source级配对表、完整原片、montage映射、异常/缺失 | 同比较组；帧、token、step不充当独立样本 |

全FP32的41个latent＋40个guided flow最小主体为0.61157GiB/源，5源3.05785GiB；不含solver快照与格式元数据。无需默认保存全部40层激活、全量Q/K/V或N²logits。逐层诊断仅选layers `[0,19,39]`、steps `[1,9,16,24,36]`、两CFG分支，保存P64与固定H256以及必要小Gram；全位置统计在线归约后落盘。

Dense采集pass不作为干净计时。可以复用其经身份核对的质量原片与轨迹，但性能数字来自关闭观测导出的正式pass。已完成且完全匹配的native40参考可复用质量资产；新硬件/后端/数值路径需要同环境时间参照。

## 6. 最小Shadow诊断和公平成本

所有整网预测族在步骤`[6,21,32]`保存候选自己的当前模型输入与实际送solver的预测。三步在S18和S14中均为预测步。生成结束后，用原生双CFG denoiser-only对这些输入求teacher，不推进solver、不更新预测器。每源额外6次分支调用，每族30次；该成本在诊断账本中独立列出，不能混进加速臂，也不能藏起来。

**方向机制的主比较使用同窗口交叉回放。** 对一个`(source, history_owner, step)`窗口，固定同一当前输入、同一expert/条件/CFG、同一最近4个原生输入输出对，然后将hold、velocity-generator、scalar、MS-r2四个冻结预测器全部重算一次，对同一个native teacher计算误差。`history_owner`分别为四个生成族；它决定这个窗口的闭环来源，不决定哪一个预测器可以参与比较。各预测器的原生历史、当前状态和teacher完全相同，因而窗口内差异可用于辨认预测规则。仅比较各算法各自闭环轨迹上的teacher误差，会混合不同历史与状态的难度，不能单独证明输入方向的增量作用。

这些历史由候选保存的完整z轨迹、原生步guided flow和原生步掩码重建，不需要额外存储大量中间层快照。每个历史输入都必须来自对应原生调用之前的实际模型输入，原生标签取该调用真实guided输出；预测步的伪标签不得混入原生历史池。

主估计先在窗口内配对，再按source聚合。对每个source，以四个history owner等权、三个shadow step等权平均每个预测器的相对L2误差，得到`E[source,predictor]`；比较MS与各control的差值以及`(E_MS+1e-12)/(E_control+1e-12)`。五个source为五个独立分析单位，60个窗口不记为60个独立样本。另按history owner分别报告，保留候选自身轨迹上的原始teacher误差作为闭环诊断。任何预登记窗口缺失时，主机制结论记INCONCLUSIVE，报告缺失而不静默改变owner权重。

四个history owner × 五个source × 三个shadow步共60个native teacher窗口，仍只需120次分支求值；交叉回放得到240个预测误差，无额外原生查询。整片质量仍比较每个族自己的五条闭环视频，不能用交叉回放输出替代成片。

主阶段四个flow族的干净生成共20条视频、720次原生分支求值；三点shadow另120次。共享Dense5条需400次分支求值。逐层两族仍各有5×80次网络分支调用，只是模块内部分别有anchor/hit；不能按其少量anchor数计算整网加速。运行预热、失败尝试、重做和采集pass全部记录，不能只报成功视频的最低调用数。

## 7. 结果判据与推进

所有5源先报告完整逐源配对：native40 Dense为质量参照，W4为W8的窗口参照，flow四族使用共同native调用预算。最终latent相对L2、RGB RMSE、VBench imaging/aesthetic、主体与背景一致性、motion_smoothness以及动作相关时间差分/光流分别保留。最终成片判断保留用户原始意见。

建议以预登记的工程筛查阈值推进，不把5个已接触来源说成总体非劣证据：

- 数值/结构：5/5完整解码、81帧、分辨率/CFG/schedule正确、无非有限值、没有未计入的额外native调用。
- 质量自动筛查：相对同绑定Dense，imaging/aesthetic均值损失各≤1pp、任一来源损失各≤3pp；主体一致性和motion_smoothness均值损失各≤1pp。缺失评分记INCONCLUSIVE。阈值是本次工程选择，须由root统一冻结到全套指标规范；自动通过保留`HUMAN_REVIEW_PENDING`。
- 方向机制：MS对velocity参照及scalar对照分别比较，使用同窗口交叉回放的source级均衡均值relL2，至少4/5个source更低且五源中位误差比≤0.90；比值在每个source内以共同12窗口均值计算。另报各history owner与原生检查点innovation。该判据支持同输入、同历史条件下有限预算预测规则的增量效用，各候选自身轨迹teacher误差单独只作闭环诊断。
- 速度：主阶段每源一次正式热计时用于筛查；仅对质量通过且显示收益的少量族补交错重复。中位加速不足1.05或与重复噪声不可分时记TIMING_INCONCLUSIVE，不据一次计时宣布胜出。
- W8从W4稳定性结果推进；整网路线独立于逐层是否成功。S14仅在S18机制和质量通过后进入，并重新列为独立recipe×5源，结果不能追记到S18名下。

存在OOM/非有限值等相同根因时停止同族剩余浪费运行，保留已完成/缺失/失败状态。普通质量下降仍完成该族5条以保持配对，不按有利来源筛掉结果。

## 8. 当前完成状态与硬依赖

本文件完成了family定义、共同时间表、方法数学语义、预算和资产复用范围。所有新native40 runtime族仍需真实入口绑定及数值验收。执行前硬依赖为：原始权重与推理环境可用；cohort原图/提示解析成功；native40 Dense预处理、expert、CFG、solver一致；layerwise的新CAL及无损host staging实现；flow predictor模块与固定调度接口；候选自有状态隔离；固定评测工具可用。缺失项明确标`OPEN_BINDING`或`RUNTIME_REQUIRED`，不能由文件存在改成READY。
