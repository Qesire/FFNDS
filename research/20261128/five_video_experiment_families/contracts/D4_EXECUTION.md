# D4 C-only 执行合同与独立设计审查

2026-11-28。审查对象：`protocol/SUITE.json`、四个`families/d4_c*/SPEC.json`、`tools/build_suite.py`、`tools/plan.py`及`builders/compile_c64.py`。本文件定义GPU实现者需要兑现的接口，并记录当前静态审查结果；**C-only codec、P底座选择、采集和安全prefix-fork尚无已验收的真实模型adapter**。CPU离线basis编译器不等同于上述runtime。

## 1. 审查结论与必要改动

当前生成的四个recipe满足预定2×2关系：

| 配对 | 当前recipe真实差异 | 因果解释 |
|---|---|---|
| `d4_c64_sidecar` / `d4_c64_decoded` | `probe_base_policy`、`dynamic_exact_C_P_sidecar` | 相同C-only basis与码字，在P处选择精确或解码底座；自然生产布局另有sidecar容量差 |
| `d4_c128i8_sidecar` / `d4_c128i8_decoded` | 同上 | 相同INT8分组、scale与码字，仅改变P底座接口及sidecar存储 |
| 任一固定P策略下INT8 / rank64 | codec、encoder资产、INT8格式 | 相同C主码字预算的不同资源转换；不解释旧joint159压缩的全部损失 |

所有P教师定义、A31、rho、alpha6.4、截距惩罚、FFN和high attention均保持原约定。两个机制问题具有区分力，使用同一组20候选质量原片足够组成两个比较组。

以下审查条件已由主planner落实：

1. 观测配对recipe在去掉上述两个P字段后必须完全相同。仅核对codec、asset和alpha不足以拦截未来误改FFN、rho或截距等字段。
2. INT8的独立机制回放不依赖C64 basis。完整比较组可以等两者齐备；单族diagnostic不应被无关basis构建阻塞。
3. prefix-fork既不提供整请求延迟，也不提供自然生产布局的峰值显存。共享原始锚和恢复快照会改变峰值。两项资格都应明确为false。

## 2. 基础运行身份

从已冻结真实cohort取完整输入图、prompt、seed42与source_cluster，不能只用source ID重建文本。五源依次为0632、0016、1095、0440、0616，均保留`vbi_`前缀。使用D4原权重、同一蒸馏／采样器、原CAL和方法绑定，HHLL四步、40层、N=31668、40head、head_dim128、FFN宽5120/13824、selected2560、tile8192。

直接或完整请求的预期逻辑计数继续为：160 attention sites、80 anchors、80 hits、5120 native probe query rows；FFN为80 anchors、80 hits。C-only编码40次（low step2，每层一次），C-only hit40次（low step3）。额外native H诊断查询须独立记账，不进入这些生成调用预算或正式计时。

每个family receipt必须包含：suite/recipe身份、模型与CAL身份、实际adapter源文件身份、原始输入与初始latent/noise身份、P坐标身份、basis/格式身份、计数器、4步trace、final latent及视频文件身份。任何不支持的recipe都应停止并报具体缺项，不能执行frozen后仍标候选名。

## 3. 张量类型与生命周期

物理布局以当前legacy cache为准，典型存储为：

| 字段 | 类型与形状 | 生效范围 |
|---|---|---|
| C | BF16 `[40,N,128]` | low anchor step2的标准化遗漏贡献 |
| A | BF16 `[40,N,31]` | 原anchor设计特征，四族都保持完整 |
| rho | FP32 `[40,N,1]`或等价广播布局 | 原signed质量字段和fallback语义 |
| P | 64个不重复原token行号 | 原冻结观测顺序 |
| rank code | BF16 `[40,N,64]` | 同一source、layer的step3读取 |
| INT8 code | INT8 `[40,N,128]` | 同上 |
| INT8 scales | FP32 `[40,248,128]` | 原token连续128行的完整组 |
| exact C_P | BF16 `[40,64,128]` | 仅sidecar族的生产状态 |

分支状态绑定`request/source/expert/layer/anchor_step`，不允许因shape相同在source或layer之间复用。A、rho和current native输出不能被codec原址写坏。当前low anchor仍返回原native attention输出，新编码只影响未来step3。

同一codec的两族加载完全相同basis或scale格式；运行收据须核对实际字节身份，不能只核对逻辑asset ID。首次GPU接通可使用显式BF16重建C的参考路径核验，再用tile/fusion优化，必须保持声明的cast位置与数值oracle。

## 4. 128-token量化组与P/H面板

N=31668时共有248组，前247组各128行，最后一组52行。原行号p的组号为`p//128`。分组身份在收集P、H、tile或重新排序后保持不变。

对原始anchor的每个head、group、channel，计算FP32最大绝对值与`scale=max_abs/127`。零组按冻结格式使用单位scale与零码；非零组的scale须为有限正值，否则报告数值故障，不静默更换规则。原BF16 C转FP32后，按照固定round-to-nearest-even及[-127,127]范围得到码字。解码及其进入原底座运算的cast次序须在adapter receipt中冻结。

**P64＋H448只是观测抽样，不能用这512行重新估计128-token组的最大值。** 正确的面板必须保存以下两者之一：

- 被采样行的原group ID，以及从完整原组取得的scale与该行真实码字；或
- 对每个涉及的group保存全部真实C行及group边界，离线严格重算同一个scale。

默认采用第一种。记录group的原始行数、scale dtype、rounding与码字身份；最后一组只使用52个真实token参与统计。P行顺序遵循原observer IDs，H按ASSET_CONTRACTS中的数据无关SHA规则提前选取448个独立非P行，与P合为512行；不能用压缩后的第i行取代原token坐标。

rank64的逐行编码可在面板C上重放，只要使用同一冻结basis和相同乘法／cast规则。其basis必须来自三CAL全anchor token的未居中二阶矩。生产读取冻结BF16 basis位模式；`C@B`以FP32累积、关闭TF32，code以RNE舍入为BF16；`code@B.T`以FP32累积，再以RNE舍入BF16进入原底座。INT8以FP32执行`code*scale`后同样舍入BF16。编译器导出的FP32 basis只用于审计，不替代生产basis。允许fused kernel兑现同一数值合同，但必须和这个显式参考路径做目标设备核验，不能让两种P接口使用不同版本。

## 5. P底座与教师的时序

在每个low hit层：

1. 读取该候选自身当前层输入，计算原Q/K/V、selected支持响应、当前V矩和当前特征。
2. 按原P坐标构造X_P，A31、rho与所有原超参数不变。
3. sidecar族用原C_P构造B_P；decoded族用统一codec解码C_P构造B_P。
4. 原native P全key教师使用当前Q/K/V产生Y_P，按原ridge算法拟合。
5. 非P按同一个codec解码并读出，P最终覆写为原生教师，之后沿原Wo/cross/LN/FFN继续。

观测配对中的“同一个教师”必须限定到**同一当前输入的局部反事实窗口**。完整视频在第3步逐层推进后，各族非P误差会改变下一层全K/V；这时每族必须查询自己当前输入的native P，不得借用另一族或frozen轨迹的教师标签。冻结的是教师算子、P坐标、调用预算和数值路径，不是不同轨迹上的标签值。

固定输入的机制证书使用完整C作参考，检查`H(I-KP) delta_C D`与实际重新拟合差异。P final overwrite应等于该窗口指定原生调用的输出；如果改变了batch/backend舍入，则把该差异作为独立数值边界记录，不以理论恒等式代替数值检查。

## 6. 块尾、FFN与下一层诊断

同一当前输入的P覆写保持不变，意味着该层P FFN输入和P拟合可保持一致。因而非P的attention缺陷能够在同一实际Wo→gate→cross→LN2→FFN恢复器中重放。需要保存／绑定当前FFN恢复的全部实际输入和系数，不能用原生完整FFN代替当前近似FFN后仍称为同一尾部。

next-attention centered-logit的精确Gram需要两组全N Q/K及其正确配对。只保存P/H面板不足以计算全图精确范数。若在线归约，必须在诊断作业中说明层号、背景和读出时点；若使用抽样或随机sketch，则记录它的近似性质与误差估计。诊断成本不进入正式速度窗口。

## 7. 安全prefix-fork的状态闭包

四族在steps0/1使用相同frozen方法；step2仍返回native当前输出，codec只生成未来缓存。因此可在完成step2的scheduler更新、进入step3之前建立共同状态，前提是已通过完整运行确认各codec的前3步预测和latent相同。

共享前缀应由当前绑定重新执行，或从完全匹配且已验证的状态快照导入；现有MP4、final latent或旧收据不足以逆推出前缀锚状态。fork状态至少包括：

- step3入口latent、真实timestep/sigma/step index及当前D4 scheduler的全部实际可变字段；当前D4没有UniPC历史时应明确记为空，不添加另一采样器的历史语义。
- 当前expert/layer游标、所有40层的FFN anchor U/Y/z及其他实际reader状态；low attention route、完整C/A/rho或可重建该分支的对应编码状态。
- prompt/image条件、固定cross K/V状态、mask／位置元数据、RNG状态与影响未来执行的runtime flags。
- in-place借用或可复用scratch的ownership信息；已提交异步GPU工作须完成后再认定checkpoint稳定。
- 独立输出目录、计数器、累积事件、profile状态，以及VAE/保存阶段可能被上一分叉污染的持久状态。

每次fork必须从同一个共同状态恢复，不能从上一族step3结束状态继续。使用immutable源状态、必要的clone或经过证明的只读借用；禁止把别族输出缓冲回收到仍被未来fork读取的anchor槽。三种验收是必要的：同族fork重复结果一致、改变fork顺序结果一致、fork与完整请求的预测/latent/decoded RGB一致。MP4字节另记文件身份，若容器元数据有差异，应以固定编码器契约解释，而不影响张量等价结论。

每个family视频收据可引用共同prefix ID和其steps0–2 trace，但还要保存自己的step3 trace。逻辑上每族仍对应完整四步算法；物理计数则区分一次共享前缀与实际fork执行，不能把共用计算复制成多个实测事件。

## 8. prefix-fork实际节省的范围

对同一个source上的m个候选，完整质量请求需要4m个去噪调用；共享前缀加分叉需要3+m个。四族时是16→7；五source合计80→35，减少45次去噪调用。**这是请求结构的计数，不是墙钟节省比例**，因为anchor、hit、编码和解码的成本不同，还多出恢复／快照开销。

该优化可减少研究质量生成吞吐成本，不能把前缀从某个方法的完整端到端成本中减掉。自然生产布局的峰值也须另测：保留原始约45.4GiB锚状态，再构造候选code会增加额外驻留，fork峰值不能代表某族的真实最小状态。

默认单source顺序分叉，不在同一GPU同时保留四套码字，也不默认持久化五份全锚。资源预检须包括原始锚、当前codec、权重、工作区及restore缓冲的共同峰值；仅有“80GiB GPU”标识不构成容纳证明。存活候选的正式整片墙钟与峰值仍按独立、干净、完整请求采集，quality fork收据对这两项均不合格。

## 9. 资产复用和完成状态

静态basis、CAL、输入身份、编译产物可按绑定共享；动态码字在source/anchor身份不同后重新构建。相同prefix内跨两个P策略使用同一码字的复用需要如上状态与只读验收。闭环candidate teacher、当前K/V、拟合系数不能从其他轨迹直接借用。

每族五条quality originals固定不变。新增计时请求、CAL诊断、shadow teacher和失败重试另有producer receipt，并计入研究总成本。当前文档和planner建立的是可执行合同与依赖；只有目标设备adapter验收及真实生成收据齐全后，族才转为实际完成。
