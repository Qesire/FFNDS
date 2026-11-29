# 回到完整视频：近似边界、当前观测与闭环代价

2026-11-29。最新坐标回放证据固定为 `a6906e8f69aaf3e2e3e80a9fc68bce0dd4942f90`。本文恢复此前完整功能拓扑，并据新证据调整路线判断。**本轮应直接完成至少一条新候选的真实闭环视频；局部推导和额外局部门不再作为它的前置条件。**本文没有运行模型，也不把下面的数学账本作为新候选族。

## 1. 研究对象是有资源约束的视频生成，不是下一个局部回归系数

完整对象是固定条件、初始噪声和实现契约下的映射

\[
V_\pi=\operatorname{VAE}_{\rm dec}
\left[\pi_z\,\mathcal F_{T-1}^{\pi}\circ\cdots\circ
\mathcal F_0^{\pi}(S_0;c)\right].
\]

这里策略 \(\pi\) 同时决定哪些原生计算执行、在哪里使用近似、保存何种历史以及何时更新；\(S_s\) 是包括求解器和缓存的充分状态。目标至少有完整视频的内容、纹理和运动质量，以及端到端延迟、显存和调用成本。latent 距离与局部 flow 误差是诊断，不能替代成片目标。

此前完整分析已经覆盖这个对象：[功能拓扑与两条40步路线](https://github.com/Qesire/FFNDS/blob/9cb1894a435aab5cc197837192b61d090995e216/research/20261128/topology_geometry_40step/CORE_TOPOLOGY_AND_REDESIGN.md)、[层内和跨步因果图](https://github.com/Qesire/FFNDS/blob/9cb1894a435aab5cc197837192b61d090995e216/research/20261128/method_causal_formalization/METHOD_AND_CAUSAL_GRAPH.md)。任务加权误差、当前 P 的依赖闭包和完整求解器状态均属已有框架。最近几轮将工作集中在整网旁路类内的表示与系数；m-Hold 是其中一次坐标改变，尚不是全模型重设计。

### 两个模型目标不能互相冒充

| 研究对象 | 四步 FFNDS / D4 编码比较 | 原生 Native40 / S18 |
|---|---|---|
| 模型与时间 | 已绑定蒸馏四步，HHLL | 原始模型40步，high 0–14、low 15–39 |
| 求解器 | 四步 distill 更新，无 UniPC 多步历史 | 原生 order2 UniPC，全40次更新 |
| 当前方法边界 | 每层 attention 核心与 FFN 内部近似 | 22步完全跳过 denoiser，18步原生双CFG |
| 当前观测 | 当前全Q/K/V、selected、V矩、P64原生attention与FFN | 跳步时有当前latent、时间和历史；没有当前内部P教师 |
| 已有比较的参照 | D4 C64/INT8 相对冻结 C128 四步 FFNDS | S18 相对同源原始 Dense40 |
| 质量证据 | 四候选五源完整视频；不能称为对原生40的等价试验 | Dense40和四S18族各五源完整视频，原门均失败 |

原生40与四步不只是把循环长度改成40或4；权重、时间、CFG接口及积分状态必须分别绑定。D4编码比较的前三步相同、只改变最后low调用的40层，能较清楚地隔离表示影响。它不证明同样缓存可在原生40中长时间复用。参见 [D4执行审计](../../d4_recovery_and_conditional_cache/runtime/RUNTIME_AUDIT.md)、[Native40执行审计](../../native40_synthesis/runtime/AUDIT.md)。

## 2. 完整计算链中，哪些边仍然读取当前状态

声明轴：\(s\) 是去噪步，\(\ell\) 是40层的层号，\(b\) 是CFG分支，\(p=(f,y,x)\) 是latent视频位置。\(f\) 是视频帧轴，不能用去噪步轴代替。当前几何中latent为 \(16\times21\times58\times104\)，patch位置数 \(N=21\times29\times52=31668\)，残差宽5120、40头、每头128。宽8192是执行tile，不是信息维度。[原形状与成本契约](https://github.com/Qesire/FFNDS/blob/9cb1894a435aab5cc197837192b61d090995e216/research/20261128/topology_geometry_40step/forty/CONTRACT_AND_COST.md)

条件包括输入图像、文本/负向文本、固定图像条件张量、噪声种子、模型和时间表身份。固定条件可复用其编码；特定expert/层/分支的cross-attention条件K/V在条件和权重固定时也可复用。**cross-attention的query由当前残差流产生，不能因文本不变就把完整cross输出视为常量。**真实I2V条件进入模型；只有实际scheduler谓词成立时才存在latent前缀覆写，不能给A14B MoE一概附加该操作。

一块的实数语义可写为

\[
Q,K,V=\operatorname{Proj}\bigl(\operatorname{Mod}_A(\operatorname{LN}_1X)\bigr),
\quad O=\operatorname{Attn}(Q,K,V),
\]
\[
R=X+g_A\odot W_oO,\quad
T=R+\operatorname{CrossAttn}(\operatorname{LN}_3R;c),
\]
\[
U=\operatorname{Mod}_F(\operatorname{LN}_2T),\qquad
X_{\ell+1}=T+g_F\odot F(U).
\]

实际Q/K规范化、RoPE、偏置、时间调制和舍入边界随原实现保留。self-attention在全部时空位置间传递信息；cross-attention每个当前query读取条件；FFN逐位置变换通道。因此误差从attention进入当前FFN，又从FFN进入下一层K/V，再经最终输出头影响下一去噪步。

### D4保留的是当前观测闭环

attention hit依然计算当前全Q/K/V；selected支持来自anchor，但selected输出由当前Q/K/V计算。low底座还读取当前全V均值和逐通道尺度。\(A_{a}\) 是锚点31维特征，当前恢复设计是 \(X_s=[1,\phi_s-A_a]\)；不能把历史A31称成当前教师。P64教师是当前64个query对全key的原生注意力输出。随后逐行Wo、gate、cross、LN产生当前P64的真实FFN输入，FFN再取得当前P教师并恢复非P行。[真实low实现](../../d4_recovery_and_conditional_cache/runtime/source/attention_mass_centered_low.py)

两个P覆写使一块对同一当前输入的P输出具有原生语义，但下一层P query仍读非P位置K/V。因此P64没有沿40层形成一条与Dense隔离的精确轨道。P64是空间上的稀疏当前观测；其19/21 latent帧覆盖和同帧42条差分边也不能改写成每帧都取得了新动作标签。[已发表因果图 §2、§4](https://github.com/Qesire/FFNDS/blob/9cb1894a435aab5cc197837192b61d090995e216/research/20261128/method_causal_formalization/METHOD_AND_CAUSAL_GRAPH.md)

### N40整网旁路改变了观测位置

原生调用得到 \(v_s^u,v_s^c\)，实际引导输出为

\[
v_s^g=(1-w)v_s^u+w v_s^c,\quad w=3.5.
\]

S18跳步直接产生这一合并输出；不运行当前层，不取得P64，也没有当前两分支输出可用于分解。若两分支误差可分别观测，记共同项 \(e_+=(e_c+e_u)/2\)、差分 \(e_-=e_c-e_u\)，则 \(e_g=e_++3e_-\)。仅有guided flow不能反推出这两种误差。这里不用符号m表示共同项，以免与求解器的 \(m=z-\sigma v\) 混淆。

UniPC当前充分状态至少包括入口latent、两个converted model-output槽、last_sample，以及步号、阶数、corrector开关和时间表；预测器的原生锚点/历史另记。实际先计算 \(m_s=z_s-\sigma_s v_s\)，再UniC、滚动历史与UniP；39次入口FP32→BF16交接均已审计。专家切换清空预测器历史，原生求解器历史继续。一次原生refresh只在候选自身当前状态上得到真实flow，不会恢复Dense状态。[执行审计 §2–4](../../native40_synthesis/runtime/AUDIT.md)

## 3. 全局误差账本可以精确包含舍入，不必只给一个松上界

固定同一请求和全部随机性，令 \(F_s\) 是参考完整状态转移，\(\widehat F_s\) 是候选转移；均包含实际cast、缓存更新、CFG与scheduler操作。参考可以是Dense40，也可以是D4冻结实现，但比较中必须固定。把两者嵌入相同充分状态空间；参考不读取的候选缓存槽可以保留为辅助槽。

取终端读出 \(g=\phi\circ\operatorname{VAE}_{dec}\circ\pi_z\)。\(\phi\)可以为RGB和帧差的明确向量，也可以单独为某一评价分数。定义参考后缀

\[
G_s=g\circ F_{T-1}\circ\cdots\circ F_s,\qquad G_T=g.
\]

候选真实前缀状态为 \(\widehat S_s\)，定义一项有限作用

\[
\Delta_s=
G_{s+1}\bigl(\widehat F_s(\widehat S_s)\bigr)
-G_{s+1}\bigl(F_s(\widehat S_s)\bigr).
\]

直接望远镜求和得到

\[
\boxed{\phi(V_\pi)-\phi(V_{ref})=\sum_{s=0}^{T-1}\Delta_s.}
\]

它比较的是“候选执行到当前步，再接参考完整后缀”的相邻混合轨迹，不需要BF16可微，也不忽略未来层、求解器历史或VAE。它不是免费的诊断：全部有限后缀需要额外计算。**目前用它明确该判断缺什么；不要求先运行所有后缀才交付一条完整视频。**CPU证书仅在一个带量化、非线性模型和历史状态的合成系统核验恒等式，未冒称Wan的任务敏感度。

向量读出时还有精确账本

\[
\|\phi(V_\pi)-\phi(V_{ref})\|^2
=\sum_s\|\Delta_s\|^2
+2\sum_{s<t}\langle\Delta_s,\Delta_t\rangle.
\]

若用 \(\phi(V)=[V/\sqrt{n};\sqrt\lambda D_fV/\sqrt{n_\Delta}]\)，它同时度量RGB误差与沿视频帧轴的差分误差。这里只是一个透明诊断度量，不等同于VBench或人的内容判断。质量分数可分别保留，不必强行压成未经验证的一个总目标。

这一账本给出三个具体后果：

1. 局部flow误差降低，并未固定 \(\Delta_s\) 的任务方向、后继放大或跨步相消。合成例中每步误差从 \((1,-1)\) 变成 \((0.6,0.6)\)，每步绝对值都更小，末端平方误差却从0增到1.44。
2. 即使只有最后一步注入，局部欧氏排序也不等于任务排序。读出 \(L=\operatorname{diag}(10,1)\) 时，误差 \((0.2,0)\) 比 \((0,0.3)\) 范数小，任务误差却为2对0.3。VAE和动作读出在真实数据上的作用需要实际视频，不能从这例子猜测其数值。
3. 原生refresh使该步 \(\widehat F_s=F_s\) 时 \(\Delta_s=0\)，但此前有限作用仍然保留。恢复当前flow不是清除积累状态。

一阶任务加权形式 \(\Delta_s\approx L_s\epsilon_s\) 仍可用于解释；其跨时Gram \(\epsilon_s^TL_s^TL_t\epsilon_t\) 正是局部平均L2没有提供的内容。旧报告已有这个思想；本节的有限后缀表达只是把真实舍入和完整状态明确放回定义。

## 4. 当前观测的价值取决于任务与取得它的真实成本

把某个受限模型中的零均值未知残差系数写作 \(\theta\)，已有信息下的协方差为C，线性任务作用为L，新增观测为 \(y=O\theta+\nu\)。设噪声零均值、与\(\theta\)不相关，协方差为R。最优线性估计的任务MSE降低量为

\[
\boxed{\Delta\mathcal R(O)=
\operatorname{tr}\left[LCO^T(OCO^T+R)^+OCL^T\right].}
\]

联合高斯时它也是条件均方风险的降低；没有高斯假设时仅讨论给定二阶矩的最优线性读出。Wan的C、L尚未由现有小统计确定，不能填造实际收益。例：C=diag(100,1)、L=(0,10)时，观测高方差的第一维减少状态误差100，却减少任务风险0；观测第二维则把任务风险100完全消去。

因此正确的全局问题是：**在已有当前算子已经付出的成本上，哪种观测能减少影响动作、轮廓和纹理的剩余误差；其依赖闭包是否值得执行？**不是无条件增加probe或减少rank。

这里的“观测”是计算预算下选择实际求值的量。已知完整输入与权重原则上能算出完整确定性网络；过去四个flow不能恢复某个有限表示之外的响应，不等于原始输入在信息论上不包含它。

成本必须按依赖闭包计：

\[
C_{\rm new\ observation}
=C\bigl(\operatorname{closure}(O)\setminus\operatorname{already\ computed}\bigr).
\]

在逐层方法中，全K/V和P后的逐行尾部已在路径上，P64可以相对便宜；整网跳步时，从最终输出只抽64行一般仍会通过self-attention依赖大量前层全场状态，不能按64/N乘完整模型成本。FFN P教师也仍需要原生完整W1/W2可用，少算全场GEMM不等于offload时免除权重搬运。

资源账本同样约束路线：不压缩地把现有逐层缓存搬到原生双CFG，所列FFN和low-attention逻辑状态约 **90.792 GiB**，还没有权重和工作区。因此“保留当前模块观测”是一条有实质信息依据的路线，但必须同时解决状态表示/生命周期/交通，不能直接承诺在一张80GiB设备上更快。[原40步成本分析](https://github.com/Qesire/FFNDS/blob/9cb1894a435aab5cc197837192b61d090995e216/research/20261128/topology_geometry_40step/forty/CONTRACT_AND_COST.md)

## 5. 新实测到底排除了什么，支持了什么

[固定坐标回放](../../native40_synthesis/next_analysis/coordinate_execution/RESULTS.md)报告：m-Hold将60个skip窗口的平均relative L2从9.63479%降到9.59421%，改善47/60窗、4/5源；相对原均值约改善0.4212%。200个native窗口则从12.11551%增到12.23156%。这是不同采样集合，后者不是m-Hold原生步被替换的闭环结果，也不能把两组混合求一个“总体收益”。

| 实测 | 现在可以收束的判断 | 仍不能推出 |
|---|---|---|
| 完整历史Y在260窗全为rank3；skip覆盖率仅8.448%，rank2为7.853% | 这些窗口下，主要缺口不是少保留了第三个旧历史输出方向；最近四flow仿射包的局部上限已经实测 | 所有整网旁路、其他历史、非线性预测器都不可能 |
| 完整Y oracle的skip误差9.24726%，rank2为9.26953% | 只扩大为这三个既有输出方向，oracle平均也仅多改善0.02227个百分点 | 这些残差全部影响视频，或扩秩后真实生成就取得oracle |
| 运输方向平均72.94%的范数比例在rank2空间外；增广oracle仅改善0.01547个百分点 | 跳出旧空间本身不足以表明捕获了重要响应；必须同时看与真实残差、任务读出的关系 | 新方向毫无作用，或只要继续放大它就改善视频 |
| m-Hold在skip略好、native均值略差 | 常量m比常量flow是可区分的结构假说，已取得小幅、位置相关的局部证据 | 完整视频获益、闭环稳定性或速度已经通过 |
| 四个S18族原有五源成片均未过质量门 | 18次原生调用加当前已测预测规则没有达到既定完整任务目标 | 未来一切18次调用策略都不可能，或D4当前观测路线已被否定 |

更严格地，最近四个输出的任意仿射组合均落在 \(v_a+\operatorname{col}(Y)\)。固定每窗的历史和当前输入时，其最小欧氏残差由full-Y oracle给出，平均仍留下 **91.5519%** 的Hold残差能量。这是指定表示族的样本边界；不是全部cheap computation的不可辨识性定理，也不是视频损失下界。

路线选择由此回到此前两条完整设计：

- **整网跳调用**：需要证明在不用当前内部教师的情况下，自己的完整轨迹仍保住视频质量，并实测总时间。m-Hold是这一类内部的较简新实例，直接交付一条视频可回答当前缺口。
- **模块内保留当前观测**：需要使便宜底座保留当前Q/K/V、条件与主要非线性变化，再用当前P恢复任务相关创新；同时让状态和权重交通可承受。D4已有正面表示证据，但原始40迁移的模型、长复用和双CFG代价尚需独立验证。

这不是宣布第二条必胜，也不是另起一个未经定义的混合族。若完整m-Hold结果仍接近已失败的Hold，继续局部系数搜索的优先级就应下降；恢复对当前观测位置与整体资源预算的比较，更符合现有证据。

## 6. 现在至少一条完整视频应回答什么

新片应回答一个具体问题：**m-Hold在不读取当前teacher、遵守18次原生双CFG与原生40步scheduler时，沿自己的状态闭环生成的视频，相对同源Dense40和已有S18预测片怎样？**它不需要先证明更大的局部优势。

最小对照可固定原cohort第一项vbi_0632、seed42、81帧、832×464、16fps，避免根据新局部收益另挑最好案例。这一源在新skip汇总中并非受益源，正适合如实报告，不应因预期不利排除。若用户明确指定另一原来源则按用户选择；一源仍只是可执行性与个案比较，不是五源普适结论。

复用同源**原生40**Dense、Hold、VGen视频与final latent作为对照。`COHORT.json`中早期job206224的dense/wide8192条目属于旧四步归档，不能只看“dense”文件名就当作Dense40。应从 [N40_GENERATION_VERIFIED.json](../../native40_synthesis/evidence/source/N40_GENERATION_VERIFIED.json) 取实际原生40媒体与latent身份。

新候选必须遵守以下闭环关系：

1. 从相同输入、种子和模型/条件契约开始；每个native时点在**新候选自身当前入口**执行原生cond与uncond，合成flow后更新native m锚点。
2. 22个skip时点只用当前入口、真实sigma和已取得的同expert原生锚点；step15清空预测器状态，保留原生UniPC历史；step37–39仍原生。
3. m-Hold首次改变latent以后，旧owner trace的后续原生flow不能直接回填。仅完全相同的前缀、完整solver/缓存/RNG状态已验证时可共享前缀；直接重跑一条最清楚。
4. 保存完整MP4、decoded RGB身份、末端latent和计数/契约回执。与原生40参照报告latent相对L2、RGB RMSE、帧差误差和同维度质量分，并交付同帧率原片或同步并排视频供人看动作、纹理与主体。

一次生成的实际墙钟与峰值可记录为诊断；旧片产生于不同作业，不能据此宣布正式速度比。同allocation、相同计时边界的配对才支持速度结论。此限制不阻止现在交付新视频。

现有五源25条N40视频继续是完整任务的证据，60/200窗用于解释它们；新增一条是新策略的闭环个案。不要用一条新片补写“五源通过”，也不要因为目前只有一个新来源而将完整视频继续推迟。

## 7. 复算与证据边界

在本目录运行 `OPENBLAS_NUM_THREADS=1 python verify_global.py`。它生成 `CERTIFICATES.json`，包含带量化非线性状态系统的有限后缀恒等式、逐步误差更小而末端更差的反例、任务加权排序反例、观测价值例、固定真实汇总的比例换算和逻辑缓存字节核算。

这些证书没有估计Wan Jacobian、VAE敏感度或真实最优观测策略，没有新增模型调用与视频。旧整体图的固定来源列于 `PRIOR_SOURCE_BINDING.json`；最新回放身份由上层 `COORDINATE_SOURCE_BINDING.json` 绑定。本轮的实质收束是恢复完整任务与证据层级，并把“现在运行一条可比较的闭环视频”列为直接动作，而非继续制造局部前置门。
