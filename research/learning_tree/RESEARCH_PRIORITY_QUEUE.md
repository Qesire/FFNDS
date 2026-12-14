# 研究机会优先队列（2026-12-12，机制位点与潜力修订）

> 2026-12-15续接：[整模型24项机会谱](08_FULL_STRUCTURE_RESEARCH_SPECTRUM.md)、[最新机制文献审计](08C_LITERATURE_AUDIT.md)、[本轮优先级](08E_RESEARCH_PRIORITY_AND_DISCRIMINATING_TESTS.md)。下文保留原阶段的编号、来源和结论；新材料逐项指出覆盖与修正。

> 本文保留 G13/G14 入口时的判断。后续进度见[第四讲 · 自注意力与门控写回](04_SELF_ATTENTION.md)。

暂停机制解析在 G13/G14 入口；本队列不改变[学习主线](MECHANISM_REVIEW.md)，不批准新实验或改变部署。依据[机制位点—文献—效果矩阵](MECHANISM_LITERATURE_MATRIX.md)；[旧排序](https://github.com/Qesire/FFNDS/blob/d69639ec57b070bbfc4bacb229d9ccc5b222929a/research/learning_tree/RESEARCH_PRIORITY_QUEUE.md) 与[R01–R10原推导](RESEARCH_OPPORTUNITIES.md)保留。

## 1. 首要排序原则

先判断优化潜力（真实可减少的计算/访存/存储/调用，而非局部加速比）、影响范围（模块×层×步、后续计算域、模型迁移性）、研究拥挤程度（同信息源、同干预位点、同恢复机制、同模型regime的已有前沿及直接重合）。覆盖进入计算分母，迁移性另作定性判断；相同工作量不能重复计入。拥挤度是机制重合的判断，不是论文数量或虚构百分制；未知不等于低拥挤。实现难度、现有资产和证据成本是第二层。训练式研究另标资源需求，不因此降科学潜力。冻结HHLL是本阶段统一参考，不是未来所有研究的硬限制。

## 2. 可复算的影响范围（ALG，非原生计时）

N=31668,d=5120,m=13824,L=512，40层/专家，四步HHLL。只算full-SA、CA、FFN主MAC，单前向797.039244T；不含norm、softmax、GELU、bias、cache、通信、VAE、head/patch等。实际wall需profile。

| 节点 | 每40层T MAC | 占比 |
| --- | ---: | ---: |
| G14 SA QKV | 99.618914 | 12.4986% |
| G14 SA O | 33.206305 | 4.1662% |
| G14 SA QK^T + AV | 410.772367 | 51.5373% |
| G16 CA Q/O | 66.412610 | 8.3324% |
| G16 CA文本K/V | 1.073742 | 0.1347% |
| G16 CA QK^T + AV | 6.641261 | 0.8332% |
| G19 FFN W1/W2 | 179.314046 | 22.4975% |

公式：SA=40*(4Nd²+2N²d)，CA=40*(2Nd²+2Ld²+2NLd)，FFN=40*2Ndm。
视频token保留rho时，若所涉层/步全部在缩减域运行，C(rho)/C(1)=0.5153728251*rho²+0.4832800118*rho+0.0013471631。rho=.75/.5/.25分别减34.63%/62.82%/84.56%；rho=.5只在后三步适用，四步减47.11%；只在两个hit适用31.41%。以上是条件情景，不承诺可达到的rho、保真或wall。
FFN-only两个hit完全省去主GEMM的四步上限11.25%；若覆盖所有视频逐行线性映射（SA QKV/O、CA Q/O、FFN），同样两个hit条件上限23.75%（跨层构造未成立）。SA QK/AV若全步减75%交互主MAC，则全网减38.65%，两个hit则19.33%。稀疏度不等于实际执行减量；mask、summary、kernel、cache和恢复计成本。
CA纯QK/AV两个hit上限0.4166%，若实际跳过整个CA才能达到更大覆盖；R02a两个hit约0.0674%（text MLP另计）。R10 block0 QKV原覆盖0.3125%，扣折叠/Gram后理论约0.303%减量。R01b两个hit仅25.94G MAC，约0.00081%四步；物化静态项约309MiB/专家。省一次完整DiT是四步主MAC的25%，须有真实替代与质量；D4显式CFG关闭，R09当前收益0。

## 3. 学术队列（按优化潜力、影响范围、拥挤度）

| 顺序 | 机会及机制位点 | 优化潜力/范围 | 拥挤度与可区分的问题 | 研究决定 |
| ---: | --- | --- | --- | --- |
| 1 | R05b/c 可恢复的动态token计算域（G00/G03、G11–G21、G08/G10） | 极高：N决定所有视频逐行计算和SA二次项；rho=.5全步理想减62.82%，可扩展到长视频/分辨率 | 高：DLFR-Gen、ADAPTOR、TAPE、PreSTP、PostDiff、SDTM覆盖合并/恢复/时空与阶段预算。待区分固定条件、当前clean estimate与历史逐位置状态怎样共同构造紧凑域并恢复独有变化，尤其HHLL双向、同源坐标和运动纹理 | 首位；主线深入后核对实际恢复接口与成本。不假定50%token可保真。 |
| 2 | R04+R03c+R10推广：来源驱动的跨层紧凑表示及增量执行（G03→G13→G14/G16/G19→G20） | 高：仅FFN两个hit上限11.25%，扩展视频全部逐行投影则23.75%；所有步持续紧凑化可更大，亦可能减cache容量 | 高：Chipmunk、ICC、RT-Lynx、E-DiT、TeaCache、DiCache、TaylorSeer、CalibCache、SliceGPT、Video-SVD。待区分源信息坐标、已知时间条件折叠、非线性新方向及真正执行缩窄；不只是换基或缓存名。直接重合仍待审全文 | 与1并行重点。追踪各层表示的扩张和可利用的已知条件；R10单层是推导起点，不是主要论文。 |
| 3 | R07+R08 全调用/大块计算的闭环省算（G01/G07–G09、G14/G16/G19） | 高条件上限：省一次完整DiT是25%；若仅误差度量或预算，无独立减量 | 很高：AutoTarget、SenCache、AlignCache、DiCache、L2C、TeaCache、PostDiff已覆盖缓存对象、solver、反馈及预算。待区分局部信息恢复与后缀敏感度能否共同构成实际替代 | 保留高潜力；优先作为1/2闭环约束，不单独做阈值/步长加权。 |
| 4 | R06 功能方向与有限观测（G14/G16/G19、G20→G07/G08） | 条件高：自身probe布局不省主MAC，只有提升1/2/3同保真减量或减少cache/恢复才有效 | 高：ToCa、ProfilingDiT、AdaCache、TokenCache、DuCa、TAPE、PreSTP、SparsePR。DuCa提示随机对照；SparsePR已用实时精确query拟合残差 | 并入1/2/3作为信息选择和质量机制，保留枝，不重复计收益。 |
| 5 | R02b 固定文本KV的query响应（G16） | 纯QK/AV两个hit上限0.417%；推广Q/O或SA才更有价值 | 中高：TGATE/PAB输出复用、ICC/Chipmunk增量、SparsePR/GlanceAttn数学邻接，JVP只是恒等式 | 降为2的验证对象或知识迁移；有更大干预点再升。 |
| 6 | R10a 首层单点精确折叠（G03→G13→G14） | 低：0.303%整网主MAC减量；未测访存及BF16 | 本次未定位同一构造；SliceGPT与部分求值邻接，非新颖性证明。低覆盖足以降级 | 作为2的代数原型，不追求39×局部数字。 |
| 条件项 | R09 CFG差模（G01/G07） | 当前D4收益0；显式CFG模型中高 | 高：FasterCache、AlignCache、CFG蒸馏 | 在具备双分支的模型中重排。 |

R05a 训练式表示/VAE重构与排名1共享最高潜力，覆盖全网，GRACE/LTX-Video形成强先例。列为同一高优先研究族的训练式子枝，而非低潜力储备。训练/免训练资源与验证分开。

G14-SA是高影响竞争边界：QK/AV占51.54%主MAC；SVG、VSA、Video-SVD、SPADE、SparsePR、ESTRA、GlanceAttn形成非常拥挤的前沿。作为1/2的必比基线和可能组合算子，待主线读到G14再由机制推出新机会，不提前发明R11，也不与token缩减重复计收益。

## 4. 工程基线（独立于学术排序）

E1 R02a：精确text MLP/KV，成熟固定条件复用；核查实际wrapper、400MiB/专家与真实耗时。
E2 R03a/b：固定LightX2V已处理标量t和缓存RoPE；多时间类/动态grid才复查。
E3 R01a：VAE/UMT5/Mask已通常循环前准备；多seed/跨请求复用条件资产；相似请求latent复用另有Chorus。
E4 R01b/c：静态Patch及rank1 Mask作为R10/跨层紧凑表示基础，不物化大缓存求微小减量。

## 5. 优先精读（不打乱机制主线）

1. R05：GRACE作者方法/训练接口、DLFR-Gen §3、ADAPTOR Fig2/§4、TAPE原表、PreSTP恢复、PostDiff §2.2/2.5。区分latent域、层内域与局部模块token选择。
2. R04/R10：ICC §3.3/3.4、Chipmunk §3.3、RT-Lynx输入N:M、E-DiT动态宽度、DiCache浅层探针、SliceGPT残差空间。区分当前activation、跨步delta、权重、输出缓存。
3. R07/R08/R06：AutoTarget原表、SenCache §4/表1、AlignCache/CalibCache原文待核、ToCa/DuCa、SparsePR。
4. G14前沿：SVG/VSA/SPADE/ESTRA/GlanceAttn/Video-SVD。先定位，不提前展开本阶段教学。

本轮仅计算、文献定位、排序。原生profile与同模型/任务/调度/硬件的端到端速度、峰值显存、视频质量决定实际收益；部分2026预印本只取得摘要/项目/索引，全文与D4同口径效果待核。恢复学习仍沿G1/G2执行顺序从第一层LN/AdaLN和QKV/RoPE开始。

### 第五讲更新 · R02a/b

[查询变化与填充重数](05_CROSS_ATTENTION.md)把 R02a 容量与 R02b 输出近似分开。按 64 个有效位置、448 个相同且可见的填充位置举例，折叠后缓存 50.78125 MiB/专家。四步共同复用的理论主 MAC 减量为 0.85362%，保持工程验证优先。R02b 先对照实际投影误差与无需新分数表的键直径界，检查有用覆盖率再决定是否扩展到 Q/O。文献与比较对象见[矩阵](MECHANISM_LITERATURE_MATRIX.md)。

