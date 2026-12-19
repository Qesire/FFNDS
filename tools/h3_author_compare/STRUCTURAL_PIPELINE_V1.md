# H3 结构化稀疏支持合成 V1：完整方法与计算图节点

2026-12-19 · 当前实施契约。继承 [数学发现](STRUCTURAL_METHODS.md) 与 [原研究总纲](RESEARCH_THESIS.md)。先完成一个能执行全部去噪、解码并保存音画的真实方法，直接报告质量、稀疏率与净延迟，再依据同一次运行的中间记录定位问题。节点检查是实现验收与诊断接口，不是逐项开展的前置科研实验。

## 1. 完整方法定义与时间线

自然固定的后继查询使真实可达状态的读出贡献可分。当前层有向删除原子负责构造支持；跨层主问题选择不同预算的真实状态，并通过对偶价格指导新的局部支持生成。最终产物是原 H3 可直接执行的 CSR，而不是固定候选的评分。

采用 paper M5 作为基态 M0。保持原模型、BF16、原位 RoPE、原生块、采样器、硬保护行列和对角边、原有来源可达性及全部目标查询行。只编辑原 M5 的可写条件查询行；所有相关 head 共同参与，原模型逐行尾部联合执行。V1 仅删除原保留边或撤回删除/在此域内交换，不增加 M5 外边。目标优先减少实际 tile，次级减少有效 token-pair；实测 GPU 时间与最终质量负责检验成本和功能代理。

原 30 个 sigma 点对应零起算 29 次模型调用（0..28）。0..5 Dense，第 5 次索引调用记录 M5；第 0 层始终 Dense。

- step 6：全部层仍正常执行原 M5。在相邻两层共同驻留期间，捕获已经付费的真实入口、Q/K/V、头输出、残差、后继投影和读出。N2–N8 只构造新支持，存入 pending；本次生成状态照常运行。
- step 7..28：一次性提交 pending mask，原模型自然执行新路由，共 22 次名义复用；重新计算实际 Q/K/V 与全部 token，保留真实条件中继和自由 query。首版冻结路由、不自动刷新、不叠加旧 Functional。漂移只记录。
- smoke 选择 24→25 一对，但完整生成。full 选择 (2,3),(4,5),...,(48,49) 共 24 对互不重叠层，每对偶数层为 actor 层、后一层保持 M5。这是完整方法的首版范围，使用相邻两块卸载；实际驻留以代码绑定为准。不同窗口及去噪步的联合传播由真实生成检验，而非由固定窗口证明推出。

### 冻结首版参数

| 项 | 选择 |
|---|---|
| 模型与后端 | 继承原 M5，top-p=.9，短段1024，head group8，row chunk2048；原顺序 CSR Triton |
| actor | 所有可写条件块、所有 heads；按来源及原顺序轮流分四个互斥 token 行组 |
| 参考 | 每 head/query tile 尽量删合法边的 1/16，按实际 mass 从小到大，先满足质量/份额约束 |
| 新预算 | 每 head/query tile 实际删量 0..floor(合法边数/8)，由求解决定；初始原子短名单最多64，确保包含参考删边 |
| 局部质量 | 相对 M5 总保留质量≥0.90，非空来源保留自身质量≥0.80，来源份额为原份额的0.8–1.2倍（截至1） |
| 响应容限 | 以守约 mass 参考的变化为尺度，乘1.25，相对范数 floor=.001，绝对 floor=1e−8；逐实际 query 检查 |
| reader | 每角色16个探索、8个独立审计位置；固定原索引，按角色、几何及实际可见性选取 |
| 初始列 | identity、mass参考、有向成本构造、同mass成本向量修复；相同 mask 去重 |
| 主问题 | LP/整数外逼近各最多4轮，每轮增加最严重的32个锥割；保留可行 incumbent |
| 定价 | 最多2轮，每组每轮最多产生1个有用新真实列 |
| P2 | 暂用原生批量尾部。共享投影保持第二优先级，实际 N4 成为瓶颈再启用 |
| 质量范围 | 参数用于第一版可运行方案，尚非经过感知标定的阈值；实际限制效果由生成后记录判断 |

方法参数同时保存在 [STRUCTURAL_V1_SPEC.json](../../research/h3_author_compare/STRUCTURAL_V1_SPEC.json)。该文件是设计快照，尚非 CLI 可执行配置。

## 2. 计算图与接口

~~~mermaid
flowchart TD
 N0["N0 原输入、布局、M5 预热"] --> N1["N1 step6 真实前向捕获"]
 N1 --> N2["N2 合法边域、m/t 原子与模态约束"]
 N2 --> N3["N3 有向整数支持构造 A"]
 N3 --> N4["N4 原生 WO/RMS/FFN/next KV"]
 N4 --> N5["N5 固定查询的真实可达状态表"]
 N5 --> N6["N6 跨层主问题 B"]
 N6 --> N7["N7 对偶价格与局部方向"]
 N7 --> N3
 N6 --> N8["N8 原生整包复核、CSR"]
 N8 --> N9["N9 step7..28 实际稀疏推理"]
 N9 --> N10["N10 解码、质量、完整计时"]
 N4 -. "P2" .-> X["有限动作投影摊销"]
~~~

固定窗口入口、实际后继 mask、权重、调制、位置及精度。A 与 B 形成迭代；N8 只提交支持，N9 运行实际自由状态。原生数值检查、局部功能约束与最终任务效果分别记录。

## 3. A：由向量原子产生新的支持

### N2：真实原子

对当前 head、逻辑 query tile I 的实际 query i、原 M5 支持中的 key 块 B，记

$$
p_{ij}=\frac{\exp(q_i^\top k_j/\sqrt d)}{Z_i^0},\quad
m_{iB}=\sum_{j\in B}p_{ij},\quad
t_{iB}=\sum_{j\in B}p_{ij}(v_j-o_i^0).
$$

这里归一化域是原 M5 的实际保留键，并非额外执行全 Dense。N1 复用正常前向已有 Q/K/V、输出及可取得的 LSE。首版按原保留 CSR 边分 head group/query tile 流式计算稳定的解析 FP32 Z/U 及块统计，避免物化 N² 概率。解析中心 o0 与解析统计一致；native BF16 head 单独保存。已有 kernel 提供 LSE，但并不免费提供每块 U/Z。新增原子计算、写出和重算费用均计入 N2。

固定硬保护、对角及每个原可见来源中一个锚点（按质量最高的原保留块选取）。其余为 E。先按真实平均 mass 贪心生成守约参考 Mref，目标删量 floor(|E|/16)。短名单必须包含参考删边，并用低质量块及与参考累计残差有反向响应的块补齐，至64或参考实际所需的更多块。只保留当前 tile/head batch 的 m/t；定价时可重算受关注 tile，禁止为全部层常驻巨型原子表。记录短名单外的合法边数。

令 x_B 表示删块，整个 tile 的所有实际 query 共享 x：

$$
D_i=1-\sum_Bm_{iB}x_B,\quad r_i=\sum_Bt_{iB}x_B,\quad
o_i(x)-o_i^0=-r_i/D_i .
$$

每个 query 满足 \(D_i\ge0.9,\ \|r_i\|\le\epsilon_iD_i\)。参考尺度为

$$
\epsilon_i=1.25\max(\|o_i(M_{\rm ref})-o_i^0\|,10^{-3}\|o_i^0\|,10^{-8}).
$$

原来源份额为 \(\pi_{im}\)，剩余质量 \(M_{im}(x)=\pi_{im}-\sum_{B\in m}m_{iB}x_B\)，约束

$$
M_{im}\ge0.8\pi_{im},\qquad
0.8\pi_{im}D_i\le M_{im}\le\min(1,1.2\pi_{im})D_i.
$$

因此 M0 与守约参考均可行。容限按实际共享 tile 检查。保留源锚点解决可达性，份额控制归一化竞争，向量约束控制输出方向。记录模态间均值项 \(m_{iB}(\mu_{im}-o_i^0)\) 与模态内残差及交叉项。代表 tile 的堆叠 T 矩阵谱、负相关及真实离散残差随运行保存，之后判断有效秩、分桶或低维舍入。每 query 模态子空间秩≤M−1 不推出全 tile 同样低秩。

### N3：整数构造器

V1 不对每个 tile 启动通用 MISOCP。采用 GPU 分批的有向贪心与有限双块/交换搜索，逐个实际 query 验证上述约束：

1. 从 M0 构造最大可行删量状态：单删、从低风险/有负内积的前8项寻找双删，优先实际 tile 节省、其次有效 pair、再降低最大限额利用率，原索引破平局。上限 floor(|E|/8)，不是规定每行都删这么多。
2. 从 Mref 构造同成本向量修复，撤回一条删除并换入同键长的其他边，使约束余量改善；保留原参考。
3. 有 N7 价格时，从指定现有真实组状态出发，以价格方向选择删/撤回/交换/双删，保持同样本地约束。新的组状态必须实际执行 N4/N5；不能将一阶预测直接写入生产支持。

再删 B 的精确解析增量为

$$
\Delta o=-\frac{t_B+m_Br/D}{D-m_B}.
$$

其余移动用有符号原子更新。当前层方向抵消无需对每个二元配置重跑 attention。每组由所有所属 token 的所有 head 支持构成；组内完整状态共同计算，组间行不重叠。小 tile 的穷举/连续 SOCP、零空间舍入及误差界可用运行保存的原子诊断，不是全流程之前单独研究的门槛。

## 4. B：真实状态、跨层主问题与对偶定价闭环

### N4：真实可达状态

对组 g 的一个合法支持 a_g，原 CSR 只重算改变的 query/head tiles，拼合该 token 的全部 heads 后执行原 W_O、门控、残差、RMS/Ada、FFN，得到 Y_g(a_g)。再通过下一层真实 norm/Ada、K norm、原位 RoPE、K/V 投影形成所有 next heads 的状态。组内不把各 head 的 post-FFN 输出独立相加。

采用已验证 A100 原生分桶；现有单 head packed_groups 扩展到多 head、多 block group。actor 自身完整状态变化限于 \(1.25\max(\|Y_g(ref)-Y_g(0)\|,10^{-3}\|Y_g(0)\|,10^{-8})\)。reference 与 identity 保留，其他超限列记录并舍去。以此保护不被少量读者观测到的 actor 变化。P2 在此预留替换接口，首版原生批量执行。N4 记录实际候选规模、projection/FFN/KV 时间和代表性 span rank；只有真实瓶颈支持，才重启共享 T/低秩摊销。

### N5：固定查询状态表

N1 自然保留全部目标 query 行的本层支持。故固定读者状态及下一层 Q；实际 next M5 mask 固定。读者按角色与几何选择，检查各 actor 对其可见性。探索、审计位置互斥。对 s=(reader,head) 与组候选，按实际可见键、统一尺度构造

$$
z_{sg}(a_g)=\Delta Z_{sg}/Z_s^0,\qquad
t_{sg}(a_g)=(\Delta U_{sg}-o_s^0\Delta Z_{sg})/Z_s^0.
$$

联合读出保持准确解析形式：

$$
o_s(a)-o_s^0=\frac{\sum_gt_{sg}(a_g)}{1+\sum_g z_{sg}(a_g)}.
$$

每列绑定真实 mask、整数成本、actor误差和 z/t。K/V 临时或有预算缓存，所选列按需重建。解析表用于主问题；原生 BF16 读出使用已验证的同顺序 ReaderKernel 及整包复核。多 block group 的 block→group 映射须扩展原 reader kernel。独立分区统计合并不能冒充 BF16 逐位等价。先保留原 CSR 顺序；背景优先是另一个数值合同，不默认切换。

以实际 reference 的同路径解析读回变化标定 \(\epsilon_s=1.25\max(\|\Delta o_s(ref)\|,10^{-3}\|o_s^0\|,10^{-8})\)。设正分母下界 \(d_{s,\min}=\min(0.1,1+\sum_gz_{sg}(ref))>0\)。native 头和完整 role 尺度由各自真实 reference 读数标定。首版不拟合终端代理，不人为恢复深层目标状态。

### N6：选择真实状态并得到约束价格

每组 one-hot 选一列。令组内保留 tile 成本 c_g，次级为有效 pair。主问题：

$$
\min_a\sum_gc_g(a_g),\quad
\|\sum_gt_{sg}(a_g)\|\le\epsilon_s(1+\sum_gz_{sg}(a_g)),\quad
1+\sum_gz_{sg}\ge d_{s,\min}.
$$

M0 和 reference 是初始可行 incumbent。对违反的锥约束，取单位方向 d，增加线性有效割

$$
d^\top\sum_gt_{sg}\le\epsilon_s(1+\sum_gz_{sg}).
$$

用 LP 连续松弛取得受限菜单成本下界及价格，再用整数外逼近求选择。每次检验全体实际探索 s 的锥约束及分母，追加违约最严重的32项；LP 与整数各最多4轮。保留已知可行 incumbent，超轮次按实际可行选择返回。实现可用 SciPy/HiGHS，接口需要在环境中绑定；小菜单可穷举核对。次级目标以有效 pair、联合误差及确定性原索引破平局。头级锥是声明的局部约束，不等于完整非线性 FFN 或终端误差可凸化。

### N7：把价格真正反馈给当前层边变量

对 reader/head 活跃锥割的非负拉格朗日价格汇总为 \((\lambda_s,\nu_s)\)，有 \(\|\lambda_s\|\le\nu_s\)。分母下界 \(d_{s,\min}-D_s\le0\) 的价格为 \(\eta_s\ge0\)。局部组的定价函数：

$$
\psi_g(a_g)=c_g(a_g)+\sum_s[\lambda_s^\top t_{sg}(a_g)-(\nu_s\epsilon_s+\eta_s)z_{sg}(a_g)].
$$

one-hot 等式价格决定约化成本；也可直接与组内现有最小实际价格比较。SciPy 的≤行 marginal 符号与非负拉格朗日价格须核对。设 \(b_s=\nu_s\epsilon_s+\eta_s\)，\(w'_{sj}=N^+_{sj}e^{q_s^\top k'_j/\sqrt d}/Z_s^0\)。价格的状态部分（略去常数）为

$$
\sum_{j\in A_g}\sum_s w'_{sj}[\lambda_s^\top(v'_j-o_s^0)-b_s].
$$

其对真实下一层 norm/RoPE 后 K 和 V 的连续方向是

$$
\partial_{v'_j}\psi=\sum_s w'_{sj}\lambda_s,\qquad
\partial_{k'_j}\psi=\sum_s w'_{sj}\frac{q_s}{\sqrt d}
[\lambda_s^\top(v'_j-o_s^0)-b_s].
$$

对当前真实组候选做局部 VJP，穿过下一层逐行 K/V 投影、当前层逐行 WO/RMS/Ada/FFN，得到当前 head 输出的价格方向。冻结权重；局部连续代理只用于提出新支持，不做完整模型后缀反向，也不假设其精确描述 BF16 舍入。局部可导绑定需实现并计时。

N3 以 \(\Delta C+\langle\nabla_o\psi,\Delta o\rangle\) 选择支持移动，仍使用精确解析原子及原约束。真正的新 mask 送 N4/N5，依据其实际价格与可行性入表，而不是只从原菜单选状态。每轮各组至多新增1列，最多2轮，求主问题并更新价格。记录新列数、实际约化价格、局部预测偏差以及加入前后整数成本。定价没有成功产生列也正常完成整个生成。只有精确搜索完整合法定价域才能提供完整松弛证书；本版是有界启发式构造，保留真实可行解。

### 完整算法（执行语义）

~~~text
M5 = author_record_on_call_5()
pending = {}
for each normal H3 call:
    if call == 7: install(pending)
    run_original_model(call)
    during_call_6_after_each_resident_successor:
        base = captured_paid_M5_forward
        atoms, legal_domain, ref = construct_local_statistics(base)
        menus = identity/ref/signed_cost/same_cost_repair
        table = evaluate_actual_actor_states(menus)
        incumbent, prices = solve_master(table)
        repeat up_to_2_rounds:
            for each disjoint_actor_group:
                direction = local_price_vjp(prices, actual_group_state)
                new_support = construct_integer_support(atoms, direction)
                column = evaluate_actual_state(new_support)
                if legal_and_improves_actual_price: add_column(column)
            incumbent, prices = solve_master(table)
        chosen = verify_native_package(incumbent, ref, M5)
        pending[layer] = compile_support(chosen)
        log_N0_to_N8_and_release_window()
decode_original_outputs()
report_full_generation_N9_N10()
~~~

## 5. N8/N9：实际部署

N8 使用原顺序和原生两层整包，核对所选 mask 的固定行/列/源锚点、整数 tile/pair、actor、自然固定 Q 和真实探索读者。音频与视频完整后继块保持误差分别不超过实际 reference 尺度的1.25倍（同 floor）；native 头亦记录与其 reference 限额的差异。最多复核 selected 与 reference；超限则用已核验的参考或 M5。记录实际支持来自 solver/reference/M5，reference 回退不计作新求解器贡献。独立审计和全目标/非目标输出统计从同次重放取得，仅用于诊断。没有新的可行列属于真实方法结果，不强行写入。

N8 输出原坐标的 packed mask/CSR、hash、真实整数工作量。现有 SparseExecution 的缓存随 recorded mask 变化失效；首版可直接写回 packed mask 并走已有编译执行。chain_plan 的设备压实已验证，但其 dose API 需扩展任意支持后才能直接注入 plan。两层捕获及校准应在真正卸载前结束；background.Captured 目前是离线模拟，需新增真实 processor/block capture，不能把模拟耗时称作正常前向复用。新 attach 参考旧 deploy_runtime 生命周期，不调用旧 _calibrate。

第6步完整结束后提交所有 pending。后续模型自由演化，每次真实使用的 mask、密度、计划构建/缓存及抽样漂移记录在 N9。只修改路由，不写入 shadow 的隐藏状态，不重新调用 tracker 或改变 scheduler。首版不做自动刷新，从实际22次或更少的复用测回本。

## 6. 关键节点与记录协议

运行一次完整方法即可产生以下记录。每个窗口保存小型聚合、支持与状态身份；预定 step6 的24、36层保留可重放私有快照、代表性原子和候选。不保存所有层全 QKV/全排列，不公开输入媒体、模型和私有作者代码。关键节点关联 case/seed/step/layer、精度与 mask hash。所有真实开销只计一次，分项时间不得与嵌套总时间重复相加。

| 节点 | 实际输入 → 输出 | 最小必记记录 | 性能/质量不理想时定位 |
|---|---|---|---|
| N0 布局/预热 | 原输入→几何、角色、M5 | 模型/素材身份、token数、保护成本、原密度与mask hash | 原基线、位置与可删上限 |
| N1 真实捕获 | 原生step6→共同两层入口 | identity、实际驻留、峰值、capture时间、next mask | 重复计算、卸载、状态绑定 |
| N2 原子 | QKV/M5→m/t及合法域 | 原子成本、域/短名单大小、质量份额、分母、代表T谱/Gram、解析/native偏差 | tile共享有效秩、统计成本及可行域 |
| N3 支持 | 原子/价格→新整数mask | 各组/head真实删量、不同支持数、局部余量、双删/交换收益与时间 | 是否产生新连接，是否被局部约束限制 |
| N4 真实状态 | mask→原生Y、K/V | 改变行/head数、actor误差、尾部与KV时间、bucket、代表秩 | P2价值、组内耦合、投影成本 |
| N5 读回表 | 固定Q/M1+KV→z/t | Q差、可见性、分母、向量抵消、解析/native、表/prefix耗时 | 固定查询、耦合和读出数值 |
| N6 主问题 | 列/约束→配置、价格 | incumbent成本、下界、活跃割、整数差距、求解耗时 | 预算前沿、有限菜单或搜索 |
| N7 定价 | 对偶/状态→新支持 | 预测与实测价格、新列、增加前后成本、VJP/重算耗时 | 是否真正生成有用新状态 |
| N8 编译 | 选中mask→真实CSR | 选中来源、native分角色/actor、audit、全目标/非目标变化、整数预算、plan/hash、复核耗时 | BF16、代理偏差、回退 |
| N9 去噪 | 新CSR→完整latent | 每步实际稀疏率、使用次数、漂移样本、attention/FFN/调度/校准/plan、峰值显存 | 跨层/跨步、净时间与真实算量 |
| N10 输出 | 原解码→媒体与指标 | 视频音频、质量、同步观察、完整请求及denoiser计时 | 最终目标与实际收益 |

## 7. 先运行完整方法，再根据记录展开实验

代码级最小验收只需覆盖零动作、合法边、共享 tile 原子、组内多头/组间独立、实际新列、原生整包与 CSR 消费、29 次调用以及 step6/7 提交。测试用于保证方法实现的数学语义。谱诊断、连续松弛、精确 oracle、读者泛化、深层后缀不再依次作为独立科研前置 gate。

第一批仍采用原两个来源（image_audio、dancer_audio）、seed0、同原素材、原尺寸、原采样、同放置、BF16 与 CSR 后端。先一个完整请求的 smoke，再 full 配方。三个完整对照：

| arm | 实际运行 |
|---|---|
| M5 | 原冻结路由，无新校准 |
| Structural-P1 V1 | 完整 A/B 闭环，自 step7 真实执行新支持，包含全部开销 |
| Budget-matched mass | 同一 step6 基态，复用 V1 每层每head/query block实际删除数和键长直方图，在相同合法边域按真实 mass 选低质量边，保留同硬保护/锚点，同生效步 |

第三臂严格匹配 tile/pair 成本及分配，隔离同配额下连接身份，报告自身软约束和实际构造费用。它不能单独检验预算分配贡献；若结果需要，用保存的 reference 或同层成本重新分配诊断。原 Dense 成片参照核对输入、权重、schedule、输出协议，必要时补同合同 Dense；保留无法取得配对参照的实际缺项。禁止暗中换分辨率、帧数、步数或精度。

首轮输出完整音画、PSNR/SSIM、Audio SNR/log-mel、同步及人工观察；稀疏层和全程实际有效 pair/tile，真实请求与 denoiser 时间（含校准、失败、编译、回退），峰值显存。两条来源只作首次效果定位，不作独立大样本推断。

**根据实际结果决定下一次优化：**

| 现象 | 先查看 | 下一步 |
|---|---|---|
| 几乎不删或只回退 reference | N2/N3/N6/N8 | 区分硬约束、tile几何、候选范围、原生检查；直接改支持构造 |
| 定价无有用新列 | N6/N7 | 检查实际价格与方向，用已有资产诊断 A/B，不增加终端评分层 |
| 同预算质量差 | N4/N5/N8/N9 | 比较actor、固定读者、全目标/非目标及漂移；必要时真实后缀回放 |
| 质量可接受但速度慢 | N2..N8 与 N9 | 按实际最大成本优化统计、构表、定价、分桶或P2；不是重复证明代数 |
| 质量与净延迟改善 | N9/N10 | 扩展独立来源、seed、去噪阶段，真实 Pareto 曲线及 M6/近期方法比较 |

P2 在 N4 真实成为瓶颈时再研究。历史共享投影比同批量直接 FFN 慢30%–31%，首版不以理论 FLOPs 宣称收益。所有后续调整根据同一次完整运行实际指标及节点记录决定，避免又形成固定16候选评分研究。

## 8. 现有代码绑定与新增实施任务

| 部分 | 可复用现有代码 | V1 待实现 |
|---|---|---|
| H3/M5 | [cli.py](cli.py)、[原配置](../../configs/h3_author_compare/protected_deployed_triton.json)、外部授权 checkout | 独立 structural recipe/arm |
| 逐行真实映射 | [calibrator.py](calibrator.py) 的 _shadow_block/_project | 多head、多block状态与局部价格VJP |
| capture | [background.py](background.py) 的 Captured（离线） | 正常前向 step6 capture、真实双块驻留 |
| 原子/支持 | [chain_menu.py](chain_menu.py)、[terminal_budget.py](terminal_budget.py) | signed_atom_bank、local_support、source guard |
| 读回 | [deploy_solver.py](deploy_solver.py)、[kernels/reader.py](kernels/reader.py)、[chain_read.py](chain_read.py) | 多block组及真实Z/U，native reader复用 |
| master/pricing | [joint_solver.py](joint_solver.py)、[lazy_search.py](lazy_search.py) | structural_master、local_pricing、动态列 |
| 部署 | [chain_plan.py](chain_plan.py)、[sparse_executor.py](sparse_executor.py) | 任意支持CSR、step7提交、版本缓存 |
| 记录 | [cli.py](cli.py)、[实验计划](EXPERIMENT_PLAN.md) | N0–N10账本、实际支持、质量/时间收据 |

新增模块应组成一个 cohesive structural_runtime，清楚分开 capture、atoms、local、state、master、pricing、commit、trace。保留旧执行入口、生产默认配置及 Wan 主线。首轮交付是完整生成、方法和实际资源收据、关键节点记录及媒体；没有声称本次文档已经实现或运行 V1。下一任务是完成此链路、产生真实性能/质量指标，再定位需要改进的关键节点。
