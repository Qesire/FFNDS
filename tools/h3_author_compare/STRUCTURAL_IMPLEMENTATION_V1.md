# Structural-P1 V1.1 实现手册：计算图、数据契约与端到端运行

**版本说明**　本文保留 2026-12-19 的设计约定和当时的实施状态。学校部署的实际控制流、未启用分支和记录差异见 [V1.1 实现与计算图](STRUCTURAL_RUNTIME_V1_1.md) 及[运行清单](../../research/h3_author_compare/STRUCTURAL_V1_RUNTIME.json)。

2026-12-19。上位方法：[STRUCTURAL_PIPELINE_V1.md](STRUCTURAL_PIPELINE_V1.md)，[参数快照](../../research/h3_author_compare/STRUCTURAL_V1_SPEC.json)，[数学工具](STRUCTURAL_METHODS.md)。本手册细化 V1.1 的执行语义；保持参考剂量1/4、搜索上限1/2、24个层对、4组、2轮定价、原生 CSR、P2 暂停的选择。关于接口、成本、计数和时间线的歧义以本文为准。新增模块尚待实现；已有源码绑定与历史实验不代表新方法已运行。

## 0. 四项补充审查结论

| 意见 | 结论与实现位置 |
|---|---|
| D≥.90 可能限制删量 | 属实。概率质量不是 tile/pair 比例。N2计算质量单约束上界，N3分列各约束拒绝次数、阻塞原因与实际预算，暂不自动放宽D |
| 活动层核计时独立于整轨 | 属实。N9/N10分开报告同一固定层步集合的kernel时间、实际活动子集、增量开销和端到端。kernel变快只是执行收益，并不证明校准回本 |
| 余量主问题成本乘子为零/正时的定价尺度 | 属实。保留原始对偶的齐次价格，µ>0时可以等价除以µ；数值小µ避免爆炸。λ、ν、η及one-hot价格按统一尺度处理 |
| 探针必须命中实际删除行且缓存M0 | 属实。采用真实删改query/head的分层抽样，在原M5支持与其当前子集上流式归约。预留两套device CSR，正常回退无需重新编译/H2D，实际探测/同步/指针切换仍计时 |

旧 M5 的 author.refresh_every=0；不要将历史 Functional 的刷新误当作 M5 行为。四项修订服务同一完整方法，不增设科研前置 gate。

## 1. 计算图与实际绑定

~~~mermaid
flowchart TD
 I["N0 原输入、token布局、Dense预热"] --> M["M0: 固定 M5/原CSR"]
 M --> C["N1 step6真实M5前向捕获"]
 C --> A["N2 解析原子/局部合法域"]
 A --> L["N3 整数支持生成"]
 L --> Y["N4 原生actor头输出/WO/RMS/FFN/next K,V"]
 Y --> Z["N5 固定后继Q的z,t状态表"]
 Z --> P["N6 LP对偶+整数主问题"]
 P --> D["N7 成本或余量定价"]
 D --> L
 P --> V["N8 原生完整两层验收/双CSR注册"]
 V --> S["N9 实际稀疏推理"]
 S --> R{"预定调用点：探测实际修改行"}
 R -->|"通过"| S
 R -->|"失败"| B["切换原M0计划；仅有收益才重构"]
 B -.-> C
 S --> O["N10 真实输出、核时间、净延迟"]
~~~

### 1.1 既有组件与增量文件

以下相对路径以 tools/h3_author_compare 为根。建议按接口分模块，避免重写整个作者 pipeline。

| 新增文件/责任 | 直接复用源码 | 增量接口 |
|---|---|---|
| structural_runtime.py | [cli.py](cli.py) install/run_request；[calibrator.py](calibrator.py) _BlockInput 与 processor observer 生命周期 | install_structural_runtime(transformer, tracker, sparse, executor, recipe, trace, mode) |
| structural_capture.py | [background.py](background.py) Captured；calibrator._require_resident | 正常前向状态捕获；双块同驻留校准；shadow隔离 |
| structural_atoms.py | [kernels/block_sparse.py](kernels/block_sparse.py) SparsePlan、return_lse；[chain_read.py](chain_read.py) 解析归约 | tile级流式m/t、质量上界、原子缓存/分批 |
| structural_local.py | [chain_menu.py](chain_menu.py) 源标签/保护/嵌套预算；[role_policy.py](role_policy.py) 合法性 | shared-tile整数支持构造、拒绝原因、成本与方向 |
| structural_states.py | [deploy_solver.py](deploy_solver.py) packed_groups/alternate_heads；calibrator._shadow_block/_project | 多head、多block组真实状态、解析Z/U、按需重建 |
| structural_master.py | [joint_solver.py](joint_solver.py) 小菜单搜索；[lazy_search.py](lazy_search.py) 缓存 | LP实际割/对偶、整数选择、余量主问题 |
| structural_pricing.py | 上述真实状态；现有逐行原模型算子 | 原始对偶/归一化、局部VJP、合法支持定价 |
| structural_routes.py | [chain_plan.py](chain_plan.py) Packer；[sparse_executor.py](sparse_executor.py) SparseExecution | 任意合法mask→原序CSR；base/active双计划；epoch事务 |
| structural_probe.py | calibrator._probe_refresh 的生命周期思路 | 实际改写query/head抽样、两支持解析归约、回退与重构预算 |
| structural_trace.py | cli receipt、已有 evidence 汇总 | N0–N10日志、CUDA events、资产与速度账本 |

现有 ReaderKernel 接受每 actor 一个原逻辑block；不能将四个含多个block的组直接传入。现有 Packer 仅接受固定4组dose及byte levels，不能将任意结构化支持伪装为该接口。现有 SparseExecution 每 (layer,start,device) 只存一份计划，替换掩码会编译新CSR。V1.1 双计划注册表与多block映射为真实待实现增量。优先复用原排序、真实逐行tail和实际kernel，避免改原模型算子。已有私有学校适配器需在真实环境确认挂钩位置及两块驻留，OPEN_BINDING：最后一个后继block的 offload wrapper 返回前执行求解；若在普通 post-hook 时已经卸载，则在既有受控双块驻留作用域中运行，记录实际额外换入成本，不能假设驻留。

### 1.2 形状、坐标、精度

B=1（现有单序列 H3 路径），N为实际token数，H=实际heads（历史56），d=实际head_dim（128），D=hidden_size（5376），F=FFN内宽（14336），J为逻辑blocks。H、d、D、F以模型加载实际shape为准。原 processor 边界 query/key/value 形状 [1,N,H,d]，工具内部 head-major [H,N,d]；ctx.hidden [1,N,D]，temb 与原调制索引、RoPE保持原模型输入。head 输出 O [H,N,d]，沿原head次序合成 [1,N,Hd]，不是 D。M bool[H,J,J] 或原packbits，边(i,j)表示 query block i 读取 key block j。n_i∈[1,64] 是有效token数，补齐不得参与质量、范数或有效对。绝对原token索引由 block_id/row_indices 得到，不重新定义RoPE。

解析原子与主问题用FP32稳定归约；边界、约化价格和小oracle可FP64；LP/整数主问题用CPU float64系数。原生模型和最终CSR沿历史BF16/SM80合同，旧序；分桶形状须同实际部署校验。所有原子中心、配分函数与m/t采用同一解析路径。原生读出是独立验收对象，不能混用两者。所有资产绑定窗口键 (request,call,layer,epoch,M0_hash,M1_hash,layout_hash,dtype,backend)，换入口/支持/权重/调制即失效。

## 2. N0/N1：真实执行生命周期

### 2.1 启动

新增 CLI arm structural_p1_v1_1、budget_matched_mass；author_argv 将它们映射到原 M5 sparse工作流，仅自身的 instance hook 改路由。原 M5、Dense、Functional 各旧路径不变。原 CLI 非Dense要求同合同 Dense 收据；学校授权适配器若复用此前历史 Dense，明确身份和差异，禁止默默略过该前置校验或改变输入尺寸。产出实际 recipe、版本、输入/模型摘要、设备、放置与运行收据。STRUCTURAL_V1_SPEC 是方法设计快照，实施时产生可执行的独立配置，与旧 recipe 不混用。使用当前授权 H3_PYTHON、H3_MODEL_PATH、H3_UPSTREAM_DIR 及学校 single.env；具体 Slurm 资源以现有完整生成入口为准。

在原作者安装 processor 后，新 runtime 仅挂 instance；不安装 legacy _calibrate。读取原 tracker 的call索引，不在shadow推进tracker。对正常 step0..5 放行原作者Dense/record。step5结束保存不可变M0全部head组及原源保护规则、实际后继mask。step6真正执行M5，逐层捕获并复用已发生的工作。原始M0 plan是step6真实使用的计划，而非新复制一套基态shadow。

### 2.2 WindowContext

~~~python
@dataclass(frozen=True)
class WindowKey:
    request_id: str
    call: int
    layer: int
    epoch: int
    layout_hash: str
    base_mask_hash: str
    successor_mask_hash: str
    backend: str

@dataclass
class WindowContext:
    key: WindowKey
    ctx: _BlockInput
    qkv: tuple       # detached [H,N,d], original position
    head0: Tensor    # actual [H,N,d]
    y0: Tensor       # actual [1,N,D] after current block
    next_qkv: tuple  # actual [H,N,d]
    next_head0: Tensor
    next_y0: Tensor
    base_routes: object
    successor_routes: object
    actors: tuple    # disjoint original block lists
    readers: object  # audio/video train/audit original ids
~~~

这里 Tensor、_BlockInput 是真实类型绑定，非新造模型。注意推理tensor在inference_mode下不可直接用于常规autograd保存；N7优先手写局部VJP。若选择autograd，必须在 inference_mode(False) 内建立可微局部输入及兼容权重，不能对原inference tensor直接 requires_grad_(True)，其复制与显存开销单列。

仅当前活动层及其后继 capture 持有张量；非相邻窗口释放。block pre-hook 捕获实际输入；processor attend 或 SparseExecution 中取得原生 Q/K/V 与真实 head；block退出前保存 y0。后继block同理；在两个参数仍驻留的作用域中调用 N2–N8。正常forward不读shadow residual。用 try/finally 恢复 _shadow_block 临时processor；不额外运行采样器、作者路由tracker或随机操作。监测实际峰值，历史单卡接近显存上限，不能以小张量估算证明整机可行。

## 3. N2：有界原子归约与可删量上界

### 3.1 AtomTile 接口

~~~python
@dataclass
class AtomTile:
    head: int
    query_block: int
    query_ids: Tensor       # [R] actual ids, R<=64
    eligible_blocks: Tensor # [K] immutable original key-block IDs
    key_lengths: Tensor     # [K] actual lengths
    source_ids: Tensor      # [K]
    mass: Tensor            # [R,K] normalized to M0
    atom: Tensor            # [R,K,d] only current candidate chunk
    center: Tensor          # [R,d] same analytic softmax
    pi: Tensor              # [R,num_sources]
    logz: Tensor            # [R]
~~~

m,t意义见方法文档。对每个 head/query tile 按原 M0 CSR 遍历 key blocks，最多512 key tokens/矩形。第一遍对真实scores做稳定max/sum/weighted-V归约，取得解析中心、logZ与每块logZ_B；最后转成 m_B，按来源累加 pi。原生 kernel LSE可在其数值定义与所需解析分母核验一致时复用；原生低精度PV不能直接作为解析中心。第二遍仅对短名单计算加权向量 t_B；使用同一个全支持分母。小矩形scores释放，禁止N×N或跨所有heads全序列概率。首版每head/tile原子缓存≤32MiB；若同一tile候选超过缓存，则分批搜索，保留累计r,D、source mass、选择bitset与必要的已选向量或重算路径。工作区上限不是候选域上限。

Mref 的质量排序来自该真实 M0 分母，先在全部 E 上尝试低质量合法删边。原子初始候选池 min(|E|,max(128,2floor(|E|/4)+32))，覆盖 reference 删边，按确定性规则逐批扩展。可以用旧warmup统计提供排序提示，但本epoch的实际约束以真实当前输入为准。记N2每遍QK/PV与字节、缓存hit/recompute次数、allocated/reserved增量、耗时。避免重复对本地相同mask生成统计。

### 3.2 质量单约束的数学上界

对于一组共享支持的实际 query i，按升序排列 E 内质量 m_i,(b)，用FP64累加求 k_i=max{k:sum_{b<=k}m_i,(b)≤.10}。共同支持的删块数必≤U_mass=min_i k_i。实际head/tile上界进一步≤min(U_mass,floor(|E|/2))。这个 bound 忽略共享选择差异、来源和向量，只是上界，不是可行解。近边界使用足够精度，不因归约误差将上界低估。质量近均匀时，它量化 10% 质量约束为何限制块数。

有效pair权重 c_B=R*n_B，长度不等时不能用块数直接替代pair。可同时给出廉价上界：取 E 中最大的 U_mass 个 c_B 之和；如需更紧，逐query做单容量分数背包 max sum c_B x_B, sum m_iB x_B≤.10, x∈[0,1] 后取最小，再与剂量上界取小。首版默认只算前一个简单pair上界，不给每tile增加通用LP。保存 N2 mass-only count bound、pair bound、E大小，整层求和以真实 M0全层tile/pair 为分母。

## 4. N3：共享支持生成器与停止原因

### 4.1 局部状态与增量

一个tile所有实际query共享同一个 x_B∈{0,1}。维护 r=[R,d]，D=[R]，source_remaining=[R,M]，removed_count，removed_pairs。候选试探后以实际整数bitset复核。参考目标 floor(|E|/4)，新状态上限 floor(|E|/2)。identity、reference均通过当前层解析合同；参考的跨层合法性另检。

约束检查按以下顺序定义，不依赖试探执行顺序：

- HARD：原保留且可编辑、来源锚点/对角/保护行列、实际非空键。
- DOSE：不超过当前列请求的最大删量或同成本交换预算。
- MASS：所有实际 query 的 D_i≥.90。
- SOURCE_MASS：每原非空来源 M_im≥.80 pi_im。
- SOURCE_SHARE：.8 pi_im D_i ≤ M_im ≤ min(1,1.2 pi_im) D_i。
- VECTOR：所有实际 query 的 ||r_i||≤epsilon_i D_i。
- NUMERIC：有限数及有效形状；正分母先核对再执行除法。

对合法的数值候选尽量以残差不等式同时判定 mass/source/vector，不必为了记录而除以小分母。对于 D≤0 或非有限，VECTOR标记not_evaluated，不假装通过。拒绝计数按候选 move（一次单删/撤回/交换/双删）而不是违反的query数；另存违反query数和最大归一化余量。各拒绝原因可同时为真，唯一拒绝总数独立。候选尝试次数与唯一候选支持数分开，避免配对重复测试夸大阻塞。

~~~python
def inspect(candidate_state, limits):
    # returns per-candidate bitset and per-query violation magnitudes
    flags = evaluate_hard_dose_mass_source_vector_numeric(candidate_state, limits)
    return flags, not any(flags), max_violations(candidate_state, limits)

def try_moves(state, candidate_batch, price):
    trials = incremental_states(state, candidate_batch)
    flags, feasible, gaps = inspect(trials, limits)
    stats.add_attempts(flags, feasible, gaps)
    # Cost-first or priced objective, then exact deterministic tie break.
    return best_strict_improving_feasible_move(trials, feasible, price)
~~~

### 4.2 有界搜索与输出

从identity生成最大可行删量状态。当前未删合法候选批量测试单删；选择增加tile节省、其次有效pair、再最大局部限额余量的候选。若没有合格单删，利用当前r与t方向、负内积和质量余量选最多8项做双删，均在实际约束下比较。达到剂量上限、所有剩余候选检查完、无改进或预算耗尽即停止。为同成本向量修复，从ref执行同键长撤回/删入交换，一次完整有改进扫描；只接受严格降低最大归一化响应且不破坏已有约束的动作。保持独特支持与所有原索引。价格模式以实际原始/同尺度 \(\Delta c+\langle g,\Delta o\rangle\) 或余量价格构造；价格来自固定真实状态，只作候选生成，不假定线性外推精确。

所有模式在每个tile最多执行一次实际候选扫描及有改进的有限贪心循环；最大 accepted 单/双删由剂量上限给定，同成本交换和定价循环按一轮不重复访问支持的扫描；整个窗口2轮定价，每组每轮最多1条新真实列。需要扩充短名单时按批次继续，实际已检查/未检查E明确记录。算法无需提前保存指数级组合。

记录：
- attempts、unique_supports、accepted_by_move、rejected_any、reject_total_mass、reject_vector_error、reject_source_mass、reject_source_share、reject_hard、reject_dose、reject_numeric、reject_multiple、vector_not_evaluated。
- terminal_scan_flags：最后一轮未成功的合法域候选的flags直方图；final_stop_reason∈{dose_cap, no_eligible_edges, domain_exhausted, local_constraints, no_price_improvement, candidate_budget, time_budget, numeric_failure}。若local_constraints，分开记录 mass_only、vector_only、source_only、mixed的阻塞候选数；只有最后完整检查域才可称“此域无可行单/双移动”，不宣称全局不可行。
- mass_only_upper_tiles/pairs、achieved_tiles/pairs、cap_tiles、reference_actual_dose、minD、max_vector_utilization、source_slack；按head/query/组聚合，保留计数与真实有效pair加权。不要根据尝试次数单独断言数学约束是全局瓶颈。

每个组由多个tile/heads的最终mask构成列。记录未改行；如果所有组仅identity，正常生成M5并报告实际零增量，而非人为放宽D。第一批运行后依据上述数据判断是否探索D、份额带、tile几何或更好的向量构造。

## 5. N4/N5：真实可达状态与跨层表

### 5.1 组内多head、多block执行

当前 q,k,v 来自共同入口；只重算改变的 head/query block（用原CSR顺序、保留所有合法键）。每个 affected token 的全部heads按原索引拼成完整 O，包括未改变head的原输出。使用原生 _shadow_block 对实际局部行执行WO、门控残差、RMS/Ada、SwiGLU；_project 对得到的局部 Y 计算下一层所有heads的K/V。组内禁止对不同head的post-FFN状态相加。批量行填充使用已验证的native bucket；此前验证的桶为512/1024/3072/4096/12288等（见 [DEPLOYED_SEARCH.md](DEPLOYED_SEARCH.md)），对本次真实shape/硬件若桶路径不匹配，走原生形状并计成本。P2关闭，记录其未来启用需要的实际R、变化head、候选秩、构表时间。

Column持有 group_id、support_id、mask_delta（仅所属原行）、整数保留tiles/pairs、actor位移、z/t及必要的数值元数据。真实状态K/V临时构造，优先在单组候选完成后立即归约N5并释放；所选列/参考按需重建，重建时间计入N4/N8。避免整个请求缓存所有候选KV。四组多块的完整合法状态生成后，下一层未写入行和Q固定。

### 5.2 ReaderBank接口

~~~python
# S=H*R_train (or audit separately), G=4, J_g=number of columns
bank.z[g]          # [J_g,S], analytic Delta Z/Z0
bank.t[g]          # [J_g,S,d], analytic (Delta U-o0 Delta Z)/Z0
bank.cost_tiles[g] # [J_g] integer
bank.cost_pairs[g] # [J_g] integer
bank.support_ids[g]
bank.eps           # [S] positive, fixed reference
bank.den_min       # 0.10
~~~

对每个 reader/head 只读真实 next mask 中的原key索引，按相同解析分母与中心构造组的z/t。把S的索引明确为(reader,head)或(head,reader)，所有表和价格统一顺序。identity列 z=t=0（直接定义，避免两次数值归约制造非零）。实际不同组K/V独立、下一层每个固定reader只需一次Q；共同分母保持为1+sum z。训练与审计数据分开；只有探索表进入主问题，审计用于最终诊断。记录不可见组及可见权重，不能把无响应等同于无害。

原 ReaderKernel 的 owner 原来是block→唯一actor tile。扩展为 block_to_group[J]（-1背景）、block_to_local_offset[J]、state_offsets[group,option,block]，每个状态按实际block行/补齐64组织所有head KV；一组多个block时 prefix cut[readerCTA,group] 为该组首个实际可见key tile在固定CSR中的索引，未见组取end；候选从所有改变组最早cut继续完整后缀，保持原cast与归约次序。此为可选的同序原生读者加速，N8完整两层仍为最终真实oracle。首个正确链路允许先使用原生CSR在实际整包或只读者query块上复核，不将旧单块API假装为多块支持；不得宣称未实现的reader复用速度。N5解析表用于LP和定价，不承诺BF16逐位等价。

## 6. N6/N7：主问题、真实对偶与尺度一致的定价

### 6.1 主问题的可执行LP形式

把列选择变量展开为 x_{gk}∈[0,1]，每组sum_k x=1，整数解另要求one-hot。将 tile 成本除以固定正数 C0（本窗口M0各actor组的总保留tile数；无actor时跳过窗口），得到 \(\bar c_{gk}=c_{gk}/C_0\)。整个窗口所有轮次使用同一C0；整数账本仍使用原整数tiles/pairs。LP只优化这一主成本，次级有效pair用于整数同tile解的词典序比较，不把未经标定的微小扰动混入对偶。约束以实际epsilon和统一尺度构造，LP内部可行尺度与报告原尺度均记录。

对每个s的分母：\(-\sum z x\le1-d_{\min}\)，d_min=.10。锥的方向割（u为单位向量）：

$$
\sum_{gk}(u^\top t_{sgk}-\epsilon_s z_{sgk})x_{gk}\le\epsilon_s.
$$

求 SciPy linprog(method="highs") 的实际 LP（可用等价接口）。HiGHS 的A_ub≤b_ub row marginal对应拉格朗日乘子的负号。对已求解方向割 a，令 alpha_a=-marginal_a≥0；对分母约束 eta_s=-marginal_s≥0。对等式sum x=1，令 gamma_g=-equality_marginal_g，使用这一符号一致性定义；若直接使用 equality marginal y_g，则 reduced cost 加的是 -y_g。保存实际求解版本及切平面。汇总：

$$
\lambda_s=\sum_{a\in s}\alpha_a u_a,\quad
\nu_s=\sum_{a\in s}\alpha_a,\quad
b_s=\nu_s\epsilon_s+\eta_s.
$$

核对 ||lambda||≤nu。原成本主问题的组价格 \(\psi_{gk}=\bar c_{gk}+\sum_s(\lambda_s^\top t_{sgk}-b_sz_{sgk})\)，约化成本 rc=psi+gamma_g（等价psi-y_g）。LP上界/下界变量对偶可影响已有列KKT；新列在零处的约化成本按实际约束与one-hot价格算，不能把旧列 x=1 的上界marginal当作新列代价。为避免冗余，可仅用 x≥0+one-hot 等式约束隐含 x≤1。已在LP中求解的有限割提供受限锥问题的放松下界；若新增列，重新构造相同方向割的列系数并重解，不把旧受限菜单下界称为全域下界。整数 oracle可枚举小菜单或 MILP外逼近，不能替代LP。所有整数候选检查原始完整锥、真实成本、D及组合法性。reference若跨层不满足，不能当可行解；identity始终可行。

### 6.2 余量主问题与 µ

当成本主问题的功能价格无有效信号，先在本地约束下尝试纯成本方向。若成本方向饱和，则在固定当前成本上界 \(\bar C(x)\le\bar C_{\rm inc}\) 下求：

$$
\min_{x,\rho}\rho,\quad
\|T_s(x)\|\le\epsilon_s(D_s(x)+\rho),\quad D_s(x)\ge.10 .
$$

rho为自由标量；LP变量bounds=(None,None)，不是默认非负。至少一个有效方向割（例如从基态或已存在的非零残差初始化；若所有t为零，也可选固定单位方向保证rho有下界），确保初始LP有限；方向割为
\(\sum(u^\top t-\epsilon z)x-\epsilon_s\rho\le\epsilon_s\)。
采用同一实际切平面池，额外记录成本行。令成本上限的非负拉格朗日乘子 µ=-marginal_cost，其他对偶同上。余量主问题的原始组价格：

$$
\boxed{\psi_g^{margin}(a)=
\mu\bar c_g(a)+\sum_s[\lambda_s^\top t_{sg}(a)-b_sz_{sg}(a)] .}
$$

当 µ=0 时，价格只含功能项；成本上限仍在主问题中，组内新列可与其他组联合满足预算，不能用局部“同成本”错误排除全部可补偿列。当 µ>0，除以µ得到等价的 \(\bar c+\sum_s[(\lambda/\mu)^\top t-(b/\mu)z]\)。若以raw tile c计量，成本乘子需换为 µ/C0；不能把对归一化成本的µ直接叠到原整数cost上。**实现默认使用原始齐次价格，必要时以所有系数的共同正尺度缩放**，避免 µ 极小导致溢出；若显示 cost-normalized 价格，则同时除 lambda、nu、eta、b、one-hot价格和比较公差。µ低于数值分辨率时使用纯功能项生成proposal，仍以原始价格/约化成本验收新列。活跃成本约束也可能µ=0，不依据slack alone决定。自由rho的对偶驻点提供检查 \(\sum_s\nu_s\epsilon_s=1\)（在该LP有最优解、rho无额外bound时）。若将约束行缩放，先将marginal还原到原行系数。日志保存mu、C0、mode、原始price和normalized price（可表示时）、stationarity residual。

### 6.3 定价 VJP 与 N3 的真实结合

价格沿原模型局部链路传播。对于reader s可见的实际actor key j，\(w'_{sj}=N^+_{sj}\exp(q_s^\top k'_j/\sqrt d)/Z_s^0\)。本地状态价格去掉常数为 \(\sum_{sj} w'_{sj}[\lambda_s^\top(v'_j-o_s^0)-b_s]\)。因此

$$
G_{v_j}=\sum_s w'_{sj}\lambda_s,\quad
G_{k_j}=\sum_s w'_{sj}q_s[\lambda_s^\top(v'_j-o_s^0)-b_s]/\sqrt d .
$$

按 head/reader/actor chunk 流式计算，不展开全token矩阵。K是下一层真实RoPE及K norm后的向量。推荐显式局部反传而非整段模型autograd，依真实模块顺序执行：
1. 将 G_k 通过实际RoPE的转置（旋转部分逆旋，直通部分保持）及实际K归一化VJP，合并 K/V投影的转置，得到 next modulated hidden 梯度。通过next RMS/Ada到Y。
2. 当前 Y=z+g_F⊙W_down(u⊙SiLU(v))（按实际 fused 投影 chunk 顺序/偏置）。从G_Y先得 G_h=W_down^T(g_F⊙G_Y)，再 G_u=G_h⊙SiLU(v)，G_v=G_h⊙u⊙SiLU'(v)。经 W_ug^T 到 modulated RMS 输出，加残差直接梯度。
3. 对任意逐行 n=beta+Gamma⊙z/sigma，sigma=sqrt(mean(z²)+eps)，VJP 为
$$
G_z=(\Gamma\odot G_n)/\sigma-z\langle\Gamma\odot G_n,z\rangle/(D\sigma^3).
$$
加上 Y 的残差梯度，经当前 z=x+g_A⊙WO(o) 的 VJP，\(G_o=W_O^\top(g_A\odot G_z)\)，恢复 [H,R,d]。真实 Ada/RMS、gate、偏置和RoPE由固定源码/模块确定，不另设不同激活。
4. 以上是连续算术的价格方向，原生BF16中间舍入单独保留；不宣称其是离散部署梯度。在小fixture用autograd/差分核对公式。真实列由N4/N5重算。

对每个实际 tile，N3 使用 \(\Delta\psi_{\rm pred}=\mu_c\Delta\bar c+\sum_{i\in I}\langle G_{o_i},\Delta o_i\rangle\)，成本主问题 µ_c=1，余量主问题 µ_c=µ。对删除/撤回/交换统一由r,D原子计算 \(\Delta o\)，实际逐query本地质量/来源/向量约束必须满足。允许单组成本变化，由主问题联合分配。每轮至少尝试生成新的support而非重排旧列；若无更优实际价格则保留已有列。定价候选选定后复算完整真实价格，只有实际合法支持且有负约化成本（或事先声明的同成本真实余量新增机会）才入表；最终用成本主问题重选并原生验收。两轮无收益正常结束；区分 no_signal、cost_only、margin_price、finite_move_fallback、no_new_support、no_negative_rc。不要构造虚假非零梯度。

## 7. N8：原生验收、双计划缓存与原子提交

### 7.1 原生验收

从真正step6或重构调用的捕获入口独立执行所选当前层及固定后继层，所有token真实更新。复用已有 _run/_shadow_block 路径。比较原保护行/Q不变量、实际actor状态、完整音频与视频reader损失（按各自reference的1.25倍及既定floor）；native头与解析锥的差异单独保存。最多selected与reference两条整包；reference必须满足其native合同及后继分母等硬约束才允许回退，否则选M0。独立audit与全目标/非目标读数不用于重新搜索。只提交真实mask；不写入shadow hidden或改变实际sampler。记录 selected_solver/reference/M5 来源与拒绝原因。

### 7.2 双计划注册表

原 SparsePlan 的 row_indices、counts、row_ptr、col_indices 是不可变设备张量。原 _recorded_plan 对packed mask变更会重建且覆盖缓存。新增 request-scoped registry：

~~~python
@dataclass(frozen=True)
class PlanSet:
    layout_id: str
    layer: int
    mask_id: str
    packed_masks: tuple
    plans: tuple          # all head groups, original CSR order
    densities: tuple
    pairs: int
    tiles: int

@dataclass
class LayerRoute:
    base: PlanSet         # immutable M0, retained from paid step6
    active: PlanSet       # initially aliases base
    pending: PlanSet | None
    epoch: int
    rebuild_count: int
    probes: object
~~~

base和active共享同一原坐标 geometry row_indices/counts，支持相同的head group分割；每种不同mask持有自己的row_ptr/col_indices。保留原 M0 packed bytes 与实际 device plan，不覆写base。N8新CSR从实际selected bool mask按原block索引顺序压实；可复用 chain_plan 的压实原语，不复用固定dose接口。验证group长度、指针单调、有效block索引、原保护、tile/pair与mask hash。一个PlanSet内全部head groups先构造完再提交；更新 sparse.recorded 的引用与active PlanSet保持一致，不能先更新部分group或调用旧会重建的 _recorded_plan。修改 SparseExecution 增加 registered dispatch，非本研究arm仍走旧缓存；在正常 _attend_recorded 中用当前active快照，完成所有head groups后仅一次 sparse_calls/density_sum 更新。shadow/probe不修改原作者计数器。

M0 device plan从真实step6继承，不为回退重复复制。另存active plan的内存需计入峰值。若一层原M0有300万tile，int32 col_indices约12MB，24层约288MB（仅索引列，实际另计ptr与共享几何）；该数量级不是额外显存一定可忽略的保证，历史A100请求已接近80GB。用实际 SparsePlan.metadata 和底层storage去重记 base/active新增字节、peak。若保留设备base不可行，显式采用CPU保留+恢复时H2D/重建并计时，或者保持该层M0；不能宣称零重建路径。

提交发生在下一次call边界，或该层attention尚未执行前的回退。同一层/调用的所有head groups必须使用同一版本。单stream下switch只是选择已准备的base对象和对应packed mask/density，fast path 不重新压实、不传输CSR、不重新执行attention。若计划仍在其他stream消费，记录生命周期/event并按正确依赖释放；不要将旧GPU buffer提前回收。仍需测量Python dispatch、同步、探测、真实M0较高kernel时间，不能称严格零额外开销。

## 8. N9：实际删改行探针与状态机

### 8.1 探针对象

每个活动层在call10/14/18/22/26的attention之前，利用本次真实Q/K/V。令 \(\mathcal P=\{(h,I): M_0[h,I]\setminus M_{\rm active}[h,I]\ne\varnothing\}\)。探针只能来自P中的实际有效 query token i；不从未删行、硬保护行或补齐行选取。每epoch最多8个不同(query_id,head)对（不足8时全取）。按实际改写head group先覆盖至多7个组，再使用剩余名额覆盖高风险来源/高删量/低校准余量的实际行；在可行时优先覆盖删除跨来源key的行。多个head group与来源组合超过8时，记录未覆盖类。保护音频query本身不可删，因此跨模态覆盖指可写条件行对音频/视觉/文本来源的实际删除或读回关系，不伪造对保护音频行的直接探测。选择使用N3/N8已有统计，固定于epoch；重新构造后重新选。记录sample_ids、head、query source、deleted source、删除数及校准余量。

### 8.2 双支持归约

对每个探针仅沿原 M0 的保留key做一次分块QK。使用稳定共同指数尺度同时归约 M0 和 active 子集的 Z/U 与来源质量。两个支持都使用真实本步Q/K/V，不重跑完整M5或全Dense。设 \(Z_0,U_0,Z_1,U_1\) 为本步统计：

$$
D=Z_1/Z_0,\qquad \delta o=U_1/Z_1-U_0/Z_0 .
$$

按V1.1检查D≥.90、来源质量与份额带；比较同一(epoch,i,h)校准保存的相对head限额，漂移容限乘1.25，使用相同norm/floor及原约束尺度。先验证正分母、有限数。V1.1 的探针是解析FP32局部读出检查，非完整BF16原生后继或终端保证。实际样本失败立即走本层base。记录 margin、失败query与原因。

探针量级估算：8对query/head，N≈25–28k，d=128，原M5平均保留密度约.27时，QK+PV约4*8*.27*N*d≈28–31 MFLOPs（共用两支持读取时的主矩阵量级，额外归约另计）；若误做全Dense约104–115 MFLOPs。BF16独立head K/V读取约8*.27*N*d*4 bytes≈28–31 MB，实际共享、缓存、索引、GPU launch与主机同步决定耗时。若8个样本集中在不等支持，使用真实 key 数替代均值。24层×5次最多120次探测；微秒级延迟不是已验证事实。统一用小批kernel、一次小结果回传/决策；分别记录probe_gpu_ms与probe_wall_ms，不在每个样本逐次同步。

### 8.3 状态机

~~~text
BASE (M0)
  call6 capture -> N2..N8 -> PENDING
PENDING
  next call boundary -> ACTIVE(epoch)
ACTIVE
  ordinary call: use current plan
  scheduled probe pass: use current plan
  scheduled probe fail: active=base before attention -> BASE_FALLBACK
BASE_FALLBACK
  if rebuild_count==0 and >=8 future calls
     and measured remaining gross savings exceed complete rebuild+probe cost:
      capture already-paid current M5 pair -> N2..N8 -> PENDING
      rebuild_count += 1
  otherwise: remain BASE for request
  second failure: remain BASE
~~~

检查失败调用本身使用M0；若本层和后继共同驻留，可以复用这一次正常前向捕获并重新构造，下一调用才生效。最多每层一次额外重构，按剩余实际收益决定，缺少可信配对层计时则不重构。记录step/epoch、实际使用支持、实际核时间、base回退计数、重构请求/原因/成本、实际有效复用次数；不可用名义22次替代实际复用。P1和同预算mass对照使用同一真实执行日程作为离线配对：mass复用P1记录的每head/query/键长配额及原硬边/锚点身份，在自身当时的真实Q/K上按mass选边。刷新时自己的状态可能已不同；若不可匹配则明确标记不配对，不用修改配额或用P1未来激活代替自身。mass probe仅诊断，遵守该配对日程；它不是独立在线自适应策略。原M5固定。

## 9. N9/N10：完整方法的性能与质量账本

### 9.1 三种时间口径（必须同时报告）

1. **同后端kernel纯执行收益。** 固定比较集合 W={(call,layer):call=7..28, layer∈{2,4,...,48}}，共528项/请求。即使P1某层恢复M0或未产生新支持也计入W，不筛掉失败层。每项累计全部真实attention head-group kernel 的CUDA event耗时；不含Q/K/V投影、CSR编译、probe、tail/FFN或concat。M5使用相同后端、设备、计时hook与同一case/seed。另报真正活动子集 A={W内实际选中非M0的项}，在M5臂上取相同(call,layer)记录，注明A是后验子集，不能替代W。单独报告活动层减少tile/pair与kernel时间比例、每层/步分布、实际kernel次数。对真实输入的端到端轨迹配对不意味着两臂Q/K/V相同；N1或代表窗口的固定QKV重放可作为已有资产上的局部kernel因果诊断，非新前置实验。
2. **denoiser阶段总墙钟与增量开销。** 真实29次调用，包括Dense、正常M5捕获、新支持、回退、刷新及全部N2–N8。N9按实际call/层事件记录 attention、projection/WO/FFN（可得则独立分项）、probe、compile、capture、solve、offload等，使用互斥计时或标注包含关系；CUDA kernel时间与CPU墙钟/异步传输不能无条件直接相减。另报每epoch的实际新增开销和可归因毛收益。若能构造不重叠增量账本，定义 \(T_{\rm net,accounted}=\sum_W(T_{\rm M5,attn}-T_{\rm P1,attn})-T_{\rm added}\)；否则明确它仅为核收益扣可测开销的估计，实际denoiser墙钟负责净收益结论。
3. **完整请求。** 统一 cli.run_request 的同步墙钟：输入处理、条件编码、全部去噪、VAE与音频解码，含所有额外开销，load和save/序列化另计，并额外报告load+request+save。记录peak allocated/reserved、失败/重试、实际生成输出。完整请求速度比 M5_wall/P1_wall 与绝对差同时报告。kernel赢只说明路由和执行核有毛收益；“CSR已回本”需毛收益覆盖编译/缓存/切换费用；方法净加速以真实完整请求为准。

对指定W，

$$
S_{\rm kernel,W}=1-\frac{\sum_W T^{P1}_{call,layer}}{\sum_W T^{M5}_{call,layer}},\qquad
S_{\rm E2E}=1-\frac{T_{\rm request}^{P1}}{T_{\rm request}^{M5}}.
$$

相对于同一M5完整请求，理想忽略其他变化的时间降幅是活动层基线核时间占整个请求比例乘核降幅，再扣新增开销占比；由实际记录算此比例。历史估算的1.5%–3%只是情景，不是实测或硬上界。相同有效pair降幅也不保证相同kernel耗时降幅（ragged padding、CSR行长、带宽、occupancy与launch）。记录tile和有效pair两个分母。

### 9.2 计时实现

在原 SparseExecution._attend_recorded 内，围绕实际 run_plan launches 记录CUDA event。建议一个head group一对event或一个layer的连续kernel区间；两者语义分开，只有确实不含plan、probe、cat及其它CUDA操作的区间才称纯kernel。事件在同一CUDA stream；请求结束或既有阶段同步后再统一收集elapsed_time，禁止每tile/每head单独同步。两臂一致使用同一采集方案。对于多stream不把重叠GPU耗时当墙钟。计时标明探测同步与日志写出的实际影响；第一次完整方法执行直接得到结果，若净差接近抖动再用同卡同环境轮换顺序重复完整请求，而非扩大前置小实验。

### 9.3 质量与对照

沿用同source、seed、原采样、帧数/分辨率/权重/精度，完整 M5、Structural-P1 V1.1、同head/query/键长且epoch匹配mass。保留配对Dense参照身份。视频PSNR/SSIM、音频SNR/logmel、真实音画同步观察与完整媒体分别报告；局部velocity与最终质量不是同一指标。首轮smoke为一个窗口的完整请求，full为24层对的两个既有来源。节点数据优先从这次真实运行中获得；无需先安排谱、定价、跨层、后缀等独立科学实验。

## 10. 关键节点的日志与资产契约

机器记录定义见 [STRUCTURAL_V1_TRACE_CONTRACT.json](../../research/h3_author_compare/STRUCTURAL_V1_TRACE_CONTRACT.json)。每请求小型JSON收据、每窗口/epoch N1–N8聚合、每层/step的N9计时工作量、最终N10指标及媒体。私有代表快照仍取step6层24/36；额外重构可选保存同层实际入口。所有记录包含 method_version、run/case/seed、call、layer、epoch、mask/layout摘要、数值路径、时间单位、选中来源。保留原始有符号原子/响应只在代表样本，不保存所有层巨型张量。

| 节点 | 必需产物 | 后续定位问题 |
|---|---|---|
| N0 | M0、几何/角色/保护/源锚点，原始模型与请求身份 | 基态身份、理论域上限 |
| N1 | 真实捕获identity、窗口入口与驻留、实际捕获耗时 | 捕获/重复前向、offload、shape |
| N2 | 质量单约束上界、统计耗时/字节、候选域、代表tile的谱 | D限制 vs 候选空间、构造成本 |
| N3 | 分原因拒绝、最终阻塞、实际支持/成本、不同合法列 | 本地向量/模态竞争/剂量限制 |
| N4 | 原生tail/KV、actor误差、变更行/head、真实批量/秩和成本 | P2是否值得启用、数值shape |
| N5 | 自然固定Q检查、实际可见性、Z/U范围、共同分母/相加差 | 数学结构、读者与BF16差 |
| N6 | 真实LP状态/下界/割、整数选择与成本 | 求解差距、实际约束 |
| N7 | 原始/归一化价格、mu、方向模式、真实约化成本、增列前后成本 | 定价有无构造增量 |
| N8 | 原生验收、fallback来源、双计划hash/bytes/compile | 部署、缓存与局部功能 |
| N9 | 528固定槽与实际活动子集、探针/回退/刷新、实际kernel事件 | 漂移、真实核收益、回本 |
| N10 | 完整音画、分角色指标、denoiser/请求/加载保存时间与峰值显存 | 最终质量和净速度 |

日志字段缺失用null和缺项原因，不用0冒充实测。节点耗时明确inclusive/exclusive，跨stream重叠不重复相加。基态回退是合法执行结果，不应隐去对应slot，也不计入solver成功次数。

## 11. 实施顺序和最低测试（同一完整方法）

首先接通 N0/N1/N8/N9 的原M5 identity路径（同一完整request的smoke），再将N2–N7的真实算法装入同一入口，完成真实媒体和全部节点收据。最小单元测试服务本次集成，不作为单独科研阶段：

| 测试 | 实际oracle |
|---|---|
| Atom/局部整数 | 合成小tile的全支持重算，零动作、ragged、近分母边界、双删抵消；D-only/vector-only/双违规统计互不混淆，质量上界≥合法删量 |
| 状态/读者 | 两个真实不重叠组、组内多head，组合解析与直接softmax；原生Q不变量及原生整包；原位RoPE、固定next mask |
| 主问题/定价 | 小菜单枚举作整数oracle；真实LP对偶符号/rc；µ=0、正常µ、近零µ的齐次缩放保持排序；free rho驻点；加入真实列后记录重新求解 |
| 缓存/probe | 仅修改行进入sample；全部head groups同epoch；回退时device plan身份不变、无plan rebuild/H2D（若预驻留），密度与kernel计数仅正常执行一次；失效layout不复用旧plan |
| 生命周期/timing | step6仍M5、step7生效、探测失败同调用使用M0、重构下一调用生效；真实29次调用、完整解码；固定W=528（full），未改层/回退不遗漏 |

数学/局部单元检查后立即跑真实完整生成。按实际结果决策：删量不足先N2/N3/N6/N8，定价无新列先N6/N7，质量下降先N4/N5/N8/N9，稳态核时间不降先实际tile和kernel，核降而请求不快先N2..N8与探测开销。P2保持第二研究方向，只有实际N4瓶颈、候选规模和同批量成本证明有潜力时启用。历史负结果保留，生产默认不变。

本文提供的是详细实施设计，不是已执行代码或GPU性能结果。实施者须交付可执行新recipe、源码、完整真实音画、N0–N10记录和实际质量/性能，再根据同一计算图定位。
