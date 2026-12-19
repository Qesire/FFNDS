# H3 作者方法优先对照：执行与验收

**V1.1 详细实现入口：** [计算图与实施手册](STRUCTURAL_IMPLEMENTATION_V1.md) · [节点记录契约](../../research/h3_author_compare/STRUCTURAL_V1_TRACE_CONTRACT.json)。质量上界与截断分因、原始/余量对偶尺度、实际删除行探针、双CSR回退及活动核/整轨计时按此执行，仍先实现并完成完整生成。

**V1.1 启动修订：** [风险审查](STRUCTURAL_V1_AUDIT.md) · [完整方法](STRUCTURAL_PIPELINE_V1.md)。参考剂量1/4、可编辑上限1/2；原子按 CSR 分块，显式 LP 对偶与零价格定价，带预算的漂移恢复/刷新；仍先实现和运行完整生成，再依据 N0–N10 定位。

**当前实验入口：** [完整方法 V1 §7](STRUCTURAL_PIPELINE_V1.md#7-先运行完整方法再根据记录展开实验)。先接通真实完整请求，再执行 full 配方的24个不重叠层对；报告真实质量、稀疏率、净延迟及 N0–N10。原实验流程仅作为基线复现和事后诊断依据。

**当前方法探索顺序（2026-12-19）：** 以 [STRUCTURAL_METHODS.md §8](STRUCTURAL_METHODS.md#8-接下来的最小方法探索闭环) 为准。先从当前层实际向量原子构造多预算合法支持（A），再利用保护查询不变量研究跨层联合成本前沿（B）；在此基础上兑现实际成本并条件启用 P2（C），以独立来源及真实生成验收（D）。原有终端、路径和延迟读回实验仅作为机制证据；历史建议不再作为下一任务。生产配置和原基线协议保持。

**八窗路径干预之后**　[实施方案](CHAIN.md)和[结果](../../evidence/H3_CHAIN.md)已覆盖同预算选块、条件中继、删量和设备侧 CSR。后续区分量化噪声和跨层中继，在新来源验证净延迟与分模态质量，保留原生产入口。

**六窗终端响应之后**　[本轮 E1–E3](TERMINAL.md)已完成[稠密与冻结 M5 双后缀实测](../../evidence/H3_TERMINAL.md)。后续在新来源比较同标注量的收缩、均值、无读者门控和精确交互，按音画分别验证误差、超限率与同预算首选。构造、标定和实际求解都要进入成本核算。以下保留历史计划。

**四窗后缀重放后的顺序**　[部署数值](../../evidence/H3_DEPLOYED_SEARCH.md)及[读者与真实后缀检验](../../evidence/H3_OBSERVABILITY.md)已经完成。新的 E2 对照在独立入口检验净收益排序，并使用同一数值后端的全支持参照。按角色分别检验单步音画 velocity，再评估较小的成组删块档和实际校准总成本。P2 冻结为诊断。旧生成协议与生产预算不变。

**2026-12-18 研究顺序更新：** 后续机制实验以 [研究总纲 §8](RESEARCH_THESIS.md#8-最小研究闭环与推进条件) 为准，优先验证共同真实窗口下的跨 actor 联合求解（P1），再验证共享投影摊销（P2）。本文保留原执行版本的配对协议与历史资源预检口径，供冻结基线复现；新增实验须独立 recipe 和输出目录。

此分支先在原作者用例上建立可复核的 Dense 与作者 M5 对照，再比较 `functional_m5`。同一 case/seed 使用同一原模型、BF16 精度、注意力后端、条件处理、采样设置和设备放置策略。公开仓库保存执行器、冻结的非私有 recipe 和测试；私有作者源码、case 配置、提示词、输入媒体、张量及逐次结果均留在外部授权目录。

环境的已知配置、缺失收据与 40/80GB 接近路线见 [AUTHOR_ENVIRONMENT_ALIGNMENT.md](AUTHOR_ENVIRONMENT_ALIGNMENT.md)。本文固定作者 main M5；独立 kaiqin 分支已有真实 kernel，但其执行器和计时尚未接入本次对照。BF16 设置保留原模型规定的 FP32 模块边界。

## 1. 三个比较对象

| arm | 执行对象 | 能支持的结论 |
|---|---|---|
| `dense` | 原作者工作流中的完整注意力参照 | 原完整用例的可运行性、资源门槛及配对基准 |
| `author_m5` | 固定作者提交与原 M5 参数的执行路径 | 作者方案在同一工作流、硬件和用例上的本地复现 |
| `functional_m5` | 保持模型和原位置身份，在相同任务与预算口径下应用本分支实现 | 对作者 M5 的受控方法差异；实际收益由结果确定 |

作者源码从 `H3_UPSTREAM_DIR` 读取，不复制进公开分支。`--case NAME` 表示该目录下的 `cases/NAME`；它不是公开 recipe 文件。名称清单 `H3_CASE_LIST` 和任务矩阵 `H3_TASKS_FILE` 都保存在公开仓库外。

## 2. 学校环境依据与当前边界

已核的历史真实提交使用 `P107-A100 / competition / qos_p107-a100`，资源为单张 `gpu:A100:1`。学校项目根目录记录为 `/public/home/scc/pb23061276/projects/wan-quant`；已有 Python 路径为 `/public/home/scc/pb23061276/miniconda3/envs/hif4/bin/python3.11`。这些是有来源的启动默认值，不证明本次配额或资产仍然有效。

- [原始提交回执](https://github.com/Qesire/FFNDS/blob/edc58e8ae0faec743c50aeaa208527e3dfc95d9f/reports/20261114/g20_two_track_core/A_Q1_RESIDUAL/v1/evidence/SUBMITTED.json)：分区、账户、QOS、GPU 规格。新的脚本不沿用旧节点绑定。
- [原始环境与权重 scope](https://github.com/Qesire/FFNDS/blob/edc58e8ae0faec743c50aeaa208527e3dfc95d9f/reports/20261114/g20_two_track_core/A_Q1_RESIDUAL/v1/evidence/scope.json)：`hif4` Python 3.11 与当时的 PyTorch 2.10.0+cu128。这份权重记录属于 Wan，不能充当 H3 资产证明。
- [学校运行手册](https://github.com/Qesire/FFNDS/blob/edc58e8ae0faec743c50aeaa208527e3dfc95d9f/research/diagnostics/wan_temporal_fishscale/SCHOOL_CLUSTER_RUNBOOK.md)：`Students / stu / qos_stu_medium_2gpu` 只是历史替代提示，需要现场核实。
- [H3 原研究的数值证据范围](https://github.com/Qesire/FFNDS/blob/d8cd237a5157d7c4b5b74d5e9c43af4b14424271/research/learning_tree/h3_geometry_tensor_product_oracle_results.json)：明确为合成 Float64 代数，没有 H3 权重、生成或 GPU 计时。

本准备阶段没有连接学校集群，没有提交 Slurm 作业，也没有核实学校已有 H3 checkpoint、真实 case 输入或激活缓存。`MiniMaxAI/MiniMax-H3` 是模型输入标识，不能被描述为已下载的本地资产。已有本地 snapshot 时通过 `H3_MODEL_PATH` 明确指定；CLI 对 hub ID 只查本地缓存，不自动下载。当前作者路径要求含 `transformer_ref/` 的原 Ref2VA snapshot，不能用先前结构研究中的其他 H3 权重配置代替。

## 3. 资源门槛由原完整 Dense 用例实测

环境预检只核对真实 Slurm 身份、Python/package 版本、外部路径、每张 GPU 各自的可用显存与 BF16 能力。预检进程在启动模型前退出，释放自己的 CUDA context。

当前 group offload 只作用于 Transformer。若实际分到 40GB A100，conditioner 仍需单独的保持精度卸载或分片；这条路径尚未实现。原生组件卸载在 80GB 上是有官方依据的候选路径，原 case 的峰值仍需实测。原作者具体 GPU 型号、完整环境和历史模型 snapshot 尚未归档，首轮结论使用本地同条件对照口径。

模型准入由同一 case、seed、BF16、后端和 placement 的完整 `dense` 运行决定。没有把估算峰值设成静态拒绝阈值；也不把两张 GPU 的显存相加来假定单进程模型可运行。增加 GPU 数只改变实际分配，跨卡放置必须由经过验证的模型执行路径实现。

Dense 加载或完整用例出现 OOM 时，任务记录 `resource_blocked`，保留实际设备、阶段、错误和已花费时间，该 case 不继续稀疏 arms。不得为了通过门槛暗中量化、切换 dtype、减少帧数、缩小分辨率、改变采样步数、换后端或换用例。显式选择 `block_offload` 时，须由 CLI 验证真实可用 API，并让所有 arms 使用同一 placement；不能把它的时间与 `author` placement 混成一个方法增益。

每个矩阵 task 在同一分配中顺序完成 Dense 和两个稀疏 arm，默认 `H3_TIME=12:00:00` 为整项任务请求 12 小时窗口。此值须在当前分区和 QOS 允许的时限内；它不是性能测量或完成时长保证。首次完整 case 运行后，按三个 arm 的实际总时长、模型加载与卸载开销和余量校正后续请求；`block_offload` 应单独计时。

## 4. 操作顺序

在学校 FFNDS checkout 根目录执行。先把 `cluster/env.example` 复制到**公开仓库外**，填入实际 `H3_UPSTREAM_DIR` 和新的 `H3_OUTPUT_DIR`。环境文件不会被打印；缓存目录也位于仓库外。

首次准备依赖时，调用外部作者原安装函数。先明确覆盖 `H3_PYTHON`，避免落回作者机器的解释器默认路径；这个函数用 `--target` 写入该私有 checkout 的 `.pydeps`，不修改共享 `hif4` 环境。已具备可用依赖时不重复安装。

```bash
export H3_REPO_DIR="$PWD"
source /absolute/external/h3.env
(
  export H3_PYTHON
  source "$H3_UPSTREAM_DIR/scripts/env.sh"
  h3_install_deps
)
```

作者安装函数固定了 Diffusers 源提交，但没有把 Transformers 等所有依赖版本一起锁定；不能据此假定学校 `hif4` 已满足 H3。包装器按 `FFNDS → upstream/.pydeps → upstream → 原 PYTHONPATH` 的顺序加载。一次 bootstrap 会实际导入 `h3attn.generate`、H3 Transformer/两类 VAE/reference 类与 Qwen3-VL 条件编码依赖，并记录包版本和失败模块；不加载权重。缺依赖时按具体错误补到外部 `.pydeps` 并记录版本，不在共享环境中盲目升级。

机制版先冻结作者原 demo，进行完整三臂检查。扩大版使用新的输出根目录和 `coverage_compare.json`，省去 `--only demo` 以枚举完整原 case 集。两者的依赖检查相同：

```bash
export H3_CASE_LIST="$H3_OUTPUT_DIR/cases.txt"
"$H3_PYTHON" -B -m tools.h3_author_compare.cli cases \
  --upstream-dir "$H3_UPSTREAM_DIR" --only demo --output-case-list "$H3_CASE_LIST"
bash tools/h3_author_compare/cluster/bootstrap.sh /absolute/external/h3.env
```

使用 CLI 生成外部任务矩阵。以下变量由已经填写的外部环境文件提供，`H3_REPO_DIR` 是实际 checkout 根目录：

```bash
export H3_REPO_DIR="$PWD"
source /absolute/external/h3.env
H3_TASKS_FILE="$H3_OUTPUT_DIR/tasks.jsonl"  # 为本次矩阵选择新的外部文件
"$H3_PYTHON" -B -m tools.h3_author_compare.cli matrix \
  --upstream-dir "$H3_UPSTREAM_DIR" --case-list "$H3_CASE_LIST" \
  --output "$H3_OUTPUT_DIR" --config "$H3_CONFIG" \
  --model-path "$H3_MODEL_PATH" --placement "$H3_PLACEMENT" \
  --tasks-file "$H3_TASKS_FILE" --seeds "$H3_SEED"
```

核对 `matrix` 实际打印的 JSONL 路径与任务数后，使用同一个文件：

```bash
bash tools/h3_author_compare/cluster/submit.sh /absolute/external/h3.env \
  --tasks-file "$H3_TASKS_FILE" --dry-run
bash tools/h3_author_compare/cluster/submit.sh /absolute/external/h3.env \
  --tasks-file "$H3_TASKS_FILE"
```

每个数组任务是一个 case/seed，内部依次启动新的模型子进程。`dense` 始终先运行，随后两个稀疏 arms 的顺序按任务交错；因此同一组比较占用同一张实际分配的 GPU。`H3_MAX_CONCURRENT` 控制同时运行的 case 数，不把一个 case 的不同 arms 拆成并发数组任务。

单个诊断用例也可以显式提交：

```bash
bash tools/h3_author_compare/cluster/submit.sh /absolute/external/h3.env \
  --case CASE_NAME --arm dense --dry-run
```

提交器冻结环境文件及外部 case-list/task-JSONL 的 SHA；等待队列期间若文件被改动，作业会停止，不悄悄采用新输入。任务中的原作者文件身份、case 身份、模型及 recipe 继续由 CLI 记录与检查。所有调度、环境和模型收据留在外部输出目录。

任务结束或查询中途进度时，按完整计划矩阵汇总；该命令保留 pending、failed 和零交换 case，不只统计成功样本：

```bash
"$H3_PYTHON" -B -m tools.h3_author_compare.cli summarize \
  --tasks-file "$H3_TASKS_FILE" --output "$H3_OUTPUT_DIR/summary"
```

## 5. 四个可被推翻的假设

以下是要用收据检验的假设，不是预先写定的结果。原作者 arm、模型身份和预算在比较之前固定。

| 假设 | 固定量与检验对象 | 有区分力的观测与否定条件 |
|---|---|---|
| **H1：固定读者分支使真实下一层 Q 可复用** | 当前实现的 P 为作者音频/短段保护行；候选只改变不相交 actor 行的合法支持，完整多头与原逐行后处理保持同一分支 | M5/full-mask shadow 的 P 状态最大差必须为 0，最终整块复核的 P 必须逐值相同。原逐行 Q 投影由此保持；真实小块绑定另检非连续原位置的投影。检查失败则停止该窗口，不再把 Q_P 当成固定量 |
| **H2：训练读者上的改进能迁移到留出读者** | P_train / P_heldout 按模态分层且互不相交；候选集、实际预算与 teacher 来源相同；只能用 P_train 选动作 | 选择后再看 P_heldout 的下一层原函数输出误差，与未改动 M5 比较。仅训练误差下降而留出误差持平/上升，不支持可迁移的函数收益；不得据留出结果回头调同一批选择 |
| **H3：warmup 的选择在后续自由轨迹仍有用** | 当前 recipe 在零起始 step 5（第 6 次调用）记录，随后使用冻结选择；后续模型状态按各自 arm 自由演化，不强制回到 Dense 入口 | 主要检验是同一 case/seed 的后续完整轨迹与最终音视频输出。warmup 局部改进若没有延续到最终对照，须保留这一失败；若另作后期 teacher 切口诊断，其额外计算单列，不能混作免费在线信息 |
| **H4：有限候选评估的覆盖与成本可解释整体效果** | 保持原模态保护与成对删/补的预算，记录实际 actor 层/头/行、候选数、采纳与零交换；所有候选计算计入开销 | 报告被触及的 eligible (layer, step, head, query) 比例、校准/后继函数评估时间及实际请求时间。极低覆盖下全片差异小不能推出所有机制无效；局部收益若被候选成本抵消，也不能称为加速 |

当前固定窗口只覆盖 recipe 指定的少量层、头和 actor 块。扩大覆盖、改读者数或改候选数会改变研究问题与计算预算，应另存 recipe 和结果，不覆盖本轮作者优先对照。

### 两个预先确定的运行范围

`author_first.json` 是单个完整原 case 的机制入口：1 个窗口、2 个 actor 块、1 个当前 head、每坐标 2 个候选，三臂共 3 次生成。完成真实 H3 的预算/保护检查后，若有通过整块复核的交换且留出读者显示可迁移信号，再用 `coverage_compare.json` 比较完整原 case 集：3 个窗口、每窗 16 块、8 个分散 heads、每坐标 4 候选。作者当前 checkout 有 7 个 case 时，后者为 7 个 case/seed 配对、21 次完整生成；其中六种已有作者 dense/M5 端到端归档，原第七种多参考 case 是新增端到端压力验证。若实际枚举数不同，以冻结矩阵为准并查明来源。

扩大版不进入参数扫描：先固定这一组覆盖量，记录实际合法坐标数与校准成本。若机制版无交换，应按 `selection_status` 区分无合法候选、无训练改善和整块复核回退；若有训练改善但留出一致恶化，先修正读者/目标构造，再启动完整成片矩阵。原作者仍是两阶段的唯一稀疏对手。

## 6. 比较验收

| 层次 | 具体检查 | 失败后的解释 |
|---|---|---|
| 原实现身份 | 作者提交/源码哈希、原参数和调用路径、case 与媒体身份、model revision、BF16、后端、placement | 身份不同则不是该作者配置的复现 |
| 几何与数学 | 原 token 身份、逻辑位置、声道、Q/K/V 对应及 query 输出逆重排一致；不删除受保护边；等价控制与有限扰动记录分开 | 先定位布局或算子改动，再解释稀疏质量 |
| 资源 | 原完整 Dense case 成功；真实每卡显存与峰值；OOM 不触发配置回退 | `resource_blocked`，不是方法质量分数 |
| 作者对照 | 同 case/seed 与原配置分别运行 Dense 和作者 M5 | 区分作者本身的误差与移植差异 |
| 候选比较 | 完全相同输入、合法预算与计时边界；记录有效保留量、路由/观测/拟合开销 | 局部误差改善不能直接推出整片更快或更好 |
| 端到端 | 完整媒体、预测/输出差异、音画同步与主体运动检查；记录冷启动、暖机和正式窗口 | 缺测保留缺测，不写零，不择优保留重试 |

每个 case/seed 是配对单位。模型加载、编译、缓存、路由和额外观测成本分开记录；正式加速结论要求同卡配对与重复计时。当前执行器给出作者 mask 的质量与预算对照，`request_seconds` 用于核算实际运行成本，不能充当已验证的原生块稀疏内核加速。保留密度相同也不等于实际计算量相同。

实际 receipt 将 request 与 serialization 分开；作者历史 wall time 包含两者，比较时需对齐边界。正式同机计时应使用同一 allocation/设备身份的完整三臂重跑；现有 contract 只绑定 GPU 名称，尚未自动强制这项计时约束。四个 Diffusers 文件绑定是接口检查，完整软件与权重内容身份仍按环境对齐文档补齐。

原完整媒体和音频留给后续复核，指标与人工观察分别报告。本分支中的 CPU 检查和脚本 dry-run 只证明相应接口与控制流，不构成模型、GPU 或生成质量证据。
