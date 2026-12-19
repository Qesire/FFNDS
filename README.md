# FFNDS · 四步视频生成中的跨步计算复用

**H3 V1.1 详细实施：** [计算图、接口与关键节点](tools/h3_author_compare/STRUCTURAL_IMPLEMENTATION_V1.md) · [记录契约](research/h3_author_compare/STRUCTURAL_V1_TRACE_CONTRACT.json)。保持完整方法优先，实际运行后定位。

**H3 V1.1 启动修订：** [完整流程](tools/h3_author_compare/STRUCTURAL_PIPELINE_V1.md) · [风险核查](tools/h3_author_compare/STRUCTURAL_V1_AUDIT.md)。扩大支持构造范围，固定流式内存、定价和时效性合同；生产默认未变。

**独立 H3 当前完整方法：** [结构化稀疏支持合成 V1：完整方法与计算图节点](tools/h3_author_compare/STRUCTURAL_PIPELINE_V1.md) · [方法快照](research/h3_author_compare/STRUCTURAL_V1_SPEC.json)。先实现有向支持生成、跨层对偶定价与实际CSR的完整生成链路，再按运行记录定位质量与成本。生产默认不变。

**独立 H3 当前方法探索：** [数学发现与稀疏支持构造](tools/h3_author_compare/STRUCTURAL_METHODS.md)。主线为保护查询不变量驱动的跨层有限动作求解（P1），先构造真实可执行的多预算支持，再比较联合与独立成本前沿；有限动作 RMS/FFN 投影摊销（P2）保留为第二研究方向。下列 H3 记录为历史实测与机制诊断，生产默认不变。

[H3 第二次读回与删块选择](evidence/H3_DELAY.md)　固定八窗 16 个等预算候选，恢复查询与自由多算一层都只在一窗改选。较第一次读回，终端音频误差合计下降 2.72%，视频下降 0.19%。完整受控重算每窗额外耗时中位数为 3.02 秒。仅作离线诊断。[计算图](tools/h3_author_compare/DELAY.md) · [汇总](research/h3_author_compare/DELAY_RESULTS.json)

[H3 保护查询与路径干预](evidence/H3_CHAIN.md)　八窗同删量下，联合读回较 mass 的音画等权损失合计下降 11.51%，与独立组相加选到相同动作。单独改变非目标行仍可影响终端视频。给定基础掩码和 Q/K，单排序计划从 CPU 物化改为设备侧构造后，中位耗时从 81.88 ms 降至 21.50 ms。仅测单层，默认生成不变。[方法](tools/h3_author_compare/CHAIN.md) · [分组数据](research/h3_author_compare/CHAIN_RESULTS.json)

[H3 六窗终端响应实验](evidence/H3_TERMINAL.md)　冻结 M5 后缀下，向量读者核的等预算修复首选在 0/6 窗同时改善音画。相同删量下，较 mass 的等权损失合计下降 1.84%，视频损失增加 12.38%。下一层全位置对照的两项损失分别下降 12.62% 和 8.68%。假定复用 22 次仍未收回菜单构造成本。保留原路由。见[方法](tools/h3_author_compare/TERMINAL.md)和[分组数值](research/h3_author_compare/TERMINAL_RESULTS.json)。

[H3 的读者与真实模型后缀](evidence/H3_OBSERVABILITY.md)　四窗共检验 1,024 个等成本组合，并把 45 个非零候选送过真实后缀。12 个候选同时改善下一层音画状态，其中 3 个保留了两种 velocity 的改善。固定背景优先降低了增量校准成本，成组删块的最低测试档仍使两种角色的后缀误差上升。[复现方法](tools/h3_author_compare/OBSERVABILITY.md)说明归约顺序、教师和计算口径。生产配置不变。

此独立 H3 研究分支新增：[与原作者 M5 配对的单流多模态稀疏注意力实验](tools/h3_author_compare/README.md)。该入口通过外部授权 checkout 复用作者代码和配置，验证模态保护下的功能评分。H3 完整结果由集群实验产生；下述 Wan 记录沿用当前主线。

12 月 18 日复核中，[部署一致的按需求解](tools/h3_author_compare/DEPLOYED_SEARCH.md)在四个冻结窗口实际评分 352 个组合，四次命中原部署菜单最优。回到 M5 后，等预算和净删块两种策略各有一次写入，但均未同时通过独立音画审计。见 [A100 数值、成本与读者覆盖](evidence/H3_DEPLOYED_SEARCH.md)。

[前版联合求解与共享投影](tools/h3_author_compare/PROTECTED_JOINT.md) 的在线候选表四次都选中了其他动作。[前版 A100 记录](evidence/H3_PROTECTED_JOINT.md)保留当时的完整生成与计时边界。

12 月 17 日新增：[专用 Triton kernel 与性能基线](tools/h3_author_compare/KERNEL_BASELINE.md)。已接入原始 token 索引、CSR 跳块、在线 softmax、路由缓存和外部作者 kernel 对照；CPU/解释器验证与 A100 离线编译见 [本轮验证记录](research/h3_author_compare/KERNEL_VALIDATION.json)。GPU 数值、速度和完整 H3 成片由独立集群作业记录。

12 月 16 日补充：[作者环境与 A100 接近方案](tools/h3_author_compare/AUTHOR_ENVIRONMENT_ALIGNMENT.md)、[Wan Distill FFN 的迁移推导](tools/h3_author_compare/WAN_DISTILL_FFN_TRANSFER.md)。后者从现有求解器推导门后输出度量、16 维有限候选与 INT8 历史误差算子，附合成数学验证；尚未修改 Wan 生产数值路径或产生新 GPU 结果。

FFNDS 研究怎样减少 Wan 四步蒸馏模型的重复计算，同时保住主体动作、轮廓和纹理。主线只保留 **BF16 `wide8192`** 和 **`J11`**。前者把近似范围限制在 FFN，适合单独检验 FFN 的影响。后者同时恢复 FFN 和自注意力，在更大样本的同卡计时中验证了整片提速。

| Wan2.2 图生视频 | 改了什么 | 各自与原生四步的整片配对 | 代码与复现 |
|---|---|---|---|
| **wide8192** | 保存逐位置 BF16 锚点，以当前 64 个探针校正 FFN。注意力保持原生 | 3 个开发来源、6 对均加快，41.532 → 39.440 秒，下降 **5.04%** | [运行说明](tools/ffnds_fourstep/README.md) · [入口](tools/ffnds_fourstep/generate.py) |
| **J11** | 在 FFN 恢复上加入高、低噪自注意力恢复，压缩 FFN 输入历史和低噪注意力历史 | 12 个来源、每源 3 轮，38.977 → 33.191 秒，下降 **14.84%** | [运行说明](tools/j11/README.md) · [入口](tools/j11/run.py) |

两批都用单张 A100、832×464、81 帧、seed 42，计时来源和预热安排不同，不能用两行秒数直接计算方法间加速比。J11 相对 BF16 联合对照 M00 每片多用 0.346 秒，单源独立测试中少占 11.77 GiB 已分配显存。相对原生四步，J11 的七项画质评估有五项达到预设非劣标准，美学和成像尚未确认。

## 计算图与实验注释

[沿 28 个节点查看实验](docs/method/COMPUTATION_GRAPH.md)　·　[四步时序](docs/method/COMPUTATION_GRAPH.md#schedule)　·　[FFN 恢复](docs/method/COMPUTATION_GRAPH.md#ffn)　·　[自注意力](docs/method/COMPUTATION_GRAPH.md#attention)　·　[联合对照](docs/method/COMPUTATION_GRAPH.md#evidence)

[![同一专家先建锚再恢复，右侧为单层自注意力、交叉注意力与 FFN 的计算顺序](docs/method/schedule.svg)](docs/method/COMPUTATION_GRAPH.md)

在固定输入上，FFN 最大的一段局部误差下降来自补回未选通道的线性响应。低噪注意力的真值替换实验则把主要疑点指向选区外的值向量贡献。两种近似串联后，上游会改变下游的输入。图 04 用同源成片拆开两项近似和缓存压缩的影响。

## 从实验到方法

- [实验回顾与取舍](EXPERIMENTS.md)解释为什么保留逐位置锚点、怎样从单模块走到联合恢复，以及后续运动复核暴露的限制。
- [方法与计算顺序](METHOD.md)给出两条路线的共用算子、四步时序、探针拟合和缓存精度。
- [证据与复算](evidence/README.md)区分正式计时、显存、成片质量和探索性复核。Wan2.1 文生视频的[重校记录](tools/j11/README.md#wan21-文生视频迁移)归在 J11 下。

## 本地检查

在仓库根目录使用 Python 3.11 运行。基础检查只需标准库，安装 PyTorch 后会再检查 C128 量化读回和 FFN 锚点兼容性。

```sh
python -B -m unittest discover -s tests -v
python -B tools/j11/run.py --check
```

生成视频另需原 LightX2V 环境、模型与蒸馏权重、校准资产和图文输入。这里的性能数字来自已封存实验。当前目录只维护两条方法、证据摘要和测试。[清理前的完整主分支](https://github.com/Qesire/FFNDS/tree/edc58e8ae0faec743c50aeaa208527e3dfc95d9f)和[联合方法研究快照](https://github.com/Qesire/FFNDS/tree/285585b5353099bb2ea3c1ce46725c523660f3d3)保留原始目录，历史提交可按路径查阅。

