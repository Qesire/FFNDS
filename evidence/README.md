# 两次四步成片实验的证据

[H3 Structural-P1 V1.1 部署记录](../tools/h3_author_compare/STRUCTURAL_RUNTIME_V1_1.md)与[程序指纹](../research/h3_author_compare/STRUCTURAL_V1_RUNTIME.json)记录了程序包和生效配置。2026-12-20 核对时尚未运行完新的请求。历史 M5、Dense 只提供已有参照。本轮质量须看两臂评测回填后的 N10，历史 M5 缺同卡分槽计时。

独立 H3 的当前数学发现、实验边界与后续支持构造路线见 [STRUCTURAL_METHODS.md](../tools/h3_author_compare/STRUCTURAL_METHODS.md)。以下记录保留原实验口径。

[H3 第二次读回实验](H3_DELAY.md)在同一批候选上比较恢复查询和自由演化，报告终端音画误差、可选动作和额外计算时间。

独立 H3 研究的[八窗保护查询与真实后缀干预](H3_CHAIN.md)单独报告层内构造耗时及终端误差。下列 Wan 成片实验使用不同模型和口径。

两次实验都使用 Wan2.2 I2V 四步模型。各自的原生对照、来源与重复次数不同。下面的时间覆盖预热后的完整生成请求，包括 VAE 解码和视频保存。两组结果只能在各自批次内比较。

| 实验 | 计时设计 | 原生均时 | 候选均时 | 相对原生耗时下降 |
|---|---|---:|---:|---:|
| [BF16 wide8192](wide8192.json) | 3 个开发来源，各 2 轮，第二轮交换先后顺序 | 41.532 秒 | 39.440 秒 | 5.04% |
| [J11](j11.json) | 12 个来源，各 3 轮，含 M00 共 108 次正式请求，另计 62 次预热 | 38.977 秒 | 33.191 秒 | 14.84% |

## wide8192 的时间花在哪里

六对全部加快，每对整片节省时间的中位数为 1.437 秒。按来源等权，FFN 含门控和残差的均时从 5.906 秒降至 4.879 秒。锚点步增加 0.053 秒，命中步节省 1.081 秒。FFN 计时包含在去噪计时中，去噪计时又包含在整片计时中。两臂分别复现了各自的冻结参考，这一检查不能说明两臂的画面一致。

[计时原表](https://github.com/Qesire/FFNDS/blob/edc58e8ae0faec743c50aeaa208527e3dfc95d9f/reports/20261122/fourstep-wide8192-185220/timing.json) · [设备、顺序与计时边界](https://github.com/Qesire/FFNDS/blob/edc58e8ae0faec743c50aeaa208527e3dfc95d9f/reports/20261122/fourstep-wide8192-185220/README.md)

## J11 的速度、显存和画质

D4 是四步原生对照，M00 是 BF16 联合对照。先对每个来源的三轮时间取算术平均，再对各来源的对照与候选时间比取几何平均。J11 相对 D4 的速度比为 1.1743×，95% 区间为 [1.1713, 1.1769]。表中的耗时降幅按 1 减去速度比的倒数计算。M00 均时为 32.846 秒，J11 每片多用 0.346 秒。在单个来源的独立进程测试中，M00 和 J11 的峰值已分配显存分别为 64.20 和 52.43 GiB，相差 11.77 GiB。D4 为 9.44 GiB。

质量评估覆盖 50 个来源、三组共 150 条视频。每项 VBench 分数按来源分层配对重采样 10,000 次，分别计算双侧 95% 百分位区间。J11 减对照的区间下界超过 −0.5 个百分点时，该项通过非劣检验。相对 M00 七项通过，换成 D4 后五项通过。美学差 −0.282 个百分点，区间 [−0.740, +0.146]。成像差 −1.071 个百分点，区间 [−2.010, −0.311]。两项区间均跨过非劣界限。原报告登记的 48 组盲评尚无人工评分。

[结果原表](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/research/20261130/partial_int8_joint/school_execution/MAIN_COMPARISON_RESULTS.json) · [主对照报告](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/research/20261130/partial_int8_joint/school_execution/MAIN_COMPARISON_RESULTS.md) · [统计规则](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/research/20261130/partial_int8_joint/runtime/source/summarize_medium_eval.py)

## 离线核对

在仓库根目录运行 `python -B tests/test_evidence.py`。仅需 Python 3.9 以上版本的标准库。默认从两份摘要重算耗时降幅、显存差和七项判定。摘要保留原始浮点值，质量分差和区间用 0 至 1 的分数单位表示，换算为百分点需乘 100。

两份摘要的 `source` 字段给出原表的固定提交、路径和原始字节的 SHA-256。若本机已有同时包含这两个提交的 Git 仓库，把环境变量 `FFNDS_HISTORY` 设为该仓库目录，再执行同一命令。新增检查会读取原始 Git 对象，验证摘要的全部摘录字段，从六组配对重算 wide8192 时间，并从逐源均时重算 J11 速度比。检查不会生成视频或重新估计置信区间。

## 后续运动复核

[运动摘要](motion.json)保留了 12 月同源成片复核中两条路线、仅近似注意力与 BF16 联合对照 M00 相对原生 D4 的统计及私有原表的 SHA-256。拥有实验归档时，在仓库根目录运行 `python -B evidence/motion.py "$OUTPUTS/v2/compact22/all_cells.csv"`，可核对五组的来源配对，复算均值、四项交集、方向计数和[图 04](../docs/method/COMPUTATION_GRAPH.md#evidence)的成像与美学交互均值。原表中的 `centered` 对应 M00。区间取自[补充对照与归档索引](DIAGNOSTICS.md)，此脚本不重采样。这里输入的是逐片指标，程序不重新估计光流。工程线与正式非劣检验的区别见[实验回顾](../EXPERIMENTS.md)。

## 独立 H3 kernel 基线

12 月 17 日的 [KERNEL_VALIDATION.json](../research/h3_author_compare/KERNEL_VALIDATION.json) 保存本轮 CPU 测试、Triton FP16 interpreter、A100 SM80 离线编译与 CUDA 不可用的显式收据。入口及计时边界见 [KERNEL_BASELINE.md](../tools/h3_author_compare/KERNEL_BASELINE.md)。该记录属于独立 H3 分支；GPU 耗时、BF16 设备执行及完整成片由集群作业验收。

## 独立 H3 保护查询实验

[终端响应和等预算删块](H3_TERMINAL.md)在原四窗和两个新种子窗口上分别评估修复与保持。比较有符号响应、精确读者交互、稠密后缀伴随和冻结 M5 真实稀疏后缀。[六窗分组统计](../research/h3_author_compare/TERMINAL_RESULTS.json)分别列出角色误差、首选遗憾、超限次数及 A100 时间。

[教师、读者与真实后缀](H3_OBSERVABILITY.md)在同入口检验响应选点、归约顺序与成组支持调整。[五组配对重放的汇总](../research/h3_author_compare/OBSERVABILITY_RESULTS.json)分别报告隐藏状态、原始 velocity 与增量计时。

[部署一致的按需求值](H3_DEPLOYED_SEARCH.md)复核同一批四份快照，覆盖注意力与尾部拆分、真实 GPU 访问、相同批量的原生 FFN 和 M5 替代校准。[汇总数值](../research/h3_author_compare/DEPLOYED_RESULTS.json)不含输入、私有收据或逐候选数据。

12 月 18 日的 [A100 实验摘要](H3_PROTECTED_JOINT.md) 记录两次完整生成、18 个在线窗口、四个固定窗口的部署穷举及共享投影计时。使用不同口径分别检验搜索能力、后端数值一致性、留出误差和运行成本。
