# 已有 partial INT8 FFN 的身份与组合依据

## 1. 推荐采用的确切对象

本次与低噪声 attention `C128 INT8 + decoded-P` 组合的 FFN 组件应为已有的 **`wide8192_u0_int8`**：只量化输入锚点 `u0`，完整保留 BF16 `y0` 与 BF16 `z0k`。旧证据将它明确称为 **accepted u0-only INT8**，并以它为后续压缩候选的筛选对照。这里的“部分”指锚点字段选择，覆盖高、低噪声两个专家的全部 40 层；不是只量化部分层或一个专家。源码和旧实验均可确定这一身份。[筛选定义](source/evidence.json) · [字段注册](source/anchor_variants.py) · [专用实现](source/u0_int8.py)

归档来自 `Qesire/FFNDS` 的 `main` 提交 `13ffb127e71a5d4d1519ecb0df9c7b4d03efe601`。十个输入文件均按远端 Git blob SHA、字节数和本地 SHA256 校验，明细见 [SOURCE_BINDING.json](SOURCE_BINDING.json)。其中 `u0_int8.py` 的 SHA256 为 `40c54474f33ac0f45e22395c69fd4c12c76611e598f1ac87e425c3edd3cb30a8`。

这项推荐的依据是用户所指的已有 partial 方案、已接受的归档控制和精确可复用的代码，**不表示它已经被证明是所有压缩配置中的质量或容量最优解**。当前公开 backend 的主要入口仍为 `wide8192` 和 `wide8192_all_int8_joined`；历史 u0-only 模块可直接调用 `u0_int8.make_port(scope)`，或由 `anchor_variants.make_port(scope, "wide8192_u0_int8")` 转入。不能直接假定默认 backend 支持同名 `--variant`。[backend](source/fourstep_backend.py)

## 2. 旧实验实际支持什么

生成作业 `188703` 对十个输入各生成六种配置的完整视频，评分作业为 `188786`。种子均为 42，分辨率 832 × 464，81 帧。以下逐来源复算结果见 [PARTIAL_INT8_EVIDENCE.json](PARTIAL_INT8_EVIDENCE.json)；脚本为 [recompute.py](recompute.py)。

| 配置 | INT8 字段 | 逻辑缓存 GiB | 独立进程已分配显存峰值 GiB | 对 BF16 RGB MAE | 对 BF16 帧间 MAE | 对 BF16 美学均值变化 pp |
|---|---|---:|---:|---:|---:|---:|
| `wide8192` | 无 | 30.200958 | 47.567029 | 0 | 0 | 0 |
| **`wide8192_u0_int8`** | **`u0`** | **24.279559** | **41.647571** | **3.303202** | **3.173447** | **−0.231823** |
| `wide8192_y0_int8` | `y0` | 24.279559 | 41.647571 | 3.305838 | 3.177449 | −0.297838 |
| `wide8192_u0_z0k_int8` | `u0,z0k` | 21.318859 | 38.686047 | 3.290842 | 3.157482 | −0.770718 |
| `wide8192_all_int8` | `u0,y0,z0k` | 15.397459 | 32.766448 | 3.294152 | 3.155532 | −0.175208 |

MAE 的单位是 **0–255 的解码像素码值**。帧间 MAE 比较相邻帧的有符号像素变化；二者都先逐视频计算，再对来源等权取均值。它们不是之后 D4 attention 评分中的 0–1 RGB RMSE。表中峰值来自旧 FFN 压缩视频实验，不是新 attention 联合方法的峰值。[逐源数据](source/cache-quality-by-source.csv) · [归档汇总](source/cache-quality-summary.csv)

u0-only 相对全 BF16 节省 **5.921399593 GiB** 逻辑缓存。其相对 BF16 的七项 VBench 均值变化为：成像 −0.095283 pp、美学 −0.231823 pp、运动 −0.005619 pp、主体 +0.039121 pp、背景 +0.396652 pp、图生主体 −0.072439 pp、图生背景 −0.001073 pp。这批证据提供了完整视频上的小幅分数变化，而非只有层内张量误差。[原生维度与样本数](source/vbench-by-dimension.csv)

但旧七项指标的样本数不同：成像和美学各 10 源，运动、主体、图生主体各 6 源，背景与图生背景各 4 源。旧筛选要求相对 u0-only 的两项 BF16 距离均值比分别不超过 1.10，至少 9/10 源的两项距离均不超过其 u0-only 距离的 1.50 倍，七项适用源分数均值各下降不超过 1 pp。`y0`、`u0+z0k`、all-INT8 均通过；all-INT4 的两项均值比分别为 1.6661、1.4708，只有 1/10 源满足逐源距离门限，未通过。**这个筛选以 u0-only 为对照，不能改写为相对 Dense 或 BF16 的统计非劣证明。**[筛选规则与结果](source/evidence.json)

备选的实际差别如下：

- `y0`-only 与 u0-only 同容量，当前十源均值没有显示值得换用它的明确总体优势。
- `u0+z0k` 再省 2.960699797 GiB，但美学均值比 u0-only 低 0.538895 pp。它是进一步省内存的候选，不能沿用 u0-only 的质量身份。
- all-INT8 的容量明显更低；这十源的 BF16 像素距离、平均成像和平均美学还略优于 u0-only，图生主体均值则比 u0-only 低 0.084487 pp。因此，现有数据**不支持“量化字段越少，最终视频质量必然越好”这一顺序**。后续若讨论 Pareto 优势，需要保留这个有力的已有竞争方案。

## 3. 实现边界：FFN exact-P 与 attention decoded-P 同时存在

u0-only 的存储几何为 40 个槽 × 31668 token × 5120 通道，选中预激活宽度 2560，P64 探针。两个专家顺序复用 40 个槽；每条 HHLL 轨迹有 80 次锚点和 80 次命中，不能按同时保留 80 层的槽估算容量。[槽与轨迹约束](source/u0_int8.py)

每个 token 的 `u0` 按连续 128 通道分组，使用 maxabs/127 缩放，**先将缩放因子舍入成 BF16**，再按这一缩放因子做 RNE 编码并夹到 [−127,127]；全零组缩放因子为 1。保留 64 个探针行的 BF16 `u0` sidecar。非探针的整块命中计算直接得到 FP32 `decoded_u0 = code * scale`，形成 FP32 `du = current_u - decoded_u0`，另将该差分舍入成 BF16 `dub`；不能在相减前额外把 `decoded_u0` 舍入成 BF16。

原生 W1、GELU、W2 路径、BF16 `y0/z0k`、GLS 拟合、门控与残差更新的语义均沿用冻结实现。命中时 P64 拟合读取精确历史 u0，当前 P64 的 FFN 输出由原生路径计算，最终覆写 P 行。四步读出在 FP32 临时结果上完成，随后写回 BF16 输出。专用实现强制 `(encoded, probe_reads, anchor_direct, fallback)=(80,80,80,0)`，压缩锚点不能退回无法生成合法码字的通用 BF16 fallback。[命中公式](source/fourstep_hit.py) · [锚点保护](source/fourstep_anchor.py)

组合时，**FFN 保持历史 u0 exact-P；只有低噪声 attention 的历史 C 使用 decoded-P**。后者以每 128 个 token 行为一组、每 head/channel 保存 FP32 缩放因子，与 FFN 的通道分组 BF16 缩放不同；二者不能共用一个未区分轴和 dtype 的 codec。attention 的 decoded-P 也不取消当前原生 P 输出的最终覆写。

## 4. 联合方法当前可确定的资源量

按相同冻结形状，可复算的 u0-only 字段为：INT8 u0 码字 6,485,606,400 字节，BF16 scales 101,337,600 字节，BF16 exact-P 26,214,400 字节，BF16 y0 12,971,212,800 字节，BF16 z0k 6,485,606,400 字节，共 **24.279558659 GiB**。

低噪声 attention 的 `C128 INT8 + decoded-P` 字段按 40 层、40 heads、31668 tokens、128 C 通道和 31 个 A 通道核算：C 码字 6,485,606,400 字节，FP32 token-group scales 203,161,600 字节，BF16 A31 3,141,465,600 字节，FP32 rho 202,675,200 字节，共 **9.343874454 GiB**。末尾不足 128 token 的分组也计入缩放因子。

因此两模块所列缓存合计 **33.623433113 GiB**。对应全 BF16 FFN 加低噪声 C128 BF16 的字段合计为 **45.395815372 GiB**，节省 **11.772382259 GiB（25.932748%）**。这是形状推导的字段容量，排除了权重、准备张量、工作区、当前激活及 allocator；还没有新联合方法的实测进程峰值或速度结论。[可复算账本](PARTIAL_INT8_EVIDENCE.json)

## 5. 计时和下一阶段评测不能借用的结论

旧六格式出片批次中，BF16 与 u0-only 的整片均值分别为 37.563897 s、37.962809 s；这是作业 188703 的描述性数据，不是后来的均衡正式计时，不能据此承诺 u0-only 提速。正式同卡作业 190253 比的是 **BF16 与 all-INT8 joined**：FFN 及后处理 4.831653 → 4.813986 s，但整片 37.900087 → 37.935494 s。合并写入归档可逐字节复用 all-INT8 视频质量；这些速度和峰值不属于 u0-only，更不属于新 attention 联合方法。[计时口径](source/report_README.md)

与已完成研究基线“相同完整评测”应衔接 `research/20261127/centered_medium_eval/` 的 50 源完整视频、七维 CUSTOM_PAIRED 和 12 源 × 3 轮的均衡整片计时，而非把上述十源 10/6/4 原生适用集筛选当作等价替代。新组合需要自己产生完整视频、质量与时间/峰值记录；已有分组件结果用于提出候选及设定参照，不能证明两者误差在完整 HHLL 闭环中互不影响。

本目录只复算已上传数据和形状账本，没有增加 GPU 实验、视频生成或远端提交。运行 `python research/20261130/partial_int8_joint/evidence/recompute.py` 可重做输入身份检查及数值核查。
