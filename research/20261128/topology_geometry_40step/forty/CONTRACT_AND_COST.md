# 原始 40 步：真实契约、时间状态与完整摊销

2026-11-28。采用 operator-tensor-analysis 的计算模型与资源证书：分别记载历史运行绑定、源码语义、条件算量和待测质量。本文执行了源码读取、原生时间网格重算和真实形状的精确整数／有理数预算，没有模型推理、GPU 作业或延迟测试。当前 P64 方法在四步版本的质量结果不能自动充当下面 40 步移植的质量结果。

## 1. 已经能够确定的对象

**仓库有真实的 original40 历史；当前 P64 方法移植到该模型族时，会同时改变复用长度、CFG 状态数和调度器历史。** 40 步的收益空间需要据此重新建立，而不是将四步 HHLL 图重复十遍。

| 项目 | 已有证据绑定 | 对本轮推导的含义 |
|---|---|---|
| 模型族 | Wan2.2 I2V A14B，两个不同 expert；官方结构 d=5120、m=13824、40 heads、40 layers [S4] | wide8192 是项目配置名称，不把隐藏宽度改成 8192 |
| 原始 40 步历史 | 仓库 2026-11-04 两条 CAL 的实际时间序列一致，high s0–14，low s15–39 [S1] | 15/25 分段有历史依据；新实验仍须绑定自己的运行收据 |
| 旧 40 步算法 | anchored `U_t A+C_a`，`C_a=F(U_a)-U_a A`；旧全局 anchor10 为 0,10,15,20,30 [S1–S3] | 它没有当前 selected/P64/16-mode 的整套缓存，历史速度或容量不能直接替代当前方法 |
| 当前官方默认 | steps=40，shift=5，boundary=.9，CFG=3.5；LightX2V `enable_cfg=true` [S4–S6] | 同一个 scheduler step 调用 conditional 与 unconditional 两条模型分支 |
| 当前项目几何 | 81 frames、832×464，patch grid 21×52×29，即 N=31668 [S8] | 本文全部预算用该几何；官方 LightX2V 示例默认 720×1280，不能混用 |
| 原始 scheduler | 项目存档的 `WanScheduler` 是 order=2 UniPC，保存 model_outputs、last_sample、order、timestep_list [S9] | 状态闭包包含积分器历史；四步 distill scheduler 的无历史表达不适用 |
| 权重／CAL | 历史 original40 build provenance 记录独立 original weight manifest SHA256 `df3e1fe3654b6d5af48d1193f7d88e99d4224e7dbc7a6ed70b47afa87323abba` | 当前 D4 的 CAL、A0、路由、误差结论不会因 `infer_steps=40` 自动适配原始权重 |

源码版本：FFNDS `5765907e020e2c2ac26026710b9288618e6e2919`；Wan2.2 `1ea34ff48f87168174e12956e200b1d908b1c5ff`；LightX2V `38d37b17e194f270a10b911c7bb403b644576ead`。文件 SHA256 见 `SOURCE_IDENTITIES.json`。

这里给出的**原始40契约**是已有原始模型历史与当前官方配置的交集。若用户接下来所谓“40 步”采用另一 checkpoint、CFG、shift 或 solver，必须替换这些输入再算。官方 Wan 的函数说明还对 480p 推荐 shift=3；本文 shift=5 来自仓库真实 original40 记录，不把分辨率名称当作该参数的证明。

### 1.1 图像条件和模型类需要精确区分

官方 A14B 通过图像 mask 与 VAE 条件拼接的 `y` 输入两个 CFG 分支。项目 `WanScheduler._uses_conditioned_latent_prefix()` 只在特定任务、且 `model_cls` 属于 `wan2.2` 或 `wan2.2_matrix_game3` 时返回 true；MoE A14B 通常使用 `wan2.2_moe`，不在该集合内。因此 A14B 的图像条件输入，不能直接改写成“每步覆盖已知 latent 前缀”。应以实际 model_cls、条件张量和 scheduler 谓词绑定这一条边。[S5,S7,S9]

官方 Wan 代码把 guide_scale tuple 解释为 low/high；当前 LightX2V runner 选择 high 用下标 0、low 用下标 1。两值都为 3.5 时结果一致；若以后分 expert 调 guidance，应按实际 runner 定义记录，而不是只写一个无序列表。[S5,S7]

## 2. 真实时间图：40 个积分步、80 条模型分支调用

时间网格由下面的 native 规则重算，结果与历史 CAL 的 40 个整数 timesteps 完全一致：

\[
q_s=\operatorname{FP32}(0.999)(1-s/40),\quad
\sigma_s=\frac{5q_s}{1+4q_s},\quad
\tau_s=\operatorname{trunc}(1000\sigma_s),\quad \sigma_{40}=0.
\]

```text
999 994 989 983 978 972 965 959 952 944
937 929 920 911 902 892 882 870 859 846
833 818 803 786 768 749 728 706 681 654
624 591 555 514 468 416 356 288 208 113
```

整数 timesteps 的生成位于 float32 sigma 数组转换之前，脚本保留该次序。模型选择按 `tau>=900`，故第 15 步切换 low。只有 scheduler steps 数是 40；CFG 双分支共有 80 次 denoiser branch evaluations，每种模块的 40 层调用共 3200 次。

```mermaid
flowchart TD
    Z["当前 latent 与 UniPC 历史"] --> C["conditional：当前 expert，40 层"]
    Z --> U["unconditional：当前 expert，40 层"]
    MC["conditional 缓存"] --> C
    MU["unconditional 缓存"] --> U
    C --> G["按 guidance 合成 noise"]
    U --> G
    G --> I["UniPC corrector 与 predictor"]
    Z --> I
    I --> NEXT["下一 latent 与更新的历史"]
```

以模型 flow/noise 输出 \(v_s^c,v_s^u\) 表示两分支，有

\[
v_s^g=(1-w_s)v_s^u+w_sv_s^c,
\qquad x_{0,s}=z_s-\sigma_s v_s^g.
\]

native UniPC 使用转换后的历史 model_outputs、上次 sample、阶数和时间网格来更新。因此完整的执行状态应写成

\[
\mathcal Z_s=(z_s,\mathcal H_s,\mathcal M_s^c,\mathcal M_s^u,
e_s,\text{权重/CAL/条件身份}),
\quad
(z_{s+1},\mathcal H_{s+1})=\Psi_s(z_s,\mathcal H_s,v_s^g).
\]

其中 \(\mathcal H_s\) 是 UniPC 的原生历史；模块刷新只替换相应分支的 \(\mathcal M\)。expert 切换使旧 expert 的模块 cache 失效，但原生积分器没有因此自动清空历史。用新 native anchor 对齐当前候选轨迹，不会撤销此前 latent 和积分器历史中的差异。

等序号间隔也不是等物理位移：\(d\sigma/dq=5/(1+4q)^2\)。历史全局窗口 0–9 的整数时间跨度 55，而 30–39 的跨度 511，约 9.29 倍。这支持用实际 \(\Delta\sigma\)、有限的 log-SNR 区间或输入弧长给缓存年龄标定。仅把“最多 9 个 hit”作为稳定性坐标，不能解释后期是否仍覆盖相同状态范围。末端 \(\sigma=0\) 的 log-SNR 发散，不能不加处理地纳入线性拟合。

## 3. 跨步复用改变了因子化的实际盈亏点

当前 FFN 的 anchor 历史为 \(Y_a,U_a,z_{a,K}\)，selected 宽度 k=2560、模式数 g=16。若 \(A_0\approx L_rR_r\)，并保持原恢复器的定义，可保存

\[
Y_a,\ z_{a,K},\ U_aL_r,\ U_aJ,
\]

在 hit 计算 \((U_tL_r-U_aL_r)R_r\)。这是既有因子化构造 [S10] 的长复用版本；新增的是按照实际 40 步时间拓扑把建锚摊销完整计入。

一个 anchor 后有 K 个 hit，原 A0 路径是 \(2KNd^2\) FLOPs。因子化的全周期，包括 anchor 的两个窄投影，是

\[
C_r=2Nd\{(2K+1)r+g\}.
\]

因此严格算量收益条件为

\[
\boxed{r<\frac{Kd-g}{2K+1}.}
\]

K=1、3、7、9 时右侧分别为 1701.33、2192.00、2388.27、2424.42。长复用放宽了成本允许的秩，极限趋于 d/2=2560；它没有证明任何一个秩在原始 40 步输入分布上保持质量。

### 3.1 原生 anchor 与需要建缓存的 anchor 是两个计数

对专家段长度 15 和 25，在每段从零开始按窗口 W 刷新。有些末端窗口只有一个 native step，没有同 expert 的未来 hit。这个 native step 仍须执行，但**没有未来读者的 route、selected anchor 扫描和低维 cache 编码可以省去**。

令 A 为 native anchor 数，H 为 hit 数，\(A_{\rm live}\) 为有未来读者的 cache builds，完整调度的因子化盈亏点为

\[
\boxed{r<\frac{Hd-A_{\rm live}g}{A_{\rm live}+2H}.}
\]

| 每 expert 的 W | native A | hits H | live cache builds | anchor / hit 模块调用，含 2 CFG×40 层 | factor r 严格上界，含建锚 |
|---:|---:|---:|---:|---:|---:|
| 2 | 21 | 19 | 19 | 1680 / 1520 | 1701.33 |
| 4 | 11 | 29 | 10 | 880 / 2320 | 2181.18 |
| 8 | 6 | 34 | 5 | 480 / 2720 | 2383.56 |
| 10 | 5 | 35 | 5 | 400 / 2800 | 2388.27 |
| 20 | 3 | 37 | 3 | 240 / 2960 | 2459.64 |
| 每 expert 一次 | 2 | 38 | 2 | 160 / 3040 | 2493.95 |

W10 在本表是 expert-local anchors 0,10,15,25,35；历史 global anchor10 是 0,10,15,20,30。两者 A/H 相同，缓存年龄与误差轨迹不同。计算预算可以相同，质量证据不能互换。

一个具体肯定判断是：**rank2048 在四步 K=1 的 A0 完整周期里不省矩阵乘法，而在上述 W4/W8/W10 的预算里已经存在正的算术空间**。例如 W8 的 rank2048 A0 路径全周期成本是原路径的 85.93%，含建锚。能否选该秩，要看原始 40 步的恢复后作用误差，不能只看 A0 的权重谱。

## 4. selected attention、全键 P64 与 cache build 的主算量

单层单分支的原生 self-attention 核心 \(QK+AV\) 为 \(4N^2d\)，selected 核心为 \(4Nnd\)，P64 原生全键教师为 \(4PNd\)。这里 n 是每 query 实际 selected keys 数，既有配置范围为 3892–3968；P/N≈0.2021%。P64 教师减少 query 行，不减少每条教师 query 的全键依赖。

若保留现有 high/low 结构，high anchor 原生；low anchor 另做 selected 扫描以建立余项历史；每个 hit 做 selected 与 P64 教师。那么 attention 核心对全原生 40 步的比例为

\[
R_A=\frac A{40}+\frac{H+A_{L,\rm live}}{40}\frac nN
+\frac H{40}\frac PN.
\]

若 native low anchor 的全键扫描同时给出 selected/complement 状态，理想的共享扫描可再去掉 \(A_{L,\rm live}\) 那一项；其额外归约、内核占用与舍入变化须另计。

FFN 保留 A0、selected W1/W2 与 P64 原生教师这三项时，每个 hit 对原生 W1/W2 的比例为

\[
r_F=\frac d{2m}+\frac km+\frac PN=0.37239134\ldots,
\quad R_F=\frac A{40}+\frac H{40}r_F.
\]

表中同时保留所有步的 self-QKV/O 和 cross-attention GEMM，cross keys 采用现有账本 C=512；**这些是所列矩阵乘法的比例**。route、features、moments、GLS／kernel 读出、缓存交通、激活、norm、embedding、VAE、文本编码和 offload 未完整计入，因此不把倒数命名为实际加速倍数。

| W | attention 核心剩余，n=3968 | FFN 三项主 GEMM 剩余 | 全部所列主 GEMM 剩余 |
|---:|---:|---:|---:|
| 2 | 62.307% | 70.189% | 73.867% |
| 4 | 38.610% | 54.498% | 58.125% |
| 8 | 26.762% | 46.653% | 50.253% |
| 10 | 24.580% | 45.084% | 48.776% |
| 20 | 19.904% | 41.946% | 45.660% |
| 每 expert 一次 | 17.409% | 40.377% | 44.021% |

这说明 40 步窗口变长后，native anchors 的占比下降，原来未被替代的 QKV/O、cross 和 selected 稳态工作逐渐支配预算。到每 expert 一次刷新时仍保留约 44.0% 的所列主 GEMM，是该**指定构造**的成本结构，不是任意方法的理论极限，也没有证明其质量允许 38 次 hit。

## 5. CFG 让缓存成为 40 步设计的主要约束

当前 single-branch FFN 状态按 BF16 的 \((U_a,Y_a,z_{a,K})\) 记载：

\[
C_F=2LN(2d+k)=30.200958\ \mathrm{GiB}.
\]

当前 low-attention 主要状态包括 BF16 的余项与 31 列投影，以及 FP32 的 mass 标量：

\[
C_A=2LNd+2LNH\cdot31+4LNH
=15.194857\ \mathrm{GiB}.
\]

对当前同一个 expert，两条 CFG 分支都要在后续步读取自己的历史。独立保留这套状态时 low 阶段主体为

\[
\boxed{2(C_F+C_A)=90.791631\ \mathrm{GiB}.}
\]

它已超过 80 GiB，尚未包括权重、route、工作区和 allocator；因此普通双分支直接常驻全部当前状态，不能作为一个 80 GiB GPU 上的完整部署方案。两个 expert 可以在切换时复用槽，不能因此再把两条 CFG 分支也视作无须共存：每个积分步的引导组合需要两分支，下一步又需要各自的缓存。

| FFN 表示 | 双 CFG FFN 主体 | 加上当前 low-attention 双分支 | 解释 |
|---|---:|---:|---|
| 当前 full U/Y/z | 60.402 GiB | 90.792 GiB | 当前状态布局的直接迁移 |
| factor r=512 | 38.808 GiB | 69.198 GiB | 质量待测，含 FP32 U_aJ |
| factor r=1024 | 41.224 GiB | 71.614 GiB | 同上 |
| factor r=1536 | 43.640 GiB | 74.030 GiB | 同上 |
| factor r=2048 | 46.056 GiB | 76.446 GiB | 同上 |

保留 P64 原始 anchor 输入用于保护原数值路径还需双分支 0.048828 GiB。表中容量仍不等于模型总显存；例如 r512 的 69.2 GiB 也没有自动证明权重与工作区能容纳。

旧 original40 只存 `C_a` 的 FP32 缓存时，双 CFG 是 48.322 GiB。[S2] 这一历史值与当前 90.792 GiB 都成立，差别来自保存的函数值与中间状态不同，不能用旧值否定当前容量推导。

### 5.1 读取总量与预取时序

若每次 anchor 写主体状态、每次 hit 读主体状态，未消除死缓存时双 CFG 40 步的 FFN＋low-attention 主状态逻辑读写为 3175.820 GiB，约 3.10 TiB。这是逻辑状态交通，不是新增 PCIe 字节，也不是实测 GPU 内存总线流量。省去无未来读者的 cache builds 后 W4/W8 为 3085.028 GiB。

历史 original40 源码曾先预取整个 next block，进入 inner FFN hook 后才决定 hit；跳过 W1/W2 GEMM 因而没有自动跳过 W1/W2 权重搬运。[S2] 在 offload 场景，下一次 `(step,expert,branch,layer,anchor/hit)` 与 cache 可用性必须在预取前已知，才有机会改变真实搬运。如果 native P64 教师仍读完整 W1/W2，单纯排除全网格主 GEMM 仍不足以保证整块权重无需驻留；教师权重的可用性也必须计入。这一条比只统计少算了哪些 GEMM 更直接决定实际收益。

## 6. 由 CFG 代数确定更进一步重设计的方向

在同一当前 latent 上，两分支误差满足精确关系

\[
\delta v^g=(1-w)\delta v^u+w\delta v^c.
\]

记共同分量 \(\delta m=(\delta v^c+\delta v^u)/2\)，差分 \(\delta d=\delta v^c-\delta v^u\)，则 w=3.5 时

\[
\boxed{\delta v^g=\delta m+3\delta d.}
\]

这给出明确的目标结构：**联合编码应优先保留最终引导所敏感的分支差分；共同误差与差分误差的权重不同。** 独立等范数误差的最坏界系数为 \(|1-w|+|w|=6\)，但若两分支误差高度共同，合成后仍只是该共同误差。故“CFG 一定把所有误差放大六倍”也不是正确预测。

这一目标可以服务于两种具体研究边界：

1. **保持模块拓扑的方案。** 两分支共享离线字典或低维空间，分别保存共同／差分坐标；学习和验收针对引导组合后的作用误差，再经实际 UniPC 历史评估。只有实际联合历史和未来读出能被该编码覆盖时，才能声称压缩了两分支信息。
2. **将旁路移到引导组合后的方案。** 缓存／校正当前 guided denoiser 输出，在函数输出边界研究时间近似，可直接面向积分器实际消费的量；这改变了模块内部 P64 观测的覆盖问题，需要新的当前信息来源和稳定性论证。中间 attention、norm、FFN 都是非线性，不能把 CFG 的最终线性组合直接推入整个网络，凭代数省掉一条分支。

两种方案的差异在消费边界和可观察的信息。现有模块方案已提供可操作的局部原生教师；输出级方案可以显著减少要保存的层级历史，却必须重新证明当前输出变化可由哪些便宜观测辨识。

## 7. 本轮可直接采用的判断

- 真实原始40已经给出 15/25 专家时段、双 CFG 和非均匀时间几何。可以据此建立完整预算，不需要把它作为未知模型族猜测。
- 长复用确实改善了 factor/cache 编码的摊销，使四步中算量不占优的 rank2048 在部分 40 步窗口出现正的算术空间；质量条件仍由原始权重下的恢复后作用决定。
- 双 CFG 的当前主状态约90.8 GiB，意味着40步设计必须将压缩、offload、重算或分支联合表示纳入核心拓扑，而不是等单分支算法完成后再处理内存。
- 立即成立的时间图简化是消除没有未来读者的 cache construction、在 expert/branch 上分别绑定状态、保留原生 UniPC 历史、提前给出预取计划。这些改变有可核算的语义边界。
- 将评价目标放在 guided 输出及其后续积分作用上，能为跨分支共同／差分表示提供更有区分力的几何；是否能据此替换当前每层大缓存，是下一项需要实际联合状态证据的机制问题。

## 8. 可复算资产与来源

运行 `python compute_costs.py --output COSTS_RECOMPUTED.json`，仅使用 Python 标准库。JSON 给出全部 40 timesteps/sigmas、每个窗口的 anchor/hit 列表、死缓存计数、两种 selected key 数预算、literal/live/shared-scan 三种 attention 算量、factor 全周期成本和精确有理数。脚本内断言重算序列与历史 CAL 完全一致。

- [S1 历史 original40 数学与时间绑定](https://github.com/Qesire/FFNDS/blob/5765907e020e2c2ac26026710b9288618e6e2919/reports/20261105/g19_evidence/browse/work/g19_original40_anchor10_20261104/ARCHITECTURE_DERIVATION.md)
- [S2 历史缓存、offload 与执行顺序](https://github.com/Qesire/FFNDS/blob/5765907e020e2c2ac26026710b9288618e6e2919/reports/20261105/g19_evidence/browse/work/g19_original40_anchor10_20261104/ARCHITECTURE_GPU_RESIDENT_CACHE_PERFORMANCE.md)
- [S3 历史40步整合记录](https://github.com/Qesire/FFNDS/blob/5765907e020e2c2ac26026710b9288618e6e2919/reports/20261105/g19_evidence/browse/work/g19_original40_anchor10_20261104/INTEGRATED_CACHE_AND_EXECUTION_20261105.md)
- [S4 官方 Wan I2V A14B 配置](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/configs/wan_i2v_A14B.py)
- [S5 官方 Wan image2video 分支与 expert 执行](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/image2video.py)
- [S6 官方 LightX2V 非蒸馏 MoE I2V 配置](https://github.com/ModelTC/LightX2V/blob/38d37b17e194f270a10b911c7bb403b644576ead/configs/wan22/wan_moe_i2v.json)
- [S7 LightX2V runner](https://github.com/ModelTC/LightX2V/blob/38d37b17e194f270a10b911c7bb403b644576ead/lightx2v/models/runners/wan/wan_runner.py) 与 [scheduler factory](https://github.com/ModelTC/LightX2V/blob/38d37b17e194f270a10b911c7bb403b644576ead/lightx2v/models/schedulers/wan/scheduler_factory.py)
- [S8 当前四步方法与因果图](https://github.com/Qesire/FFNDS/blob/5765907e020e2c2ac26026710b9288618e6e2919/research/20261128/method_causal_formalization/METHOD_AND_CAUSAL_GRAPH.md)
- S9 本地已归档 native `joint_graph/wan_base_scheduler.py` 与四步 `joint_graph/native_step_scheduler.py`；完整 SHA256 在 `SOURCE_IDENTITIES.json`。仅前者有本报告讨论的 UniPC 历史。
- [S10 既有 FFN 因子化与充分状态推导](https://github.com/Qesire/FFNDS/blob/5765907e020e2c2ac26026710b9288618e6e2919/research/20261128/graph_state_theory/ffn/FFN_GRAPH_AND_CACHE_DERIVATION.md)
- [历史 original40 build provenance](https://github.com/Qesire/FFNDS/blob/5765907e020e2c2ac26026710b9288618e6e2919/reports/20261105/g19_evidence/browse/work/g19_original40_anchor10_20261104/original40_matrix_build_r1/results/build_provenance.json)

历史报告中的 Dense 约653.5秒含观测和 latent hash；该阶段 candidate 是进度记录，不是当前 P64 的干净40步速度／质量终局。本文不把这些历史秒数代入任何当前加速主张。
