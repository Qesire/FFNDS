# Native40 S18 的真实执行边界与可直接复用的证据

固定研究提交：`9cb1894a435aab5cc197837192b61d090995e216`，对应 Git tree `458d5e01cbf2955e98edf4df565de1a5f6028742`。本次读取新上传的生成验签、最新运行器和家族 SPEC，再沿模型分发、CFG 与 UniPC 源码追踪；只做 CPU 静态复算，没有新模型 forward、GPU 作业或视频。

`SOURCE_BINDING.json` 记录每个输入的仓库、固定提交、路径和 Git blob SHA；`recompute_runtime.py` 已逐字节验证全部 20 个输入，并生成 `RUNTIME_RECOMPUTED.json` 与 40 行的 `S18_STEP_LEDGER.json`。

## 1. S18 指 18 次完整模型求值，UniPC 仍更新 40 次

真实入口为 `runtime_v1/native40_dense.py`。加载家族 SPEC 后，它在 `dispatch.infer` 边界选择本步使用原模型还是历史预测。S18 原生步为：

```text
0,1,2,3,9,14,15,16,17,18,24,28,31,33,35,37,38,39
```

其余 22 步仍执行原生 scheduler 的 `step_pre/step_post`，但完全跳过当步 denoiser，直接向 `scheduler.noise_pred` 和 `noise_pred_guided` 写入预测的 CFG 合并 flow。该步 `noise_pred_cond/noise_pred_uncond` 置为 None。

| 实际调用对象 | Dense40 | S18 每个候选 |
|---|---:|---:|
| UniPC 更新次数 | 40 | 40 |
| 完整 denoiser 次数 | 40 | 18 |
| 条件 + 无条件分支调用 | 80 | 36 |
| 跳过完整模型的预测步 | 0 | 22 |
| high 原生 / 预测步 | 15 / 0 | 6 / 9 |
| low 原生 / 预测步 | 25 / 0 | 12 / 13 |
| 预测步中的当前内部 P teacher | — | 0 |

36/80 对应 CFG 分支调用减少 55%。40/18=2.222 是只按完整 denoiser 次数得到的理想比值，不是墙钟加速。VAE、输入准备、scheduler、预测器、专家切换和内存访问均还有成本。

原生刷新始终调用 cond、uncond 两条完整分支；当前 guidance 为 high=low=3.5，原生模型按

\[
v^{\rm guided}=v^{\rm uncond}+3.5(v^{\rm cond}-v^{\rm uncond})
\]

合并。预测器保存和预测的是这个合并后的 flow，不分别缓存两条分支，也不在预测后再施加一次 CFG。运行器逐源断言实际分支序列恰为每个 native step 的 `(True,False)`。

## 2. high/low 切换和两种记忆有不同生命周期

协议给出 high 为 step 0–14，low 为 step 15–39；step 14 的整数模型时间为 902，step 15 为 892。当前模型分发器依照原调度切换专家，runner 在每步记录实际专家并最终与协议逐项比较。

`GuidedHistory` 保存同一专家最近四个**原生**三元组 `(model_time, model_input_latent, guided_flow)`：

- 每个新视频新建对象。
- 专家从 high 切 low 时，清空四点预测历史。
- high 在 0–3、low 在 15–18 完成四次原生预热。
- 只在原生步的 `step_post` 之前执行 `observe`；预测结果不写入这份四点历史。
- 当前 query latent 是候选自身经过此前预测和 UniPC 更新后的真实状态。

UniPC 是另一份持续更新的状态。每个请求的 prepare 初始化它；`WanScheduler.step_post` 读取当前 `noise_pred`，不区分它来自原生模型还是预测器。它保持 `model_outputs[2]`、`timestep_list[2]`、`last_sample`、`this_order`、`lower_order_nums` 等变量，同一请求内专家切换时不清空。

因此预测步虽然不污染“原生四点历史”的标签身份，却会进入求解器历史，并改变之后的 latent。下一次 native refresh 获得的是**候选当前 latent 上的原生 flow**，没有把 latent 或 UniPC 历史替换成 Dense 轨迹。S18 的最后三步 37/38/39 均为原生，末端距离仍然存在，正好与这个执行事实一致；不能把原生 refresh 当成状态重置。

## 3. UniPC 怎样接收预测误差

已读归档 `wan_base_scheduler.py::step_post` 的实际顺序为：

1. 将当前 flow 与 latent 转 FP32，先得到 `model_output_convert = sample - sigma * flow`。
2. 若当前 corrector 条件成立，使用此前 `last_sample/model_outputs` 和当前 converted output 校正 sample。
3. 滚动两项 `model_outputs/timestep_list`，写入本次 converted output。
4. 设置当前阶数，将 corrected sample 保存为 `last_sample`。
5. 执行 UniP 更新，得到下一 latent；若模型使用固定条件 latent 前缀，再按原 mask 恢复该前缀。

所以当前 flow 会同时作用于下一 latent、最新 converted model output 和 corrected `last_sample`。固定一步的完整 solver 状态、时间表、阶数及 mask，在理想实数算术中，flow 对这些下一状态的作用是仿射的。不能只把当前 flow 误差乘一个步长便声称描述了完整状态注入；实际分析应保留这些 solver 分量。

源码里没有这里所需的动态阈值或值裁剪；FP32 运算的舍入和下一次 BF16 cast 仍需作为真实执行边界。未来可由该源码构造固定状态下的仿射注入算子，证书应明确它描述的是哪个 cast 之前的量。

**源码身份范围。** 新 runner 对学校运行中的 BaseScheduler、WanScheduler、MultiModelStruct、WanModel 和 dtype helper 逐个比对 scope 中的 SHA；但本轮上传的 `N40_GENERATION_VERIFIED.json` 没有展开原 `RESULT.json` 的 `module_sha256` 和 `scope_sha256`，也没有附 `original_scope.json`。本目录固定了新 runner 和已归档/固定上游 scheduler 源码，未假称重新拿到了学校模块字节。需要独立核对 live 源码一致性时，先读取已有原 receipt 的这些字段即可，不需要重新生成视频。

## 4. 已证实的 BF16 模型入口与未单独记录的 flow dtype

新 runner 已修正旧的 latent 连续性断言：UniPC 用 FP32 产生输出，BaseScheduler 在 `GET_DTYPE()==GET_SENSITIVE_DTYPE()` 且不保留 scheduler dtype 时，按原策略将下一 denoiser 入口 cast 为 BF16。验收只在副本上模拟该转换，再与真实入口逐位比较，生成时没有改动原 scheduler。

这次 25 条已验签轨迹全部记录 39 次 handoff，39 个位置全部发生 FP32→BF16 舍入，共 975 次已审计转换。`GuidedHistory.observe` 保存的是**真实入口 latent 的 FP32 副本**，不是省略 cast 的 UniPC FP32 产物。状态割线及当前 query 必须在这一相同边界建立。

原 trace 保存 40 个实际入口 latent，加末步 solver latent，共 41 个 FP32 数组；同时保存 40 个 guided flow 的 FP32 副本。原 receipt 记录模型入口与 solver 输出 dtype；它没有另行序列化 `GuidedHistory.dtype` 或原生 guided flow dtype。

已读 `post_infer.py` 明确返回 `[u.float() for u in x]`，上游 WanModel 再以该结果执行 CFG，因而这条源码路径预计 guided flow 为 FP32。**模型入口为 BF16不意味着 flow 也为 BF16。** 离线回放若尚未独立绑定实际 post-infer 源码和 guided dtype，应输出明确的 pre-cast 数学参考，并单独注明所选择的 flow cast；不能将 BF16 flow 仿真当成原运行的默认等价复现。

## 5. 实际用了四个 native 点，但最远预测已越过两个历史跨度

预测时间使用整数 `model_timesteps/1000`，与 UniPC 的 FP32 `solver_sigmas` 不同。对每个预测步，以当前同专家最后四个 native 点定义

\[
\rho_{\rm time}=
\frac{\tau_{\rm latest\ native}-\tau_{\rm current}}
     {\tau_{\rm oldest\ native}-\tau_{\rm latest\ native}}.
\]

这是当前外推距离相对已有四点跨度的无量纲指标，只由已冻结时间表和观测步决定。

| 区间 | 作为历史的 native 步 | 预测步 | 逐步 rho_time |
|---|---|---|---|
| high 第一次外推 | 0,1,2,3 | 4–8 | 0.3125, 0.6875, 1.1250, 1.5000, 1.9375 |
| high 第二次外推 | 1,2,3,9 | 10–13 | 0.1400, 0.3000, 0.4800, 0.6600 |
| low 第一次外推 | 15,16,17,18 | 19–23 | 0.39394, 0.78788, 1.24242, 1.69697, 2.21212 |

最大值为 low step 23 的 2.21212。rho>1 的预测步为 6、7、8、21、22、23，共 6/22=27.27%。两专家预热后的第一次连续外推共有 10 个预测步，占 22 步的 45.45%；high 的前两段共有 9 个，占全部预测步的 40.91%。完整逐步历史、span 和比值见 `S18_STEP_LEDGER.json`。

这个结果说明 S18 不只是重复局部小步预测，部分目标已超出四点时间窗口的跨度。它提供定位诊断的顺序，尚未测得这些区间对最终退化的因果贡献；实际输入割线的垂直余量、系数和 teacher innovation 还要读取逐步证据。

## 6. 原代码已经写出更多诊断，公开摘要没有带上

所有候选都在每一步、执行原生模型之前调用 `history.predict`。因此每片为：

- 40 次 `predict()` 调用；
- 8 次四点尚未齐备的 cold start；
- 32 次实际预测，其中 22 次用于跳过 denoiser，10 次是 native checkpoint 前的预测。

10 个 checkpoint 为 `9,14,24,28,31,33,35,37,38,39`。当步真实模型输出随后产生，runner 在 `observe` 更新历史之前计算并写入 `native_checkpoint_forecast_relative_l2`。

原 `RESULT.json.sources[source].predictions` 还保存该方法实际返回的 `rank`、`singular_values`、`coefficients_l2`、`perpendicular_relative_l2`、`time_span`、`affine_error`、`fallback` 等字段；不同预测器返回字段不同，Hold 本身只报告 fallback 等极少字段。已上传的 25 条 `N40_GENERATION_VERIFIED.json` 记录均没有 `predictions`，也没有 `instrumented_request_seconds`。本次不能填写实际 rank、系数范数或 checkpoint innovation 数值。

### 无需新 GPU 先读取的最小集合

| 已存在的文件/字段 | 可回答的问题 |
|---|---|
| 原每家族 `RESULT.json` 的 family/job/spec/predictor/runner/contract/scope/module hashes | 精确绑定完成作业和执行源码 |
| `sources[source].predictions` 的全部 40 行 | 实际 fallback、有效秩、系数大小、垂直余量；10 个 native checkpoint 的预测误差 |
| `sources[source].trace_sha256` 与现有同源 `.safetensors` | 核验并读取 41 latent、40 guided flow，建立候选自身历史 |
| `latent_boundary`、`model_input_dtypes`、`solver_output_dtypes` | 核对原生 BF16/FP32 交接；guided flow dtype 仍需另有明确绑定 |
| 实际生成/评分作业的参数或收据目录 | 找到这些文件，不从历史项目路径猜学校位置 |

四候选×五源×10 个 checkpoint，已经有 **200 个候选自身轨迹上的原生 teacher 窗口**。利用已保存入口 latent、此前四次 native flow 和当步实际 native flow，可做离线共同窗口四公式交叉回放，无需新增 teacher forward。这里是新增探索性分析；它不能替代预登记的 step 6/21/32 ×五源×四候选=60 个 **skip** 窗口同输入 teacher 回放。后者尚无当前执行产物。

checkpoint 回放使用同一个 owner 的当前 latent、同一份四点原生历史和当步 teacher，不能拿 Dense 轨迹上的 teacher 替代该候选当前输入的 teacher。离线 pre-cast 数学结果与实际预测器最后 cast 的复现资格分别报告。

## 7. 状态与计时账本

latent 形状为 16×21×58×104，共 2,026,752 个元素。一个 FP32 场为 8,107,008 字节，四个 `(latent,flow)` 原生对为 **64,856,064 字节，即61.8515625 MiB**。这个对象不是 D4 的逐层 C/A 缓存，两者预算不能直接当成同等近似任务比较。

当前实现对所有方法使用同一个四对历史类。Hold 实际只读取最近 flow，但仍按共同运行器保存四个 state/flow 对。非 Hold 路径在每次可预测调用时，把四个 state 和四个 flow 分别 stack 后转 FP64；这两组 FP64 payload 合计 123.703125 MiB，尚不包括 xi、割线、矩乘和其他中间量。因此“Gram 只有几维”不代表整个预测器只处理小矩阵。VGen 公式不消费 state，却仍在当前统一 `predict()` 中生成其 FP64 stack，是明确的后续实现优化位置。

`native40_dense.py` 的计时边界是同步→`pipe.generate`→同步，图像/文本准备、实际推理、VAE 和视频写出按 pipeline 路径进入窗口。质量运行在这个窗口内部逐步回搬：

- 40 份 latent_before；
- 40 份 guided flow；
- 40 份 latent_after。

三组逻辑 payload 共 972,840,960 字节，约 **0.9060 GiB/视频**；还包含预测诊断的同步。生成后再 stack/save trace、做视频摘要与验收，这些发生在计时终点之后。最终保存的 trace payload 是 41 latent+40 flow，共 656,667,648 字节。以上为形状推算，不是实际带宽、峰值显存或 profiler 结果。

模型初始化另记 `model_init_s`，权重身份核验在其前。当前没有交错重复、去审计搬运、同一 allocation 的正式配对时延或峰值报告，读取原质量 wall 也不会改变其测量身份。S18 质量门失败后，S14、rank3 和正式计时未启动，应该保留这个实际执行状态。

## 8. 四种公式的真实信息使用

| 预测器 | 当前使用的信息与运算 | 需要读取的区分量 |
|---|---|---|
| Hold | 最近一次 native guided flow | checkpoint innovation；后续状态漂移 |
| VGen | 四个 flow 与模型时间；增广常数坐标，在低秩生成器中指数外推 | generator rank、系数范数、affine_error；并非使用当前 latent 的输入响应模型 |
| Scalar | 四点时间二次拟合产生 flow 方向；以最近 flow 增量及增广输入位移范数设幅值 | 方向与幅值分别相对同输入 teacher 的误差 |
| Rank-2 multisecant | `xi=[z/sqrt(D),t]`，三条相对最近 native 点的输入割线；保留最多两条奇异方向 | 实际 rank、系数、当前输入垂直余量、teacher innovation |

状态与 flow 的大向量目前都参与 FP64 计算。有限精度模型入口、模型时间、输入归一化和专家边界均是当前实现定义的一部分。已上传终点质量不能独自区分“割线方向不足”“窗口外推过远”“幅值估计不合适”或“solver 记忆积累”等解释；已有原生 checkpoint 数据能够先缩小这些分支。

## 9. 与 D4 的联系和比较边界

| 对象 | 四步 C 编码实验 | 当前 Native40 S18 |
|---|---|---|
| 参考模型/轨迹 | 冻结蒸馏四步 FFN/attention 方法 | 原始权重、Dense40、CFG=3.5、UniPC order2 |
| 实际干预 | step2 写 C，step3 low 40 层读压缩 C | step4 起共22步跳过完整denoiser，直接预测guided flow |
| 当前可观测信号 | 每次 attention恢复仍有当前P64 native教师 | 预测步没有当前内部P教师；只有离散native refresh |
| 状态记忆 | 已存历史 C/A 与当前层恢复 | 四点原生state/flow历史，加持续UniPC历史 |
| 后续传播 | 最后一次denoiser内部各层→末端scheduler→VAE | 多次solver更新、BF16交接、当前状态原生刷新及后续模型调用 |
| 现有质量证据 | 表示与恢复接口的有界配对 | 固定S18预算下四种flow预测的完整闭环结果 |

共同的研究对象是：过去保存的信息与当前可观测信号怎样形成足够好的任务读出。D4 已说明当前 P 教师能作用于部署表示缺陷；N40 S18 在预测步没有这种当前反馈。这里存在一个明确的信息结构差异。它为进一步重构观测和预测对象提供起点，而不是把 D4 的局部恢复效果直接外推成 N40 全模型跳步能力。

## 10. 当前可支持的执行结论

已验签的生成身份为 Dense `214453`、Hold `214750`、VGen `214751`、Scalar `214752`、Rank-2 multisecant `214454`。这些完成作业优先于旧部署文档里的早期 dispatch 编号。

独立 CPU 重算确认 25 条视频、总 1,000 次 solver 更新、总 1,120 次 CFG 分支调用和 975 次已审计舍入交接。四个候选各五片的36分支预算真实执行，已经回答“既定S18预算下四种预测器的成片表现”。实际本地原片、逐步数组和原 receipt 尚未随摘要同步，当前新增的是执行解释、预算和可直接复用的下一份证据清单。

优先读取200个已有native checkpoint窗口，能够在增加GPU计算前判别各预测器在同一当前输入上的误差方向、幅值和恢复行为；再决定哪一项需要预登记skip窗口的真实teacher补验。
