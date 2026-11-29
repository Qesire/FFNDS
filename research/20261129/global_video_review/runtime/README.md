# 用户指定 vbi_1095：原生 N40 mHold 完整视频入口

本目录已经完成独立入口、CPU 状态语义核验和原片打包入口。**本轮没有执行新模型生成，也没有取得或打包真实 N40 MP4。** `ENVIRONMENT_CHECK.json` 记录当前工作区没有 GPU、Torch、Slurm 执行器、原始私有输入或 MP4；`CPU_SEMANTICS.json` 只证明小型状态/公式检查通过。学校原始 stage 与已有原片一旦可用，下面的入口只新增一条 mHold 视频。

## 固定比较与预算

按用户指定选择冻结 cohort 中的 **vbi_1095 / C00012、seed 42**（搅拌鸡蛋场景）。运行器与打包器均按 `source_id` 查找来源，不依赖 cohort 排列位置。这次选择不依据局部 mHold 评分。三个已有对照均为真正 Native40 原片，不能替换为 `COHORT.json` 中较早的四步 `dense`。

| 方法 | 完整视频来源 | 原生完整步骤 | cond/uncond 分支 |
|---|---|---:|---:|
| Dense | 既有作业 214453 | 40 | 80 |
| Flow Hold | 既有作业 214750 | 18 | 36 |
| VGen | 既有作业 214751 | 18 | 36 |
| mHold | 本入口待实际执行 | 18 | 36 |

只生成 mHold 时，新增预算为 **40 个原生 solver 步、18 次完整 guided 查询、36 次 CFG 分支、22 次预测、1 条完整视频**。没有 skip-shadow 教师调用。所有原片为 832×464、81 帧、16 fps；完整时长为 81/16 秒。该来源 MP4、解码 RGB 与 trace 的精确身份在 `EXPECTED_NATIVE40_ORIGINALS.json`，直接从原 N40 回执的 `vbi_1095` 项提取。此前拟选的 vbi_0632 尚未产生新 mHold 视频，其既有结果仍保留原有来源身份。

`SOURCE_BINDING.json` 将七份依赖固定到 `a6906e8f69aaf3e2e3e80a9fc68bce0dd4942f90`。`run_native40_single.py` 由既有 `runtime_v1/native40_dense.py` 派生，`RUNNER_DIFF.patch` 给出全部差异；原执行器没有被改写。Flow Hold 仍调用原 `native40_flow.GuidedHistory`。像素与端点指标继续调用原 `family_metrics` / `eval_anchor10` 定义。

## 真正在线的 mHold 状态

原生步骤在当前候选自己的 model input 上计算 guided flow，随后在 `scheduler.step_post()` **之前**更新

\[
m_a=\operatorname{FP32}(z_a)-\sigma_a\operatorname{FP32}(v_a).
\]

预测步骤只用该锚点及当前候选自己的输入：

\[
\widehat v_s=\frac{\operatorname{FP32}(z_s)-m_a}{\sigma_s}.
\]

sigma 来自实际 `scheduler.sigmas[step]`，并与冻结 FP32 sigma 链逐位比较；不用整数模型时间除以 1000。一次原生更新只保存一个 FP32 m 张量，预测步不更新它。每个专家仍经过四次原生 warmup，专家切换只清理 mHold 缓存，UniPC 的 `model_outputs` / `last_sample` 继续保留原生行为。

执行入口在每次原生更新时把缓存与真正 `scheduler.convert_model_output()` 的输出逐位比较；因此 pre-UniC 对象不依赖文档约定。它保留原执行器对权重、软件版本、CFG、专家、40 个时间、41 个 sigma、39 次原生 latent handoff、分支计数、完整 trace 和视频几何的验收。实际 guided dtype 必须为 FP32；预测输出按该 dtype 进入 scheduler。完整运行仍经过原模型、原 scheduler 和原 VAE 解码。

## 原执行环境需要已有的资产

`stage` 必须是原五源执行 stage，包含原始 `original_scope.json`、`DEV_INPUTS.json` 和 `suite/protocol/NATIVE40_CONTRACT.json`。私有 prompt、图像实际路径与负向 prompt 仍从该输入目录读取并验签。原 scope 指定的模型资产、Python、模块搜索路径、Torch/Numpy/imageio 版本、FFmpeg 与单张 A100-SXM4-80GB 必须可用。本目录没有创建替代权重或猜测学校绝对路径。

在原 **P107-A100 单 GPU 已分配作业**内，使用 `original_scope.json` 绑定的 Python：

```sh
"$N40_BOUND_PYTHON" "$FFNDS_REPO/research/20261129/global_video_review/runtime/run_native40_single.py" \
  "$N40_ORIGINAL_STAGE" "$N40_NEW_MHOLD_OUTPUT" --mode mhold
```

这些变量须由执行主机绑定到实际位置。输出目录必须为空。成功会生成 `vbi_1095.mp4`、`vbi_1095.safetensors`、`RESULT.json` 和 `OUTPUT.sha256`；只有完整验收结束后 `RESULT.status` 才会变成 `complete`。receipt 保存原 scope、输入目录、源码、分支、真实 dtype、原生 m 对齐检查和输出身份。`instrumented_request_seconds` 是带 trace 的完整请求时长，不能当作干净速度基准。

可选 `--mode dense` / `--mode hold` 只用于必要时的同源诊断重跑；默认预算复用原三条对照片。原片打包器严格要求旧 Dense/Hold/VGen 与已公布作业和字节哈希相符。

## 保留完整原片并生成 2×2 对照

每个 root 指向含原 `RESULT.json` 与 `vbi_1095.mp4` 的实际方法目录。打包器核对作业、family、分支、scope、完整 81 帧、MP4 与解码 RGB 哈希，然后保留三或四个逐字节相同的原片。

```sh
"$N40_BOUND_PYTHON" "$FFNDS_REPO/research/20261129/global_video_review/runtime/package_video_comparison.py" \
  --dense-root "$N40_DENSE_ARCHIVE" --hold-root "$N40_HOLD_ARCHIVE" \
  --vgen-root "$N40_VGEN_ARCHIVE" --mhold-root "$N40_NEW_MHOLD_OUTPUT" \
  --input-catalog "$N40_ORIGINAL_STAGE/DEV_INPUTS.json" \
  --ffmpeg "$N40_BOUND_FFMPEG" --ffprobe "$N40_FFPROBE" \
  --out "$N40_VIDEO_REVIEW_OUTPUT" --with-metrics --evaluator-dir "$N40_EVALUATOR_DIR"
```

新 mHold 四路包无条件需要相应 trace：它核验各条轨迹前五个入口 latent 和前四个 guided flow 逐位相同。`--input-catalog` 将新 receipt 的整体目录身份、图像及正/负 prompt 哈希与实际原 `DEV_INPUTS.json` 配对。原执行器未在旧 receipt 中序列化 catalog/condition 字段；manifest 明确保留这种缺失，不从前缀相同反推未记录的 prompt 全文。若任何旧 receipt 提供这些字段，打包器也要求它们一致。

`--with-metrics` 还需要原 `eval_anchor10` 模块，复算 RGB RMSE、相邻帧差的偏差、平均相邻 RGB 变化和末端 latent 相对 L2；这不等于重跑七维 VBench。

2×2 内容顺序为 Dense / Hold、VGen / mHold。每格完整保留 832×464 图像，在图像外增加 28 像素标题条，合成片为 **1664×984、81 帧、16 fps**；不缩放图像、不缩短、不插帧。`index.html` 同时展示合成片和每条原片，`VIDEO_MANIFEST.json` 区分原片与展示用重新编码的视频。

若只能先取回旧片，可将 `--mhold-root ...` 改成显式 `--archived-only`。这只产生真实 Dense/Hold/VGen 的三片对照，第四格标为尚无 mHold 视频，manifest 的 `new_mhold_video_present=false`。这不是新方法的完整视频验证。

## 本地已完成的验证范围

```sh
python research/20261129/global_video_review/runtime/verify_mhold_semantics.py
```

CPU 检查复用生产 history 类的状态逻辑，通过 NumPy 后端检验 18 次原生观测、22 次预测、完整锚点索引、专家清理、候选输入改变后的自有原生锚点、禁止预测步写入、末端 sigma=0 拒绝等条件。合成递推专门用于状态检查，没有冒充 UniPC。

GPU 入口还包含一个小型 Torch device oracle，只有真实执行时才会运行。当前四个 Python 文件语法检查、两个 CLI 帮助入口和 CPU 状态检查已通过。实际 FFmpeg 拼接函数也已用临时动画测试图执行：输出实测 1664×984、81 帧、16/1 fps，重复/丢弃帧均为零；81 帧逐一与原输入同帧匹配，临时文件已删除。`ASSEMBLY_CHECK.json` 明确这是媒体管道检查，Wan 视频生成数为零。编码前还核验所有真实原片位于原来的均匀 16 fps 时间格。

Torch/CUDA、原模型闭环、真实原片打包与全片评分仍待上述实际资产和执行环境。
