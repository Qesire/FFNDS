# 已有原生检查点的离线交叉回放

原 S18 运行器在每个可预测的原生检查点先计算预测，再计算当前候选 latent 上的原生 guided flow。每条候选轨迹有 10 个这样的窗口：`9,14,24,28,31,33,35,37,38,39`。四候选、五源共有 **200 个已有教师窗口**。本工具在每个窗口用相同四次原生历史、当前输入、实际模型时间和同一个教师，运行四种冻结数学公式，得到 **800 个预测误差**，不调用模型、不推进求解器。

这是探索性检查点诊断。原方案预登记的是 steps 6/21/32 的 60 个预测步教师窗口；那些位置本来没有原生调用，不能从该步保存的预测 flow 构造教师。两组窗口的抽样位置和问题不同。

## 能回答的问题

- 同一输入与历史下，Hold、VGen、Scalar、MS-r2 的局部误差怎样排序。
- MS-r2 已保留的输出方向是否足够，方向组合与幅度分别贡献多少误差。
- 相对 Hold 的校正方向是否对齐，以及同一方向的事后最佳收缩强度。
- 上述关系是否随 expert、history owner、外推跨度、来源而改变。

`ms_response_geometry` 使用实际截断输入 SVD 对应的 `R=Y V_r Sigma_r^{-1}`，没有偷偷改用全部 Y 的更宽输出空间。代码同时记录数值秩与 `decomposition_valid`；病态窗口不因截掉负误差项而被伪装成有效正交分解。事后 oracle 系数和强度只能解释误差，不能回写成在线方法的成绩。

## 使用

在包含原运行完整 `.safetensors` 的环境中，从仓库根目录执行：

```sh
python research/20261129/native40_synthesis/replay/native_checkpoint_replay.py \
  --stage /实际S18输出目录 \
  --out /本次诊断输出/native_checkpoint_replay.json
```

这里 `--stage` 是包含四个 `n40_flow_*_s18` 目录的真实输出目录，每个目录中有五个 `vbi_*.safetensors`。路径结构来自已读运行器和评分器；需要调用者提供真实根目录，不从旧任务猜测学校位置。

如果四族不在同一根目录，可以用 `--manifest` 提供 `records`，每项有 `family`、`source`、`path`、`sha256`。全部 20 项必须齐全，SHA256 必须与固定生成摘要中的 `trace_sha256` 一致；重复、缺失或未知身份会拒绝。相对路径以 manifest 目录为根。工具先验证本地生成摘要、时间表和模型合同的已绑定 SHA256，再验证实际轨迹文件字节。

依赖为 NumPy、SciPy，以及读取实际轨迹时使用的 `safetensors`。每个文件按窗口切片读取；不需要 PyTorch 或 GPU。Safetensors 的 `safe_open`/`get_slice` 用法依据其[官方说明](https://huggingface.co/docs/safetensors/main/en/index)与[官方 NumPy 接口](https://github.com/safetensors/safetensors/blob/main/bindings/python/py_src/safetensors/numpy.py)。

## 数值范围

本入口调用冻结的 NumPy **FP64、最终 cast 之前**的预测公式。实际保存的模型入口 latent 已包含原运行 BF16 handoff；原生教师取实际保存的 guided flow。它不声称重现 CUDA Gram/eigh 的舍入或预测结果的最终运行 cast。当前生成摘要未记录 guided flow 的原 dtype；不能把模型入口 BF16 直接套到 flow 上。

每个来源内部先对各 history owner 的窗口取均值，再对四个 owner 等权；最后对五源等权。40 个检查点配对误差不构成 40 个独立来源。检查点采样有每 owner 的 high 2 个、low 8 个，不能把均值当成所有预测步的无偏风险。

本次仅完成合成 NumPy `.npz` 的输入验签、因果历史、专家切换、四公式回放、逐源聚合和失败拒绝测试。完整 Wan 轨迹尚未提供到本环境，实际 `.safetensors` 切片与 200 窗口还没有执行。数学与 CPU 证书见 [CERTIFICATES.json](CERTIFICATES.json)。

```sh
OPENBLAS_NUM_THREADS=1 python research/20261129/native40_synthesis/replay/verify_checkpoint_replay.py
```

冻结公式原文件的提交、路径和字节身份见 [SOURCE_BINDING.json](SOURCE_BINDING.json)；诊断几何见 [数学说明](../math/UNIFIED_ANALYSIS.md)。
