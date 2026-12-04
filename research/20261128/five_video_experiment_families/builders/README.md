# C128 → C64 的离线 basis producer

`compile_c64.py` 是可执行的 NumPy 离线编译器。它实现 `../fourstep_families.json` 中的 `cal_c128_raw_svd64`：只读三个 CAL source 在 low expert、anchor step 2 的完整 C128 二阶矩，输出每层、每个 head 的 rank64 basis。当前真实 CAL 二阶矩尚未采集；随附回执来自明确标记的 CPU 数学数据和完整 schema fixture。CUDA codec、采集 hook 和新 family runner 由运行端接入。

## 1. 数学对象与共享规则

令 `C[s,l,h]` 的轴为 `[original_token, channel128]`，这里的 C 是已冻结 attention 分解中独立的 C128 状态；不拼接 A31，不扣除 C 的均值，也不用旧 joint159 basis。每个 source/layer 的输入为

\[
G_{s,l,h}=\sum_{i=0}^{31667}C_{s,l,h,i,:}^{\mathsf T}C_{s,l,h,i,:},\qquad
M_{l,h}=\frac13\sum_{s\in\{0032,0304,0456\}}\frac{G_{s,l,h}}{n_s}.
\]

编译器按固定 source 顺序以 float64 合并，逐 head 求 `eigh(M)`，按特征值降序取前 64 列。每列绝对值最大坐标取正；并列时取最小坐标索引。输出数学目标是最小化三个 source **等权**的原始 C 重建平方误差。它未优化恢复后误差或实际 block tail，不能直接把保留二阶矩能量解释成视频质量。

从 float64 basis 转到 FP32 参考，再以 round-to-nearest-even 转为 BF16 位。编码、解码必须引用同一份冻结 BF16 basis；量化后的 basis 不再严格正交，manifest 分别记录 FP32 和 BF16 的正交误差。存在重特征值时，确定符号不能消除整个重特征子空间的旋转自由；跨 NumPy/LAPACK 环境重新求解不承诺相同字节。实验复用一次编译并校验 hash 的成品。

四个核心 family 构成 codec × P 接口的矩阵。其中 `d4_c64_sidecar` 和 `d4_c64_decoded` 共享本资产的**完全相同 basis 字节**；两个 C128 INT8 family 共享其在线量化规则，不使用学习的 basis。各 family 不因 P 接口不同而重拟合表示。条件性 `d4_c64_decoded_tail` 的优化器尚未包含在本 producer 中。

## 2. 输入目录与 manifest 协议

调用方式：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python builders/compile_c64.py \
  --input-manifest /absolute/capture/STATS_MANIFEST.json \
  --output-dir /absolute/assets/cal_c128_raw_svd64
```

上述路径以 `round25_experiments/` 为工作目录。输出目录必须尚不存在；成功后一次性发布完整目录，既有资产不会覆盖。

JSON 顶层字段如下。`<...>` 表示采集端必须填入的真实值，示例不能直接作为实测输入。

```json
{
  "schema": "ffnds_c128_uncentered_moments_v1",
  "evidence_kind": "MODEL_CAPTURE",
  "producer_run_id": "<capture-run-identity>",
  "expert": "low",
  "anchor_step": 2,
  "split": "CAL",
  "source_ids": ["vbi_0032", "vbi_0304", "vbi_0456"],
  "row_scope": "all_anchor_tokens",
  "statistic": "sum_outer_product_uncentered",
  "accumulation_dtype": "float64",
  "geometry": {"tokens": 31668, "heads": 40, "channels": 128, "layers": 40},
  "binding": {
    "model_binding_sha256": "<64-lowercase-hex>",
    "checkpoint_manifest_sha256": "<64-lowercase-hex>",
    "calibration_binding_sha256": "<64-lowercase-hex>",
    "runtime_binding_sha256": "<64-lowercase-hex>"
  },
  "records": [
    {
      "source_id": "vbi_0032",
      "split": "CAL",
      "expert": "low",
      "layer": 0,
      "row_count": 31668,
      "file": "vbi_0032/low00.npz",
      "sha256": "<sha256-of-that-npz>"
    }
  ]
}
```

实际 `records` 必须包含 **3 source × 40 low 层 = 120 条唯一记录**；例子只展示单条格式。layer 是整数 0..39，`row_count` 必须为 31668。全部原始 token，包括 P64，均只计一次；采集端应在已冻结的同一个原始 anchor 上分块统计，不能以旧非 P 128 行 panel 替代。所有 source 的输入、seed42、prompt/image/noise、checkpoint、schedule、原 CAL 和采集实现身份应由对应 binding 文件冻结，四个 hash 记录这些文件的原始字节身份。消费端必须将这些 hash 与本次部署的冻结身份逐项比较；离线矩阵编译器不会访问原始模型或远程运行目录来重新鉴定采集来源。

每个 NPZ 必须恰好有两个数组，并使用 `allow_pickle=False` 可读：

| key | dtype | shape | 含义 |
|---|---|---|---|
| `ctc` | float64 | `[40,128,128]` | 40 个 head 的未归一化二阶矩和 |
| `row_count` | integer | `[]`，标量 | 每个 head 完整 token 行数 31668 |

payload 路径必须位于 manifest 目录内；逐文件核验 SHA256。DEV、未知 source、缺 source/layer、重复记录、非完整行数、错误 dtype/shape、非有限数、不对称矩阵、合并后非半正定矩阵均拒绝。源矩阵另外检查非负对角；其真实性由采集回执与绑定负责。

可以在采集端为每个 source/layer 使用以下累积逻辑，不需要保留全 C：

```python
# chunks 来自同一个已冻结 anchor 的连续、互不重叠原始 token 块。
# 每块 shape=[token_chunk,40,128]；先保留模型实际 C 值，再升至 float64。
ctc = np.zeros((40, 128, 128), dtype=np.float64)
row_count = 0
for chunk in chunks:
    x = np.asarray(chunk, dtype=np.float64)
    ctc += np.einsum("nhc,nhd->hcd", x, x, optimize=True)
    row_count += x.shape[0]
assert row_count == 31668
np.savez(output_path, ctc=ctc, row_count=np.array(row_count, dtype=np.int64))
```

采集端负责核实每块的原始坐标覆盖、同一步/同层身份和无重复行；仅有二阶矩无法事后证明这些事实。`producer_run_id` 必须指向保存这些检查与 binding 的真实采集回执。

全部 120 份未压缩二阶矩的数值载荷为 600 MiB；可以 source-by-source 生成。编译逐层、逐 source 读取统计，保留有限 eigencache，不保存完整 C/Q/K/V。采集不应为方便而扩展成所有 family、所有 step 的 QKV 全集。

## 3. 输出与运行端契约

输出包含 `MANIFEST.json` 和 `low00.npz` 到 `low39.npz`。每个层文件的数组：

| key | dtype | shape | 用途 |
|---|---|---|---|
| `basis_fp32` | float32 | `[40,128,64]` | 可核查的 FP32 参考 basis |
| `basis_bf16_bits` | uint16 | `[40,128,64]` | 实际 BF16 存储位，不是整数数值转换后的 basis |
| `eigenvalues_float64` | float64 | `[40,128]` | 降序谱与保留能量诊断 |

NumPy 解码参考为 `bf16_bits_to_float32(bits)`；Torch 端应保持位图语义，并在目标设备核验 BF16 basis 的逐元素位身份。整套 BF16 basis 的原始数值载荷为 25 MiB，FP32 参考为 50 MiB，谱为 1.5625 MiB；NPZ 实际压缩大小另计。FP32 参考不是要求在 GPU 同时驻留的状态。

manifest 记录 CAL source、四项 binding、原统计 manifest SHA256、各输入 payload、各输出 payload/basis 位 hash、编译器 SHA256、Python/NumPy 版本、谱间隙与舍入诊断。`eligible_for_model_runtime` 仅表示输入被声明为真实 MODEL_CAPTURE；它不代表 CUDA adapter 已实现或生产验收完成。`runtime_adapter_status` 明确为 `NOT_PROVIDED_BY_THIS_NUMPY_PRODUCER`。消费端仍需核验输入身份、正确 low 层、code rounding、P 接口、decode dtype 和实际执行计数，随后才能绑定对应 family。

## 4. 已执行的 CPU 验收

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python builders/verify_compile_c64.py
```

回执为 `COMPILE_C64_ACCEPTANCE.json`。它包含两类彼此独立的检查：

1. 直接从不同行数的三个 C 构造加权堆叠矩阵，以 SVD 的 rank64 投影和重建能量作为独立 oracle；刻意加入非零均值，并验证等 source 权重与等 row 权重有可辨别差异。还验证正负 tie 的 BF16 round-to-nearest-even。
2. 构造完整 120 条、真实 shape 的数学 fixture，运行整个编译器并核对 40 层 basis/hash；验证 DEV、未知 source、缺层和未显式允许 synthetic fixture 时均被拒绝。fixture 结果始终标为 `CPU_FIXTURE_ONLY` 且不具备真实模型运行资格，临时 basis 不保留为 CAL 资产。

现有回执记录：投影最大绝对误差 `6.94e-15`，重建能量绝对误差 `3.55e-15`，完整对角 fixture 的 basis 误差为 0，重复封装 NPZ 字节相同。这里的检验确立离线数学与协议行为；本次没有产生新 CAL 模型采集、GPU job 或新视频。
