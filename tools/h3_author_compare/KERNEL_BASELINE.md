# H3 专用稀疏注意力 kernel 与性能基线

本次实现把已选定的模态保护 mask 交给专用 Triton kernel。kernel 按 CSR 列表跳过未选块，在一次调用中完成 QK、在线 softmax、PV 和原位置写回。方法入口、独立算子对照、外部作者 kernel 适配器和学校 A100 作业脚本均已接入。

当前证据见 [KERNEL_VALIDATION.json](../../research/h3_author_compare/KERNEL_VALIDATION.json)：CPU 数学及接口测试、实际 Triton FP16 interpreter 数值验证，以及 A100 SM80 离线机器码编译。**真实 GPU 的 BF16 数值、GPU 耗时与完整 H3 成片仍待集群运行。** 离线 cubin 编译表示代码能够生成目标机器码，GPU 执行及性能由另一个门槛验证。

## 算子契约

| 对象 | 实现约定 |
|---|---|
| 输入 | Q/K/V 为 `[H,N,D]`，已经按原模型完成 Q/K norm 和 RoPE；允许非连续 stride |
| 精度与形状 | FP16、BF16；`D=64/128`；当前只提供推理 forward |
| 几何 | `block_id[N]` 定义原始 token 到逻辑块的归属，每块 1–64 个真实 token |
| 路由 | 布尔 mask `[H,T,T]` 编译为 `row_ptr[H*T+1]` 和 `col_indices[nnz]` |
| 地址 | `row_indices[T,64]` 指向原始 token，数据地址用 int64 计算 |
| 写回 | 每个真实 query 恰好写回一次；输出仍为原始顺序 `[H,N,D]` |
| 空支持 | 输出为 0，LSE 为 `−inf`；填充 key 不进入分母 |
| 可选统计 | 输出自然对数 `LSE=ln(sum(exp(logits)))`，供数值核验 |
| 热路径 | 复用布局及 CSR；QKV 不产生完整 packing 副本；无 CUDA 标量到 CPU 的读取 |

由上层方法决定保留哪些边。kernel 忠实执行输入 mask，因此原有保护行、保护列、对角线与等 token-pair 换块约束继续由同一套路由保持。布局改变后重建 plan，原始 RoPE 坐标始终由模型维护。

每个 CTA 负责一个 head 的一个 query block。对保留的 key block 逐块计算，维护最大值 `m`、分母 `z` 和值向量累计 `u`。遇到新最大值时先按指数比例重标度历史累计，再加入新块，最终写出 `u/z`。未选 key block 不进入 QK/PV 循环，也不分配 `N×N` token logits 或概率矩阵。

实现依据在线 softmax 和 Tensor Core 矩阵乘法的通用算法独立编写，参见 [Triton Fused Attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) 与 [FlashAttention-2](https://tridao.me/publications/flash2/flash2.pdf)。朋友仓库的私有 kernel 作为外部对照加载。

## 数值语义与验收

专用 kernel 在 FP32 中累计 QK、分母和输出，在 PV 前把尚未归一化的指数值转成输入 dtype。作者原 native masked 路径先对 QK 和缩放做 native dtype 舍入，再把归一化概率转成 native dtype。两者实现相同的实数注意力定义，舍入次序存在差异。

因此每个稀疏后端都核对两份 oracle：

1. **FP32 数学参考**：FP32 QK、softmax、PV，并关闭 TF32；用于检查 kernel 算子。
2. **作者 native 参考**：保留 QK、scale 及概率转换的 native 舍入位置；用于量化部署后端相对原实现的偏差。

保存最大绝对误差、相对 L2 和明确的数值门槛；Triton 另核对 LSE。NaN、`+inf` 无法冒充空支持的 `−inf`。数值验证失败的后端不进入速度比较。

小形状 GPU 测试覆盖全部 query；大型算子基准对原始 query 采样、读取全部 key，优先包含 ragged 边缘和受保护 query，记录实际 query 索引。采样核验的范围体现在收据中。BF16、FP16 分别运行；CPU interpreter 只验证 FP16，BF16 由真实 CUDA 测试验收。

## 方法入口如何调用 kernel

[full_functional_triton.json](../../configs/h3_author_compare/full_functional_triton.json) 保留完整方法的筛选、候选、模态竞争、刷新设置，把执行后端设为 `triton`。沿用原三臂流程：

| 臂 | 实际后端 |
|---|---|
| `dense` | 原 H3 dense 调用 |
| `author_m5` | 原作者 M5 路由 + 本次专用 kernel |
| `functional_m5` | 我们的等预算路由 + 同一专用 kernel |

`SparseExecution` 在请求实例上替换 sparse attend，不改动 `h3attn.sparse.masked_attention` 的模块绑定。校准 teacher、shadow replay 和 dense warmup 保留原路径。mask 保存为作者原有压缩字节；CPU 快照比较能够识别数组替换与原地修改。路由变化后只重建对应 layer/head group 的 plan；原始布局变化后重建关联计划。收据记录 builds、hits、invalidations、当前和峰值索引显存。

首次路由编译、后续刷新、模型校准与 probe 均计入完整请求。CLI 汇总初次校准、refresh 校准、probe 三项开销。native 校准目标和 Flash 风格执行存在上述数值差异，完整三臂生成负责验证这些差异的实际影响。

## 性能对照包含哪些实现

独立入口为 [benchmark_kernels.py](benchmark_kernels.py)。同一个 case 中固定设备、精度、QKV、原始 token 布局与稀疏 mask，并轮换、反转后端测量顺序。

| 后端 | 比较对象与边界 |
|---|---|
| `triton` | 当前专用 CSR kernel，预分配输出；计划准备另记 |
| `dense_flash` | 强制 PyTorch `FLASH_ATTENTION` 后端的全量注意力，记录稀疏近似误差作为独立字段 |
| `author_packed` | 外部作者 `kaiqin` packed kernel，在相同 mask 和原始索引上比较 |
| `masked` | 分块 query 的 dense QK/PV，保留作者 native 舍入 |
| `gather` | 当前逐块 gather 的实际跳算参考 |
| `flex` | 当前 FlexAttention wrapper，包含其每次 packing 与 mask 构造成本 |

作者适配器使用外部 checkout 的 `kernels/omni_vsa/packed_attn.py::forward`，同时校验 commit `9c96237b8070f809c386183d7ec287d59bf6c778` 与文件 blob。它只接受 BF16、D128。CSR 一次转换成作者的列表后缓存；输出、LSE 的分配方式独立记录。两边的相同 mask 比较可隔离路由算法；全量 Flash 对比同时记录 `mask_approximation_vs_dense`。

每个后端保存以下边界：

- `preparation_wall_ms`、`plan_build_wall_ms`：计划、布局、外部适配器准备及上传。
- `first_execution_wall_ms`：本进程首次调用，包含本次触发的 JIT 或编译缓存加载。
- `eager_cuda_ms`：缓存计划的调用，用 CUDA event 测量，包含 host dispatch 留下的空隙。
- `eager_wall_ms`：相同调用加完成同步的墙钟时间。
- `graph_cuda_ms`：预热后捕获 CUDA Graph，测 replay；捕获阶段另于稳态计时。
- `triton_plan_rebuild_and_execute_wall_ms`：重新构造布局、CSR、上传索引并执行一次。
- `index_bytes` 与 `invocation_peak_increment_bytes`：持久计划显存与本次调用的额外分配。

eager 与 graph 的速度比单独命名。作者 wrapper 和 dense Flash 的 eager 输出分配与本次预分配策略不同，收据明确列出。完整模型还含路由评分、refresh、WO、FFN、调度器及其他模块，算子速度比仅适用于该边界。

## 在学校 A100 运行

算子基准只需 CUDA PyTorch 和 Triton，可在下载完整 H3 权重前运行。本轮本地环境使用 `torch 2.16.0+cpu`、`triton 3.9.0`；集群实际版本和 GPU 身份会写入收据。作业脚本沿用已有 P107-A100/competition/qos_p107-a100 历史设置，按当前获准资源用 `sbatch` 参数覆盖即可。

```bash
cd /absolute/path/to/FFNDS
export H3_PYTHON=/public/home/scc/pb23061276/miniconda3/envs/hif4/bin/python3.11
H3_KERNEL_OUTPUT=/public/home/scc/pb23061276/projects/wan-quant/outputs/h3-kernel-baseline
sbatch tools/h3_author_compare/cluster/kernel_benchmark.sbatch \
  "$PWD" "$H3_KERNEL_OUTPUT"
```

与朋友的专用 kernel 配对时，第三个参数提供其独立、固定版本的 `kaiqin` checkout：

```bash
sbatch tools/h3_author_compare/cluster/kernel_benchmark.sbatch \
  "$PWD" "$H3_KERNEL_OUTPUT" /absolute/path/to/omni-sparse-attn-kaiqin
```

脚本依次执行真实 GPU kernel 测试、可选作者 kernel 测试、BF16/FP16 小形状全 query 核验，以及 H3 形状基准。结果写到新的 `kernel-$SLURM_JOB_ID` 目录。设置 `H3_KERNEL_MEMCHECK=1` 可在同一流程追加 compute-sanitizer 的 memcheck；缺少工具会明确退出。失败阶段和 exit code 写入 `exit.json`。

[kernel_baseline_a100.json](../../configs/h3_author_compare/kernel_baseline_a100.json) 固定 7 个合成 case：4K token 的 8-head group 与 16K/32K token 的 56-head、D128，覆盖不同密度及交错/ragged 布局。`keep_fraction` 是保护前的抽样概率，真正的 token-pair 密度和填充块工作量由 plan 统计。合成张量用于算子性能，完整 H3 激活可通过外部 `--fixture` 输入：

```bash
python -B -m tools.h3_author_compare.benchmark_kernels \
  --fixture /external/path/to/post_rope_qkv_mask.pt \
  --output /external/path/to/activation-benchmark.json \
  --dtype bfloat16 --backends triton dense_flash
```

文件为 `torch.save` 的张量字典，键为 `q,k,v,block_id,block_mask`；私有激活和逐次收据留在实验目录。fixture 的 dtype、形状、原始布局与 mask 会核对，输入指纹进入收据。

已有模型环境可将 `H3_CONFIG` 设为新 Triton 配置，继续原完整三臂 matrix 入口。算子作业与完整生成是两个独立资产，避免重复加载权重来测一个算子。

## 本地可复验的门槛

```bash
python -B -m unittest discover -s tests -v
python -B tools/j11/run.py --check
TRITON_INTERPRET=1 python -B -m unittest discover -s tests -p 'test_h3_triton_kernel.py' -v
H3_COMPILE_TRITON=1 python -B -m unittest discover -s tests -p 'test_h3_triton_kernel.py' -v
```

CPU 参考 smoke：

```bash
python -B -m tools.h3_author_compare.benchmark_kernels \
  --device cpu --output /external/path/to/cpu-reference.json
```

缺 CUDA 时默认 GPU 命令返回 `environment_blocked` 和 exit code 2，收据不生成 GPU 延迟或速度比。

本次硬件实现覆盖**已选 mask 的注意力执行和路由缓存**。有限候选 Z/U 组合、固定读者的分区更新、低维 RMS/Ada/SwiGLU 求值与 refresh 评分仍调用现有 PyTorch 路径。它们的成本已经保留在完整请求收据中，后续可据实测决定下一处融合范围。
