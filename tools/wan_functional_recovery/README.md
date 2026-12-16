# Wan 功能恢复的数学参考与 capture 回放

这里实现 W1 的增益拟合、W2 的有限候选求值和 D1 的历史误差归因。输入是显式数组，计算使用 NumPy Float64。生产模型的 gate/residual/head hook 仍为 **OPEN_BINDING**；本工具不加载 Wan、不提交 Slurm 任务，也不生成视频。

## 执行

从仓库根目录运行。使用独立的 CPU 参考环境安装 [requirements.txt](requirements.txt)，不要求更改学校的原推理环境。

```sh
python -m pip install -r tools/wan_functional_recovery/requirements.txt
python -B -m tools.wan_functional_recovery.cli demo --output /tmp/wan-functional-demo
python -B -m tools.wan_functional_recovery.cli replay \
  --bundle /tmp/wan-functional-demo/capture_terminal \
  --output /tmp/wan-terminal-replay.json
python -B -m unittest discover -s tests -v
python -B tools/j11/run.py --check
```

`demo` 要求一个尚不存在的输出目录；`replay` 要求一个尚不存在的 JSON 输出文件。更换路径可再次执行，工具不会覆盖已有结果。`demo` 生成三种小型合成 capture 并走同一回放路径，终端真值专门构造在 α=0.5；选中它只证明接口和数学一致，不是 Wan 实验结果。

每个 bundle 包含 `metadata.json` 和 `arrays.npz`。NPZ 使用 `allow_pickle=False` 读取。输出同时记录声明的来源、两个输入文件的 SHA256、NumPy 版本与 `float64_reference_replay` 证据等级。声明 `native_capture` 本身不证明模型或来源已通过核查。

## 元数据

所有类型必须包含以下字段：

```json
{
  "schema": "wan_functional_capture_v1",
  "kind": "terminal",
  "origin": "native_capture",
  "capture_id": "replace-with-external-capture-id",
  "source_id": "replace-with-source-id",
  "model_input_id": "replace-with-common-input-hash",
  "teacher_scope": "current-selected-rows",
  "eta": 0.5,
  "ln_epsilon": 0.000001
}
```

`kind` 为 `profile`、`terminal` 或 `history`；`origin` 为 `synthetic` 或 `native_capture`。以上 epsilon 是格式示例，真实数据必须采用捕获层的原值。实际 capture 还应保存源码/权重/校准身份、专家/步/层、原网格及展平约定、时间/种子、原dtype/cast与TF32状态；`terminal` 记录用于产生 `gain_gate` 的 profile capture 身份。详细语义见 [RUNTIME_BINDING.md](../../research/wan_functional_recovery/RUNTIME_BINDING.md)。本 CLI 不代替这些生产身份检查。

以下以 P 表示原探针数、r 表示增益维度、D 表示残差宽度、H 表示观测行数、O 表示输出头宽度。实际主实验 P=64、r=16、D=5120。合成示例使用更小的形状。

## W1：profile 数组

| NPZ 字段 | 形状 | 含义 |
|---|---|---|
| `qp` | P×r | 原当前 P 增益特征 |
| `target` | P×D | 原生 FFN(P) 减恢复底座 B_P |
| `basis_fit` | r×D | 实际 `t['vd']` 的值 |
| `h` | P×P | 原 SPD probe system |
| `gain0` | r | 原运行器所得 W0 gain |
| `gate` | D 或 P×D | 当前真实 FFN outer gate |
| `basis_emit`，可选 | r×D | 实际 `t['v']`，用于检查两基底关系 |
| `basis_gram`，可选 | r×r | 实际 `t['vv']`，用于检查拟合 Gram |

`fit_profile_gain` 先逐行门控与中心化，再按 H 的 Cholesky 白化。它以 `gain0` 为起点做最小增量最小二乘，保留新设计零空间中的旧解。结果包含数值秩、奇异值、拟合前后损失及正规残差。`raw_real_reference` 是基于给定数组重新求得的实数参考，不冒充生产 W0 的逐位复现。

当前显式设计矩阵适用于离线正确性参考；生产可对共享 gate 使用16×16 Hadamard Gram，或对逐行 gate 累积小系统。性能不能按这个 NumPy 原型估算。

## W2：terminal 数组

| NPZ 字段 | 形状 | 含义 |
|---|---|---|
| `state0` | H×D | W0 FFN 写回 residual 后、final LN 前的当前状态 |
| `q_rows`、`k_rows` | H×r、H×P | 相同输入下的原恢复特征与到 P 的核 |
| `qp`、`h` | P×r、P×P | 同一 hit 的拟合特征与 system |
| `basis_fit`、`basis_emit` | r×D | 分别对应 vd 与 v |
| `gain0`、`gain_gate` | r | 原增益与同输入门后 profile 提议 |
| `outer_gate` | D 或 H×D | FFN 外门控 |
| `head_scale`、`head_shift` | D 或 H×D | final LN 后组合仿射，见下文 |
| `head_weight`、`head_bias` | O×D、O | PyTorch Linear 存储约定 |
| `truth` | H×O | 同当前输入原生 FFN 行经过原 head 的 velocity |
| `logical_token_ids` | H 个整数 | 原展平网格中的 token ID |
| `probe_ids` | P 个整数 | 原 P 的逻辑 token ID |
| `train_rows`、`heldout_rows` | 一维整数 | 上述 H 行中的局部索引，互不相交 |

H 的全部逻辑 token 均须与 P 分离。只对 `train_rows` 选择 α，`heldout_rows` 只报告。首轮实际预算是16 train+16 held，但 CLI 允许更小的合成/诊断数据，不将其自动登记为正式试验。

若原 head 为 `Linear((LN(z) * (1+s)) + t)`，且 LN 自带仿射 γ、β，则传入 `head_scale=γ*(1+s)`、`head_shift=β*(1+s)+t`。没有 LN 仿射时 γ=1、β=0。必须沿用实际的 ε、时间调制和 patch 行映射。

回放先计算完整联动方向

\[
E=Q_H\operatorname{diag}(g_G-g_0)V_e
-\eta K_{HP}H^{-1}Q_P\operatorname{diag}(g_G-g_0)V_f.
\]

再用 `state0 + α*(E*outer_gate)` 生成每行2×2 finite-LN/head Gram，比较固定 α=[0,0.25,0.5,1]，精确平局取最小 α。冻结 `prepare` 已确证 `vd=v.double()`；分开输入也允许诊断修改过的准备过程。

`state0` 应与参考方向使用相容的 cast 前定义，或明确记录采用了实际舍入 W0 状态所产生的近似。该线段表示保持有限 LN 分母，但不模拟原 gain/coeff cast、分块 GEMM 与最终 BF16 copy；输出始终标记 `native_candidate_recheck=NOT_PERFORMED_BY_REFERENCE_REPLAY`。上线时 α=0直接复用原输出与系数，选中其它 α 后须按原路径复核。

## D1：history 数组

| NPZ 字段 | 形状 | 含义 |
|---|---|---|
| `epsilon` | N_h×D | 解码 anchor 输入减原 anchor 输入 |
| `a0`、`jmap` | D×D、D×r | 原底座线性算子与输入特征映射 |
| `gain`、`basis_emit` | r、r×D | 固定增益与发射基底 |
| `protected_rows`，可选 | 一维整数 | 当前 capture 内受精确 P 覆写保护的局部行 |
| `gate`，可选 | D 或 N_h×D | 功能误差的外门控 |
| `actual_output_delta`，可选 | N_h×D | 共同当前输入、仅切换历史所得实际差 |
| `delta_du_fp32`、`delta_dub`，可选 | N_h×D | 压缩与原路径的实际 FP32/BF16 差分操作数之差 |

第一条参考是 `-epsilon @ (A0-J diag(g)V)`。若提供两个实际操作数差，还会报告它们解释的部分以及剩余误差；后续 GEMM、feature 与 copy 舍入仍留在残差中。gain/核系数因策略变化而改变的实验超出这项固定动作归因。

## 文件与证据

- [reference.py](reference.py)：独立数组函数；`build_gain_family` 明确采用共同 V 假设，`gain_line_delta` 支持分离 fit/emit V。
- [cli.py](cli.py)：三类外部数据回放及合成接口示例。
- [测试](../../tests/test_wan_functional_recovery.py)：独立方程、直接 LN/head 路径及选择隔离。
- [核心方法](../../research/wan_functional_recovery/METHOD.md)、[实验方案](../../research/wan_functional_recovery/EXPERIMENT_PLAN.md)：方法定义与真实实验门槛。

真实 capture、模型、校准与视频留在实验存储；公开仓库只提交代码、协议与验证摘要。
