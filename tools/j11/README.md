# J11 · 四步联合恢复

Wan2.2-I2V-A14B 的入口是 [run.py](run.py)。单个进程按顺序处理请求，复用一个 FFN 端口，FFN 输入缓存分配时就使用 INT8。自注意力在高噪恢复步用 OUT-ABS，在低噪恢复步用中心化 OUT-D。只有后者的 128 维历史采用 INT8。完整分组方式见[方法定义](../../METHOD.md)。

## Wan2.2 图生视频

本目录包含两种缓存实现、三份冻结的注意力源码和精简的单方法运行入口。`binding.json` 记录源码版本、哈希与校准身份。这里的入口从[已测执行器](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/research/20261130/partial_int8_joint/runtime/combo_runtime.py)提取 J11 路径，直接调用原数值实现。它不负责实验排队、评分或三臂交错计时。历史数据的复核见[实验记录](../../evidence/README.md)。

**准备条件**　使用原学校 A100 作业环境、Python 3.11、原 LightX2V 和支持 `AuxRequest` 的 PyTorch / CUDA / Triton。`RUNTIME` 指向从已验证的 201500 / 206224 完整联合运行目录复制的独立工作副本，`FIT` 指向其配套校准目录。还需要模型与四步蒸馏权重、逐层 FFN 校准、输入图文和调度配置。

联合运行目录要保留 `generate.py`、`generate_reference.py`、`exact_port.py`、`resident.py`、`attention_P_k.npy` 及原有导入依赖，包括 `attention_joint_action.py`、`attention_defect_transport.py`、`run_attention_defect_transport.py`。只有单模块检查点时缺少这些依赖。仓库中 [source](source/) 的三份 `attention_*.py` 与 [FFN 目录](../ffnds_fourstep/) 的 `fourstep_anchor.py`、`fourstep_hit.py` 可用来核对运行目录内的同名文件。`u0_int8.py` 和 `d4_codec.py` 直接按仓库路径加载。

在仓库根目录执行以下命令。第一条只校验仓库内的七份冻结源码。第二条再检查运行目录、必要文件和 `FIT.sha256` 指纹。完整导入、显存和 GPU 算子在生成时才会验证。

```sh
python -B tools/j11/run.py --check
python -B tools/j11/run.py --check --runtime-dir "$RUNTIME" --fit-dir "$FIT"
python -B tools/j11/run.py --runtime-dir "$RUNTIME" --fit-dir "$FIT" \
  --source vbi_0392 --group j11_run1
```

指定新输出组以避免覆盖。可重复传入 `--source`。额外来源通过 `--cohort "$COHORT"` 注册，私有 JSON 的 `sources` 数组需带 `source_id`、`image_path` 绝对路径、`image_sha256`、`prompt`、`prompt_sha256`，种子为 42。

输出在 `$RUNTIME/output/j11_run1/`。每个源有视频、原记录和 `.full_method.json`。完整轨迹应为高高低低，两类算子各 80 次建锚和 80 次恢复。FFN 的 `exact_probe_hits` 应为 80、`anchor_fallback` 为 0，自注意力的 `native_probe_queries` 为 5,120，低噪历史编码和解码各 40 次。首次运行含编译与权重准备，不能用作稳态结果。

## Wan2.1 文生视频迁移

[wan21](wan21/) 保留同一 J11 方法的分段重校、生成和评估源码。单专家在第 0、2 步分别建锚。其 21×30×52 网格与 I2V 不同，必须重映射探针并重校两段参数。

在原 T2V 环境的独立副本中，将 `wan21/` 下的五份 Python 文件与 `source/u0_int8.py` 放在**同一目录**。`run_wan21_j11.py` 按相邻路径读取后者。还需该环境的 `run_wan21_distill_pair.py`、`transfer_calibration.py`、底层 FFN 与注意力模块、FlashAttention 2、Wan2.1-T2V-14B 及对应学生权重。重校目录应含 `PARAMS.json`、80 份逐层参数和 `attention.pt`。在该副本中可用以下命令检查重校版稳态运行。

```sh
python evaluate_recal.py steady --arm recal --out "$OUT" --cal "$CAL" \
  --base "$BASE" --checkpoint "$CHECKPOINT" --official "$OFFICIAL" --prompts "$PROMPTS"
```

[迁移实验与样本范围](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/reports/20261201/wan21-fourstep-methods/README.md) · [冻结源码与资产说明](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/reports/20261201/wan21-fourstep-methods/source/README.md)
