# BF16 wide8192 四步推理

这个入口只替换 Wan2.2-I2V-A14B 的 FFN，自注意力与交叉注意力都沿用原生实现。高噪声、低噪声专家各执行两步。每位专家在第一步存入各自 40 层的逐位置 BF16 锚点，第二步用 64 个固定探针校正读出。8192 是命中时每块最多处理的 token 行数。

## 准备运行目录

代码依赖原学校环境中的 `fourstep-wide8192-185220.zip` 检查点、LightX2V、模型和蒸馏权重、80 份逐层校准文件、输入图文和参考运行器。检查点提供 `exact_port.py`、`resident.py`、`q1_fused_post.py` 等冻结依赖。单独检出仓库可做离线接口测试。

将 `CHECKPOINT_RUNTIME` 指向解包后的原始 `runtime/`，将 `FFNDS_REPO` 指向本仓库。在一个空白的 Linux 作业目录中运行以下命令，保留原生成器和校验清单。

```sh
set -eu
cp -R "$CHECKPOINT_RUNTIME"/. .
sha256sum -c MANIFEST.sha256
mv MANIFEST.sha256 MANIFEST.reference.sha256
mv job.sh job.reference.sh
cp generate.py generate_reference.py
cp "$FFNDS_REPO"/tools/ffnds_fourstep/*.py .
sha256sum *.py *.json job.reference.sh UPLOAD.sha256 MANIFEST.reference.sha256 > MANIFEST.sha256
sha256sum -c MANIFEST.sha256
```

在已分配 A100 的原学校 Slurm 环境中，以该目录为工作目录执行 `python generate.py vbi_0392 --group wide8192`。入口沿用冻结运行器对分区、模型、输入、配置和源码的检查。可省略 `--variant wide8192`。

## 核对输出

默认组的记录在 `output/wide8192/vbi_0392.json`。核对 `counters` 中的 `variant=wide8192`、`tile_rows=8192`、`anchors=80` 和 `hits=80`。检查锚点直写是否全面生效时，再看 `anchor_direct=80`、`anchor_fallback=0`。源码或布局不匹配时可能回退到原生锚点写法。

同一个 `Experiment` 对象会复用端口。可在同一作业中通过 Python 跑配对对照。

```python
import torch
from generate import Experiment

with torch.inference_mode():
    exp = Experiment()
    wide = exp.run("vbi_0392")
    dense = exp.render("vbi_0392", "dense", method=None)
```

在仓库根目录运行 `python tests/test_fourstep_default.py` 可检查端口选择、状态重置和收据复用。测试使用替身，不加载模型。
