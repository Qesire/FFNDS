# 功能拓扑、恢复几何与原始40步重设计

2026-11-28。接续[当前方法的时间因果图](../method_causal_formalization/METHOD_AND_CAUSAL_GRAPH.md)，将研究对象收敛到缓存与恢复的接口，以及原始40步的真实读出边界。

## 阅读入口

| 对象 | 文件 |
|---|---|
| 核心判断、完整推导、机制新颖性与执行取舍 | [CORE_TOPOLOGY_AND_REDESIGN.md](CORE_TOPOLOGY_AND_REDESIGN.md) |
| C-only编码、decoded-P恢复、INT8／rank64、后续attention诊断 | [geometry/TOPOLOGY_GEOMETRY.md](geometry/TOPOLOGY_GEOMETRY.md) |
| 原始40的15/25专家段、双CFG、UniPC与完整预算 | [forty/CONTRACT_AND_COST.md](forty/CONTRACT_AND_COST.md) |
| 时间观测与guided输出多割线、DMD重合范围 | [temporal/REDESIGN.md](temporal/REDESIGN.md) |
| 可推进的机制、证据级别与验收对象 | [DECISION.json](DECISION.json) |
| 资产身份及本轮CPU复算 | [MANIFEST.json](MANIFEST.json) · [VERIFY_ALL.json](VERIFY_ALL.json) |

## 可执行复算

需要Python 3.11或更高版本以及NumPy。以下入口默认将计算结果写入临时目录，保留已提交证书；未调用GPU、模型或网络。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_all.py
```

也可用`--output-dir /absolute/output/path`保留复算JSON，或`--cal-assets /absolute/CAL_ASSETS.json`指定同格式的真实CAL小资产。默认使用本目录附带的三份冻结CAL字节，逐份校验SHA256后读取。

本轮计算分为真实CAL读取、真实形状与历史时间网格重算、合成数值代数证书。没有新Wan激活、完整模型forward、GPU计时、视频或评分。当前wide8192配置与既有试验结论继续保持原身份。

## 本轮决定

优先将低噪声attention的C编码与当前P恢复闭合；在同一C主码字预算下比较保留全部通道的INT8与rank64 BF16。原始40的逐层适配和整网guided输出旁路分别研究。后者已经有具体输入响应公式，但其相对于DMD/RFC的真实增量价值与新颖性保持开放。
