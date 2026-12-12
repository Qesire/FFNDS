# FFNDS 仓库工作说明

从 [README](README.md)、[实验回顾](EXPERIMENTS.md)、[方法定义](METHOD.md) 和 [计算图](docs/method/COMPUTATION_GRAPH.md) 确认任务范围。机器可读入口为 [CURRENT_HANDOFF.json](research/CURRENT_HANDOFF.json)。

本仓库维护 BF16 `wide8192` 和联合恢复 `J11`。两者共用 FFN 建锚与命中实现。修改数值路径时核查两条路线的固定源码指纹与运行断言。保留旧结论的来源提交，避免把整理后的新入口直接当成旧计时的实测版本。Wan2.1 的 J11 迁移使用独立网格与重校参数。

按原始来源做配对，记录专家、步、层、种子、预热、计时边界及对照。局部拟合、成片误差、画质评分、人审和运行成本分别报告。实验结论、样本量或入口变更时，同步更新首页、交接记录与[证据](evidence/README.md)。模型、校准包、私有图文、原片及逐片收据保留在实验环境中。

提交前在根目录执行 `python -B -m unittest discover -s tests -v` 和 `python -B tools/j11/run.py --check`。可以设置 `FFNDS_HISTORY` 指向含两份原表提交的本地 Git 仓库，以追加逐项核对。
