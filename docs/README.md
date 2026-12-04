# 方法、环境与技术文档

两种算子共同恢复的对象、各自的历史以及探针足以确定残差的条件见[统一推导](method/UNIFIED_RECOVERY.md)。Wan2.1 第三步怎样写入预测、第四步能重新拟合几维，见[compact 推导](method/WAN21_COMPACT.md)。

四步 FFNDS 的现行规范有三个独立入口。[方法定义](method/DEFINITION.md)给出各模型的算子、锚点与缓存合同，[数学推导](method/DERIVATION.md)给出有限差分、探针求解及误差项，[计算图](method/COMPUTATION_GRAPH.md)把它们定位到实际执行顺序。版本之间的速度、显存与质量比较见[成片证据](../research/20261201/methods/README.md)。

## 历史环境与实现记录

本目录按研究过程保留模型配置、运行器、算子实验和诊断记录。接手当前锚点版时，先从[接手说明](../research/agent_protocol/CURRENT_CONTEXT_PACKET.md)核对原生生成所需的权重、输入、CAL 包和运行回执，再按需要查阅历史环境。

- [模型与服务器配置](01_模型与服务器配置.md)、[环境与复现入口](02_环境与复现入口.md)和[环境快照](../environment/)记录当时的依赖与部署条件。
- [量化与 Hook 工具地图](03_量化与Hook工具地图.md)及[上游源码校对](08_上游源码校对_20261020.md)可用于追溯早期实现。
- 编号文档中的任务表、曾经的默认配置和待办对应各自阶段。查找后续裁定、正负结果和更新后的入口，见[研究导航](../research/RESEARCH_NAVIGATION.md)与[归档索引](../ARCHIVE.md)。
