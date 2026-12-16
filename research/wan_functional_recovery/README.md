# Wan 四步 FFN 功能恢复研究

分支：`research/wan-functional-recovery-20261216`。来源：主线 `9a28213` 的冻结 Wan 基线，以及 H3 研讨分支 `9543ce6` 中独立可迁移的数学分析。完整身份见 [SOURCE_LINEAGE.json](SOURCE_LINEAGE.json)。

## 核心方法

**保留原 FFN 恢复族，利用当前计算图提供的功能信息选择16维增益。** 原 selected 通道、逐位置 BF16 anchor、P64 观测、核与最终精确覆写保持；改变增益时核系数同时更新。

\[
C(g)=H^{-1}(T-Q_P\operatorname{diag}(g)V),\quad
\widehat Y(g)=B+Q\operatorname{diag}(g)V+\tfrac12KC(g).
\]

消去核系数后，cast 前的有限动作是

\[
\Delta\widehat Y=\Phi\operatorname{diag}(\Delta g)V,
\quad\Phi=(Q-\tfrac12KH^{-1}Q_P)_{P\leftarrow0}.
\]

这把研究问题明确为：在同一个已有恢复族中，当前 gate 和真实下游读取，能否比原 profile 更好地决定 g。原冻结 prepare 已确认拟合与输出 V 数值一致；实际精度边界、局部与全场秩的区别见 [METHOD.md](METHOD.md)。

## 实验结构

| 层次 | 实验 | 独立检验的变化 |
|---|---|---|
| 原生参照 | D4 | 原四步模型 |
| 方法基线 | W0 | 原 BF16 wide8192，80个 hit |
| 主实验1 | W1 | 80个 hit 以 gate→中心化→probe 白化的目标选择 g |
| 主实验2 | W2 | 其余78处 W0；两末层在 g0 到 gG 的四个位置，以非 P 教师行的真实 velocity 选 α |
| 归因诊断 | D1 | 固定动作下，量化输入历史经有效算子造成何种输出差 |
| 后续扩展 | D2 | 少量早层 next-reader 的付费离线观测 |

W2 的四候选为 α=[0,0.25,0.5,1]；训练行选优、留出行验证。沿一条固定增益线段，每行只需2×2 Gram 就能保留有限 LayerNorm 的分母与输出头作用。首版不会把一般16维搜索的17×17形式当成额外方法。

```mermaid
flowchart TD
  A["当前输入、BF16锚点、P64"] --> B["原恢复族：增益与核系数联动"]
  G["当前外门控"] --> C["W1：门后 profile 提议"]
  B --> C
  C -->|"只取两末层提议方向"| D["W2：四个固定候选"]
  B --> D
  H["真实 residual、head 与非P教师行"] --> E["训练行选择／留出行报告"]
  D --> E
  C --> F["原分块读出与P64覆写"]
  E --> F
```

W1 与 W2 是独立实验臂；图中的提议方向不代表 W2 继承 W1 在其它78层的改动。完整计算因果和状态生命周期见运行绑定文档。

## 阅读与执行入口

1. [METHOD.md](METHOD.md)：可动参数、精确消元、功能目标、有限候选及精度条件。
2. [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)：D4/W0/W1/W2 配对、先1来源再5来源、既有A6失败和判别条件。
3. [RUNTIME_BINDING.md](RUNTIME_BINDING.md)：学校原 runtime、数据生命周期、缺失的生产上下文和接入条件。
4. [工具 README](../../tools/wan_functional_recovery/README.md)：当前已实现的 NumPy 参考、三类 capture schema 与 CLI。
5. [pilot.json](../../configs/wan_functional_recovery/pilot.json)、[diagnostics.json](../../configs/wan_functional_recovery/diagnostics.json)：机器可读的固定范围。
6. [VERIFICATION.json](VERIFICATION.json)：本次实际验证记录；[ALGEBRA_ORACLE.json](ALGEBRA_ORACLE.json) 是提取后重新运行的合成代数验算。

## 当前完成度

方法重组、实验配置、参考函数与离线回放已建立。生产 W1/W2 的 gate/residual/head hook 为 **OPEN_BINDING**；当前没有本方法的新 GPU 计时、质量指标或生成视频。旧 [wide8192](../../tools/ffnds_fourstep/README.md) 与 [J11](../../tools/j11/README.md) 的生产源码和证据仍按原身份保留。

下一次真实执行依次完成：绑定学校原资产并复现 W0；在同输入上捕获 gate 与两处末层上下文；复核参考和原精度候选；接入 W1/W2 后生成同来源完整视频。详细步骤已有协议，不将 CPU 合成通过计为模型实验成功。
