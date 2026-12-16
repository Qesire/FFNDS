# Wan 功能恢复：运行绑定与数据生命周期

日期：2026-12-16。本文件描述新分支的可执行边界，不把数学参考当作模型适配完成。

## 1. 当前能执行什么

| 层级 | 当前资产 | 状态与限制 |
|---|---|---|
| 冻结源码 | main `9a282134fc7963ffafc2f7dc63f7061b28323ec7` 的 wide8192/J11 源码、文档与检查 | 仓库内可核验；没有替换原数值路径 |
| 数学参考 | `tools/wan_functional_recovery/` 与独立代数验算 | 支持合成检查、显式外部 capture 离线重放；具体命令以其 README 为准 |
| 原生产 W0/D4 | `tools/ffnds_fourstep/generate.py` 与原学校运行目录绑定 | 入口存在，依赖外部 runtime、权重、校准和图文；本会话未运行模型 |
| 原生产 J11 | `tools/j11/run.py`、binding.json 及原完整联合 runtime | 源码检查可执行；完整运行需要外部 FIT 与 runtime，不能由 `--check` 推断 GPU 可用 |
| W1/W2 生产接口 | 需要 block context、gate、真实末层 teacher 与 gain/候选回写适配 | **OPEN_BINDING**；没有可以直接生成新方法视频的完成适配 |
| D1/D2 数据 | 需要实际共同输入 capture、历史缓存或 next-reader teacher | 本地没有已验证的真实 capture；合成文件不充当实测数据 |

在本次工作树及其相邻工作区的检索中，没有找到原 `generate_reference.py`、`exact_port.py`、`resident.py`、`q1_fused_post.py`、原 FIT 清单或学校提交收据文件；权重/校准/私有图文也未确认存在。这个结论限定于已检查的当前环境，不判断学校存储是否丢失。

## 2. main、历史证据与真实执行目录

| 身份 | 用途 | 不能据此推断什么 |
|---|---|---|
| main `9a282134fc7963ffafc2f7dc63f7061b28323ec7` | 本独立分支的 43 份基线文件来源 | 当前整理入口曾直接产生所有历史计时 |
| main 历史 `edc58e8ae0faec743c50aeaa208527e3dfc95d9f` | 原提交、环境/权重 scope 等工程证据 | 当前账号配额、节点或路径仍有效 |
| research 历史 `285585b5353099bb2ea3c1ce46725c523660f3d3` | J11/联合实验原证据与固定文件出处 | 历史文档全部已随新 checkout 下载 |
| `fourstep-wide8192-185220.zip` | 原 W0 的冻结运行依赖 | 仅复制本仓库五个 fourstep 文件即可替代该检查点 |
| 已验证 201500/206224 完整运行目录 | J11 原联合运行与校准上下文 | 单个模块压缩包就是完整联合 runtime |

主线交接索引为 [CURRENT_HANDOFF.json](../CURRENT_HANDOFF.json)。H3 分支只提供此次推导的历史来源，新 Wan 分支不继承 H3 的运行依赖、模型配置、24 fps 或 warmup 后 23 次摊销假设。

## 3. W0 的生产依赖与调用边界

按 [原四步 README](../../tools/ffnds_fourstep/README.md)，必须在独立实验工作目录内展开原 checkpoint，校验 `MANIFEST.sha256`，保留原生成器为 `generate_reference.py`，再放入本仓库五份 fourstep Python 源码。还需原 LightX2V、Wan2.2-I2V-A14B 权重与四步学生权重、80 份逐层 FFN 校准、真实来源图文与原参考运行器。

调用链为：

1. `generate.py` 继承外部 `generate_reference.Experiment`，原参考运行器掌管模型、来源、调度、scope 和生成。
2. `fourstep_backend.make_port` 调用外部 `exact_port.make_port(scope, "fast512")`，安装 `make_hit(8192, reuse_base=True)`。`fast512` 是原源代码守卫所需标签，不代表本次改成 512 行执行。
3. `fourstep_anchor` 在真实模型布局、dtype、权重与 source hash 符合时直写 BF16 anchor；否则可能回退。它依赖原 `mm_weight`、`resident`、`exact_port`、`q1_fused_post` 的准确源码与调用身份。
4. `fourstep_hit` 当前只接收原恢复所需数据。W1 所需的 outer gate 与 W2 所需的 post-cross-attention residual/final-head context 尚未绑定到这条链。

在完整学校运行目录准备好、已获 A100 分配后，原已有命令是 `python generate.py vbi_0392 --group wide8192`。它运行 W0，不是 W1/W2。原 `Experiment.render(..., method=None)` 提供同配置 D4 对照。这里保留真实已有入口，不提供不存在的新策略 render 命令。

新 hook 应在原调用的上下文仍有效时读取 gate 与 residual，保留原 FFN 缓存、P 覆写与 attention。若更改 bind/hit 身份使 anchor 快路守卫失效，要在收据明确记录 `anchor_direct`/`anchor_fallback`；不能把回退的时间变化归因于新求解器。原 prefetched 权重可能复用 ring buffer；不能跨层保存裸权重指针后假定内容不变。

## 4. J11 的单独绑定

[J11 README](../../tools/j11/README.md) 要求从已验证的 201500/206224 **完整**联合目录复制独立 runtime，配合原 FIT 校准、模型/学生权重、图文与调度。必要文件包括 `generate.py`、`generate_reference.py`、`resident.py`、`exact_port.py`、三个联合 attention 驱动文件、`attention_P_k.npy`、`base.json`、`cohort.json` 及原数值模块。

冻结 FIT 清单 SHA256 是 `725e431a31b5bb339148ad8d09ca1d94f44053ea09d7baa3e77a84a0242a6cb1`。七份冻结源码及其指纹见 [binding.json](../../tools/j11/binding.json)。原 u0 INT8 路径检查 fourstep-hit 身份；不能把新 hit 原位替换后继续声称自己运行冻结 J11。新扩展若需要生产验证，应独立登记实验 binding，保留原 J11 作对照。

现有检查分两级：`python -B tools/j11/run.py --check` 只检查仓库源码；附上 `--runtime-dir` 与 `--fit-dir` 才检查外部必要文件和 FIT 身份。完整导入、CUDA kernel、显存和出片在真实生成时才验证。

原收据检查 HHLL、832×464×81、16 fps、seed42，FFN 80 anchors/80 hits/80 exact-probe hits、tile8192，anchor direct80/fallback0，以及 attention 160 sites/80 anchors/80 hits、低噪历史 encode/decode 各40。J11 运行器显式关闭 TF32。这些是该冻结路径的断言；新 capture 仍记录自己实际的 dtype 和 TF32 状态。

## 5. 学校集群：已有历史依据与本次准备

历史真实提交回执记录 `P107-A100 / competition / qos_p107-a100`，单张 `gpu:A100:1`。项目根为 `/public/home/scc/pb23061276/projects/wan-quant`，Python 路径为 `/public/home/scc/pb23061276/miniconda3/envs/hif4/bin/python3.11`。原 scope 记录 Python 3.11 与 PyTorch 2.10.0+cu128。这些是有来源的启动线索，不表示本次已连接集群或验证现行 quota。

证据来自历史 [SUBMITTED.json](https://github.com/Qesire/FFNDS/blob/edc58e8ae0faec743c50aeaa208527e3dfc95d9f/reports/20261114/g20_two_track_core/A_Q1_RESIDUAL/v1/evidence/SUBMITTED.json) 与 [scope.json](https://github.com/Qesire/FFNDS/blob/edc58e8ae0faec743c50aeaa208527e3dfc95d9f/reports/20261114/g20_two_track_core/A_Q1_RESIDUAL/v1/evidence/scope.json) 的既有核查记录；本分支没有新提交回执。`Students / qos_stu_medium_2gpu` 是另一个历史配置，不能默认覆盖实际提交证据。

执行前依次确认：当前 Slurm account/partition/QOS 与设备可见性；原 runtime/checkpoint 的清单与 hash；Python、torch/CUDA build、driver、Triton、LightX2V 以及实际 import 来源；模型与校准身份；私有来源清单与图文 hash；输出路径与可用显存。先用冻结 W0/D4 验证。不要将 H3 的安装 bootstrap、GPU 容量、内存/时限请求直接搬到 Wan，也不要在共享 hif4 环境盲目升级依赖。

## 6. Capture 的资产契约

公开仓库保存协议、schema、代码与合成例子。模型、校准、私有提示词/图片、真实张量、原片和逐片收据保留在实验环境中。下表是实际适配必须满足的语义契约；工具 README 的字段定义负责具体序列化，不以文档中的名字假造已存在文件。

| 分组 | 必须记录或能从已验证资产恢复的量 | 用途 |
|---|---|---|
| 身份 | schema/revision、源码和 checkpoint/weight/calibration hash、来源 ID/seed、capture ID、当前轨迹臂、专家/步/层、共同输入身份 | 区分同输入归因与自由轨迹比较 |
| 几何与数值 | N/D/r/P、原 grid/flatten 顺序、逻辑 token ID 与重排逆映射、P/H_train/H_held、dtype/cast 边界、TF32 | 保持原坐标和 probe 身份，复核实际数值路径 |
| W0/W1 局部恢复 | B_rows、Q_rows、K_rowsP、Q_P、H、T、fit 端 vd/vv、emit 端 v、g0、η、Y*_P，以及实际覆盖前/后输出 | 核验运行与冻结共同 V 准备路径的身份，再重放原 profile、新度量、核系数和 P 覆写 |
| W1 上下文 | 当前真实 gate；共享 gate 的实际确认或逐行 gate | 区分 GΠ 与 ΠG，选择正确小系统 |
| 非 P 诊断 | 当前 same-input 原生 FFN 在 H 的输出，以及 teacher 的生成阶段和来源 | 不把 anchor/基线预测当当前真值 |
| W2 上下文 | H 的 post-cross-attention X 或可核验充分统计、gate、真实 final LN/仿射/调制/ε/投影/bias、patch 映射、native velocity | 构造有限扰动 teacher、四候选选择、BF16 原生复核 |
| D1 | 原/解码 U_a 或明确 ε、A0/J/V/g、其它缓存身份、两种实际代码输出、exact-P sidecar | 验证有效算子及 cast 残差；大矩阵通过校准包引用避免重复存储 |
| D2 | 当前完整原生 FFN 或显式条件干预范围、下一个真实 reader、原 K/V/QK norm/RoPE/WO/调制、真实 target | 证明目标可获得，保持跨行与跨头作用 |

W1/W2 初始离线 capture 只需 P、少量 H 与相关方向/系数，不要求每个站点保存完整 N×D 激活。需要全场 teacher 的 D2 单独标记捕获预算。所有 teacher 都声明 `current-full`、`current-selected-rows`、`conditional-intervention` 或 `surrogate` 等实际范围；不因文件名含 teacher 就当原生真值。

### 6.1 冻结 fit/emit 的共同 V 与适配边界

[原 fourstep_hit](../../tools/ffnds_fourstep/fourstep_hit.py) 的 gain/coeff 拟合使用 `t["vd"]`，正规方程使用预存 `t["vv"]`；最终读出使用 `gain.float()[:,None] * t["v"]`。已核对冻结 [exact_port.py](https://github.com/Qesire/FFNDS/blob/285585b5353099bb2ea3c1ce46725c523660f3d3/research/20261130/partial_int8_joint/evidence/implementation_source/exact_port.py) 的准备代码：`t['vd']=t['v'].double()`，`t['vv']=t['vd'] @ t['vd'].T`。该文件 SHA256 为 `dde8a2b4eff670c4e59c68f9b45ac5ad2139a1218e5221053e4abaeb383e8c43`，与 [anchor 守卫](../../tools/ffnds_fourstep/fourstep_anchor.py) 的 exact_port 身份匹配。

因此，冻结准备路径中 fit/emit 的共同 V 和 `vv` 的构造已得到源码确证；它们不再是本分支未决的数学前提。真实 capture 仍记录三者的值或可核验资产引用、shape/dtype/layout/hash，用来确认实际运行使用了这条冻结准备路径，且没有替换校准准备、cast 或 Gram 构造。数值复核保留 `vd` 与提升精度后 `v` 的差，以及 `vv` 按原精度/运算方式重算的差。W0 忠实重放优先使用原捕获的 `vv`，不把重新选择的 Gram 运算路径无声替代原路径。

以下分离写法用于未来修改准备流程时界定适用范围。记 fit 输出方向为 V_f=vd、emit 输出方向为 V_e=v。在固定 g、忽略运行 cast 的实数模型中，候选一般为

\[
\widehat Y(g)=B+Q\operatorname{diag}(g)V_e
+\eta KH^{-1}(T-Q_P\operatorname{diag}(g)V_f).
\]

因此候选差为

\[
\Delta\widehat Y
=Q\operatorname{diag}(\Delta g)V_e
-\eta KH^{-1}Q_P\operatorname{diag}(\Delta g)V_f.
\]

最终 P 行仍置零。冻结 prepare 满足 V_f=V_e 的共同实数 V 表示，因而可以合成 `(Q−ηKH⁻¹Q_P)diag(Δg)V`，raw-FFN 差矩阵 rank≤16 有该冻结源码为依据。若未来改变 prepare 使两者不同，一般粗上界变为 rank≤32，虽然可调参数仍只有16个；若近似忽略差异，需报告 mismatch。若改变 `vv` 的构造，也必须重新说明 profile 目标与实际正规方程的关系。

当前数学参考采用与冻结 prepare 一致的共同 V 显式模型；真实适配核验该身份。W2 固定一条线段后，每行使用基态和该线段方向的 2×2 finite-LN Gram。未来若改成分离 fit/emit，2×2 表示仍成立，但方向必须按实际关系重建。这里的源码确证没有消除 FP32/BF16 gain/coeff/readout/out 舍入：rank≤16 仍限定于实数、cast 前的表示，真实输出须独立复核。

## 7. 生命周期与计算因果

| 生命周期 | 状态及持有边界 | 新方法读取与释放规则 |
|---|---|---|
| 模型/校准加载 | 原权重、A0/J/L/V、selected、P 与固定核参数 | 绑定哈希；不跨 prefetched 层复用未持有的权重 buffer |
| 每请求 | 来源条件、四步时间、原 grid、输出配置 | 原模型身份和 token 坐标随完整请求保存 |
| 步 0/2 每层建锚 | U_a、selected 预激活、Y_a 及原 BF16 缓存 | 当前专家保存到下一次 hit；新动作不修改 anchor 数值 |
| 步 1/3 当前层到 FFN | post-cross-attention X、LN/Ada 后 U、outer gate G | W1 读取 G；W2 仅两处末层捕获 H 的 X/G/head context；不从舍入 U 反推 X |
| 当前 hit | selected/W1/GELU、B/Q/K、当前 P64 原生 truth、g0/C(g0) | 复用构造比较 gG/候选；改变 g 就更新 C；最后保持 P 覆写 |
| W2 当前末层 | 额外 H_train 原生 FFN 与 head teacher，H_held 诊断 teacher | 先固定 ID，再计算真值；H_held 不进入选择；额外开销逐项计时 |
| 命中结束 | 选定输出进入原 gate/residual/head/scheduler | 临时候选和 teacher 可释放；只导出必要 capture/收据，下一层重新绑定上下文 |
| 请求结束 | 完整视频、来源配对指标、计时与计数 | 保存环境外结果与内容指纹；不得以离线 teacher 的预算冒充部署成本 |

每个专家只有一次 hit 可摊销新准备工作；不能借用 H3 的多次后续调用估计 Wan 的成本。可缓存的时间/条件子图，也须先确认原 runtime 是否已经缓存。

## 8. 从 OPEN_BINDING 到真实实验的验收

生产适配完成至少需要：真实 scope 和校准已通过检查；新增 gate/X/head 读取发生在正确生命周期；原 W0 重放与生产输出在登记容差内一致；P64 逻辑身份及最终覆写保持；W1 80 处/W2 两处范围得到收据验证；真实 H_train/H_held teacher 和原生候选重算通过；anchor 快路计数没有未解释变化；完整请求真实运行并保存视频与收据。

缺失项应在结果中记录为不可用及其原因，不写 0 误差/0 时间占位。仅通过代数测试、NPZ 解析或源码 hash，不将状态提升为模型已适配。详细实验顺序见 [EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md)，离线实际命令见 [工具 README](../../tools/wan_functional_recovery/README.md)。
