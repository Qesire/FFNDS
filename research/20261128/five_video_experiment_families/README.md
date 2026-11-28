# 五视频实验族与可复用资产树

研究日期：2026-11-28。证据基线：`8ddfeeab7e531249b662c72fb7987368d933aa6c`。本包建立实验目录、不可变请求、依赖图、离线数学 producer 和验收入口。新增真实 CAL 采集、GPU 作业、模型前向、成片与指标均为 **0**；目标设备 adapter 和运行身份接通后，才能执行视频族。

**一个实验族是一份方法 recipe × 固定五个独立来源 × seed42，即五条质量原片。** 多个族组成比较组；同一参考片、输入和静态资产只保留一份。主目录包含12族、60个视频槽位；核验五条既有D4参考后需要新增55条。三个条件扩展族另有15个槽位。该目录按依赖分阶段推进，不表示一次提交全部实验。

## 1. 研究问题和实验族

### 四步：编码方式与恢复接口的2×2比较

当前参考为 BF16 wide8192＋high OUT-ABS＋low mass-centered OUT-D。wide8192 指FFN tile行数；模型宽度仍为5120，attention为40头×128维。

| family_id | 五条原片的处理 | 要回答的问题 |
|---|---|---|
| `d4_frozen_reference` | 当前冻结方法；优先核验旧原片复用 | 统一质量参照；新计时另跑完整请求 |
| `d4_c64_sidecar` | C128→C64 BF16；P底座保留精确C_P | rank压缩在精确P旁路下的表现 |
| `d4_c64_decoded` | 同一basis和码字；P底座读取解码C_P | 恢复器观察到压缩缺陷后的变化 |
| `d4_c128i8_sidecar` | C128 INT8；精确C_P旁路 | 保留坐标、降低精度的表现 |
| `d4_c128i8_decoded` | 相同INT8格式；P底座统一解码 | INT8缺陷是否被当前P教师有效修正 |

四个候选族共20条新片，同时服务两个比较组：同codec比较P接口；同P接口比较codec。C64与INT8主码字均为每token/head 128字节，basis、scale、A31、rho、精确P旁路分别计账。A31 BF16、rho FP32、当前原生P64教师、P覆写、alpha=6.4、惩罚截距、FFN、高噪attention和原图执行顺序全部固定。

局部机制回放固定同一个当前输入与教师。闭环视频中每族沿自己的状态查询教师，不能从别族借用P标签。方法结构、取舍和真实GPU接口见 [D4_EXECUTION.md](contracts/D4_EXECUTION.md)。

### 原始40步：逐层长复用与整网响应分别比较

原始40使用原权重、双CFG=3.5、15H＋25L和原生二阶UniPC，建立自己的Dense参考和运行身份。D4参考、D4 CAL、D4蒸馏权重不代替这些对象。

| family_id | 每源执行 | 比较用途 |
|---|---|---|
| `n40_dense` | 40完整步，80次CFG分支求值 | 五条共同质量参考；保留Dense轨迹 |
| `n40_layer_w4_host` | 11个原生anchor步、29个逐层hit步 | 当前逐层机制向长轨迹迁移的起点 |
| `n40_layer_w8_host` | 6个anchor、34个逐层hit；等待W4稳定性门 | 同状态格式、同驻留策略下增加复用长度 |
| `n40_flow_hold_s18` | 18完整步＋22预测步；保持最近guided输出 | 同调用预算的最小预测对照 |
| `n40_flow_vgen_s18` | 相同S18；历史输出的低秩生成算子 | 历史输出动力学对照 |
| `n40_flow_scalar_s18` | 相同S18；输入变化幅度＋历史输出方向 | 当前输入幅度的增量作用 |
| `n40_flow_ms_r2_s18` | 相同S18；当前输入方向的rank2多割线响应 | 输入方向能否提供额外预测信息 |

逐层W4/W8都仍执行40个网络步、80次分支调用；节省来自层内替代。两族固定无损host cache＋有界GPU层暂存，以保持比较因素单一。双CFG主体状态约90.79GiB，实际host、pinned memory、权重和workspace须预检；传输进入完整请求计时。

四个整网预测族都使用最近四个同expert原生输入输出对，S18每源36次原生分支求值；其余22步在guided输出接口预测。所有预测器共用原生调用表，预测值不进入原生历史，专家切换隔离预测器状态，UniPC按原生规则继续。vgen/scalar是明确的数学对照，不标为其他论文的官方复现。公式、截断和退化见 [NATIVE40_PREDICTORS.md](contracts/NATIVE40_PREDICTORS.md)。

### 条件扩展

| family_id | 唯一扩展因素 | 启动依据 |
|---|---|---|
| `n40_flow_ms_r3_s18` | 同四点历史，秩上限2→3 | S18质量与同窗口方向机制通过 |
| `n40_flow_vgen_s14` | 原生完整步18→14 | 与下一族成对执行 |
| `n40_flow_ms_r2_s14` | 同S14下保留输入方向响应 | S18筛查后进行预算压力比较 |

`d4_c64_decoded_tail` 仅保留为未实例化研究槽：其CAL目标、优化器和部署舍入验收尚需冻结，未混入已列族与视频预算。

## 2. 五源与CAL

| 顺序 | 来源 | 独立簇 | 输入主题 |
|---|---|---|---|
| 1 | `vbi_0632` | C00066 | 壁炉火焰 |
| 2 | `vbi_0016` | C00031 | 蓝白烟雾 |
| 3 | `vbi_1095` | C00012 | 打蛋 |
| 4 | `vbi_0440` | C00170 | 画架与绘画 |
| 5 | `vbi_0616` | C00166 | 山脉与天空 |

全部832×464、81帧、16fps、seed42，图像与完整prompt以SHA绑定。主题只说明来源，不能代替prompt。它们已在先前评测中使用，本轮是五源开发辨析；不标为未见确认集。CAL独立固定为 `vbi_0032 / vbi_0304 / vbi_0456`。basis只在CAL上拟合；五源分数和诊断不进入训练。

公共身份在 [COHORT.json](protocol/COHORT.json)，旧参考片的MP4/RGB指纹与相对路径在 [RUNTIME_BINDINGS.json](RUNTIME_BINDINGS.json)。真实图像路径和prompt从运行环境原catalog解析，`bind-inputs`先逐项验证。

## 3. 资产树怎样减少重复工作

```mermaid
flowchart TD
    A[五源身份与三源CAL] --> B[D4共享采集]
    A --> C[Native40 Dense五片]
    B --> D[C64公共基与P/H面板]
    D --> E[D4四族二十片]
    C --> F[Dense离线轨迹]
    A --> G[Native40闭环各族]
    G --> H[各族自身窗口与教师]
    F --> I[离线比较]
    H --> I
    E --> J[五源评分与筛查]
    G --> J
    J --> K[入选族完整请求计时]
```

箭头表示资产依赖，Dense离线轨迹不作为候选在线输入。完整机器图在 [ASSET_TREE.json](ASSET_TREE.json)，包含生产者、依赖、路径、reuse边界和验收节点。按选中族materialize时自动剪掉无关资产；单独INT8无需等待C64基，整网响应无需等待逐层CAL和90.79GiB缓存准备。

共享对象有四类：

1. **输入与参考。** 同一图像、prompt、seed和几何身份只解析一次；五条D4参考核验后复用；Native40 Dense五条只生成一次。参考评分按视频与指标身份缓存。
2. **D4静态编译。** 三CAL一次采集全行未居中C二阶矩，编译一份C64 basis给两种P接口使用。INT8 scale从完整原始128-token组产生，抽样P/H不重新估scale。
3. **轻量诊断。** D4同背景P64＋H448面板可被四族回放；Native40 Dense保留41个latent和40个guided输出，五源FP32主体约3.058GiB。各候选自身轨迹另存，禁止把共享Dense标签灌入候选闭环。
4. **研究生成吞吐。** 在prefix恢复验收通过后，D4四族同源共享steps0–2，只分叉step3，五源去噪调用由80变35。四个codec构建、20次VAE/写片和状态恢复仍要执行并计账。该路径不提供正式整片延迟或自然生产布局峰值。

详细shape、dtype、时点、ownership、哈希和失效条件见 [ASSET_CONTRACTS.md](contracts/ASSET_CONTRACTS.md)。不默认保存全层QKV或N²attention矩阵。

## 4. 推进顺序与成本账

| 阶段 | 本阶段质量原片 | 前置条件 | 可共享内容 |
|---|---:|---|---|
| D0 | 5条参考，优先复用 | 原片及方法/输入身份核验 | 所有D4比较组 |
| D1 | 4族×5＝20条新片 | C-only/P接口验收；C64真实CAL基 | 一个CAL采集与公共基；同背景面板 |
| N0 | Dense40×5＝5条新片 | 原权重、CFG、调度、solver新绑定 | 所有native40比较与离线轨迹 |
| N1-flow | 4族×5＝20条新片 | guided接口及四预测器验收 | 同调用表；同窗口cross-replay |
| N1-layer | W4×5＝5条新片 | 原始40逐层CAL、生命周期、host/staging验收 | W8沿用同CAL与状态格式 |
| N2-layer | W8×5＝5条新片 | W4质量/稳定性/资源筛查通过 | 不重建另一套lossy codec |
| 扩展 | 3族×5＝15条新片 | S18质量和方向机制筛查 | 已有模型、CAL、Dense参考 |

主目录最多60条质量原片身份；五条D4参考可复用时新增55条。档案缺失可选fresh render，此时新增60条。阶段可以独立选取，失败族保留结果，不因某层内路线阻塞整网路线。

五条是**每族的规范质量输出数**，不隐去其他计算：D4 CAL与DEV面板另有采集账；主S18诊断是4个history owner×5源×3步＝60个teacher窗口，双CFG另120次原生分支求值，得到240个同窗口交叉误差。扩展每个新增owner的三点诊断另30次分支。若十个主候选全通过质量筛查，首轮正式计时还需50个candidate＋50个fresh-reference完整请求；实际只对入选族执行。预热、失败重试和最终contender重复另记。

## 5. 判别规则与验收

[METRIC_POLICY.json](protocol/METRIC_POLICY.json) 冻结本轮工程容忍值，五源逐项列出七维VBench分数、配对差值和来源极值，不合成总分。主要五维均值损失上限为1个百分点，成像/美学最差单源为3个百分点；这些是研究筛查值，不能解释成已证明的感知等价界限。动作缺失、持续冻结或结构崩坏单独审片，缺来源或缺身份保持INCONCLUSIVE。

D4机制在同输入下比较恢复后非P缺陷和实际block tail；两个codec分别报告P接口效应。Native40方向机制在每个owner自身的固定窗口内，给四预测器完全相同的当前输入和四对原生历史，再比较共同teacher。先对每源12个窗口等权聚合，再以五个来源判断；不能把60个窗口或若干层当成60个独立视频。

正式速度使用同allocation、同source、同初始噪声的fresh完整请求，包含VAE和视频保存；同步边界、GPU step、峰值、cache-owned字节、host/pinned和传输分别记录。质量采集、prefix fork和历史秒数不替代此计时。screen用于控制下一阶段，不自动改变冻结默认方法。

## 6. 可直接执行的本地工具

从仓库根目录运行；示例 `/absolute/...` 由执行环境指定，工具不会提交GPU作业。

```bash
python research/20261128/five_video_experiment_families/tools/plan.py validate

python research/20261128/five_video_experiment_families/tools/plan.py materialize \
  --out /absolute/runs/d4_codec_dev5_v1 \
  --family d4_c64_sidecar --family d4_c64_decoded \
  --family d4_c128i8_sidecar --family d4_c128i8_decoded \
  --include-timing
```

命令自动带上五条D4参考、选中族的请求、静态资产依赖、目录与receipt模板。需要fresh reference时加 `--d4-reference render`；安全fork验收通过后可在新的run目录选择 `--quality-mode prefix-fork`。同一run目录改变selection、protocol或执行模式会被拒绝。

```bash
python research/20261128/five_video_experiment_families/tools/plan.py materialize \
  --out /absolute/runs/native40_flow_dev5_v1 \
  --family n40_flow_hold_s18 --family n40_flow_vgen_s18 \
  --family n40_flow_scalar_s18 --family n40_flow_ms_r2_s18

python research/20261128/five_video_experiment_families/tools/plan.py bind-inputs \
  --catalog /absolute/original_private_sources.json \
  --out /absolute/runs/native40_flow_dev5_v1/runtime_private/RESOLVED_INPUTS.json

python research/20261128/five_video_experiment_families/tools/plan.py status \
  --root /absolute/runs/native40_flow_dev5_v1
```

`status`先核验实际文件SHA，再沿依赖顺序判断usable；验收与screen还要求明确PASS。它报告可交给相应producer的任务，不冒充GPU调度器，也不会给缺adapter的族填虚构结果。额外选择S14会保留两条压力对照及四个S18前置族；选择W8会带上W4和Dense。

真实CAL统计到位后，离线basis编译器可运行：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
python research/20261128/five_video_experiment_families/builders/compile_c64.py \
  --input-manifest /absolute/cal_capture/STATS_MANIFEST.json \
  --output-dir /absolute/assets/cal_c128_raw_svd64
```

已实现且有CPU验收的是planner、身份/依赖检查和C64离线编译；模型采集、C-only CUDA、safe fork、native40长生命周期与guided-flow GPU接口仍按 [RUNTIME_CONTRACTS.md](contracts/RUNTIME_CONTRACTS.md) 接入。离线编译器拒绝DEV混入、缺层或synthetic冒充真实CAL。验收回执同时记录当前源码hash与0GPU/0视频的证据范围。

## 7. 文件入口与版本规则

| 入口 | 用途 |
|---|---|
| `protocol/SUITE.json` | 族、比较组、资产生产者与冻结身份的主注册表 |
| `families/<family_id>/SPEC.json` | 单族方法结构、依赖和5源 |
| `families/<family_id>/VIDEO_SLOTS.json` | 五条规范质量原片的槽位；当前均未生成 |
| `ASSET_TREE.json` | 主目录完整依赖图与成本预算 |
| `tools/plan.py` | 校验、裁剪依赖、生成请求/目录、断点状态、五源数字汇总 |
| `builders/compile_c64.py` | 真实CAL全行二阶矩→C64 basis的可执行CPU producer |
| `contracts/` | 坐标、张量、时间、ownership、预测器及目标设备验收 |
| `RUNTIME_AND_REUSE_AUDIT.md` | 真实已有代码接口与复用证据 |

`fourstep_design.md`、`native40_design.md`及相应源JSON保留设计依据；最终执行以生成的SUITE、单族SPEC、绑定的contracts与METRIC_POLICY为准。源设计中的建议阈值不覆盖冻结policy。对方法、调度、数据、CAL、dtype或数值路径的修改需新版本和新请求身份；原结果不原址覆盖。
