# 实验族的执行入口与资产复用审计

2026-11-28。按 research-implementation skill 核对真实数据流、配置字段、输入身份和当前状态生命周期。证据提交为 `8ddfeeab7e531249b662c72fb7987368d933aa6c`。本轮只读取源码与已发布实验收据，没有模型前向、GPU运行或作业提交。

## 1. 可直接沿用的五个独立来源

当前五源 pilot 已固定以下顺序，全部 seed=42、832×464、81帧、16fps：

| 来源 | 独立cluster | 输入主题 | 原筛选依据 |
|---|---|---|---|
| vbi_0632 | C00066 | 壁炉火焰 | 原50源自然组的成像质量尾部 |
| vbi_0016 | C00031 | 暗背景中的蓝白烟雾 | 原50源场景组成像质量尾部 |
| vbi_1095 | C00012 | 打蛋与流动的蛋液 | 原50源主体组成像质量尾部 |
| vbi_0440 | C00170 | 画架旁的云天绘画 | 明显绝对运动幅度差 |
| vbi_0616 | C00166 | 山脉与天空 | 最终latent对Dense距离接近中位数 |

输入主题仅由公开image_name说明，不能代替原prompt。`COHORT_50_PUBLIC.json` 明确隐去了 `prompt` 和 `image_path`，保留了二者的SHA、cluster、seed与来源身份。执行器必须从原私有catalog/cohort取得真实prompt和图像路径，验证字节；不能根据图片名补写prompt。

这些来源已经经历50源评价及12个pilot变体，当前实验角色应标为 **DEVELOPMENT_REUSED**。原50源冻结时的 `prior_exposure=false` 只属于当时的选择记录，不应照搬为本轮未见评测集声明。

对应输入hash与15个旧参考片（Dense/wide8192/centered各5条）的MP4、RGB指纹和相对路径，已完整写入 `RUNTIME_BINDINGS.json`。

### 1.1 真实可复用的固定身份

- 原生成job：`206224`；`runs.json` SHA256：`83d930ff0498db91d8facd66b0108e020afe7a40e4dbfd3339f13e252a028a9f`。
- 私有完整cohort SHA256：`b49634f7e39eff8b76ffb6130129dd6316606f9ed703c8b13eab2d0a2333289f`。
- 冻结D4方法绑定：`14bfc12b6bbfe6681cfc86f5e1013b9b10a0dc5708ceca5c5ad773d1a604b9a2`。
- 既有VBench scope：`bf008598e5183cf6b0c88a08f8b525b6341acc65e890b4bb620562883654de1d`。
- 原片相对路径采用 `videos/<source_id>/<dense|wide8192|centered>.mp4`；真实物理归档根目录须由执行环境绑定，本轮未验证其当前可达性。

旧D4原片可以作为同身份质量参照。原始40使用不同权重／调度，其Dense参考必须重新建立；当前D4原片不承担native40参考的角色。旧墙钟记录也不能替代本轮同设备、同进程边界下的新计时。

## 2. 现有入口真正接受什么

### 通用四步入口

```bash
python -m ffnds_optim.run --config PROFILE.json --describe
```

该命令只解析配置，不加载模型。生成模式还接受：

```text
--runtime-dir PATH
--fit-dir PATH
--binding PATH
--manifest PATH
--source SOURCE_ID        可重复
--group RELATIVE_GROUP
```

`OptimizedRuntime` 会读取固定运行源码、FIT、native backend及模型来源指纹；加载旧 `Experiment`；核查完整prompt/image hash、绝对输入路径和seed；最后要求专家执行序列为 `[0,0,1,1]`。它是当前四步执行入口。

配置对象 `OptimizationConfig` 有18个真实字段，完整默认值见JSON。重要限制为：

- `attention_code_dtype` 目前只接受 `bfloat16`、`float32`；没有 INT8 attention 字段。
- `attention_basis_dir` 表示联合159维 C/A 的basis，不表示C-only128维codec。
- `joint_readout` 的 `direct|source_order` 是解码收缩次序，不是 `exact_sidecar|decoded_P` 的观测策略。
- 未定义的字段会由dataclass构造直接拒绝，不能把新实验字段塞入旧JSON后声称已可执行。
- `AttentionSession.take_hit()` 在首次hit取出并删除anchor，只接受steps1、3；多hit40步生命周期需独立实现。

### 旧五源运行器

`run_five.py` 的真实必选参数为：

```text
--config --runtime-dir --fit-dir --binding
--manifest --reference --out
--role candidate|same_gpu_reference
```

它硬编码旧 `plan_commit=a366f68950c8d5afcd053d9c040061d230648eac` 与五源顺序，先运行 `vbi_0392` 热身；检查四步160个attention sites、80anchors、80hits、5120个原生probe queries及FFN8192 tile。最终latent在原计时窗后保存，并与末步trace指纹核对。

因此新实验应复用这套验收思路，创建有新协议身份的运行器；不能把旧plan_commit填到新方案中以绕过其检查。

### 旧采集、编译与评分入口

`build_pilot_attention_assets.py capture` 接受 `--runtime --fit --binding --config --candidates --out`；`compile` 接受 `--input --out`。它只在三条CAL轨迹的low hit收集每层128个非P行，形成 `Z:[H,128,159]` 与同轨迹 `G:[H,159,128]`，再编译rank64、8步联合目标。

`evaluate_five.py` 接受 `--core --asset --previous-binding --out`，可选 `--repaired --no-scores`。它硬编码旧12个arm，检查成片指纹与同job同GPU配对，输出pixel/temporal/latent误差并建立评分绑定。新实验族需要改为显式读取arm registry，而非误用旧12臂列表。

## 3. 新C-only接口：必须补齐的最小运行模块

现有 `LowHistory` 的 `encode_joint()` 只为 **非P行** 存code；P行保留原C/A旁路。`AttentionReadout.fit()` 直接读取 `cache.probe_history` 和 `probe_design`。所以仅修改 `read()` 不会实现decoded-P。

新C-only模块至少需要：

| 接口 | 语义 |
|---|---|
| `encode_C(all_rows, codec)` | 编码原始完整位置顺序上的C，包括P；保留A31与rho |
| `decode_C(token_ids, dtype_policy)` | P和nonP使用同一种解码及舍入语义 |
| `get_A(token_ids)` | 返回同一完整BF16 A31，不参与此轮压缩 |
| `fit_policy` | 明确选择精确C_P sidecar，或decoded C_P底座 |
| `storage_bytes()` | 按真实所有权计code、scale/basis、A、rho与旁路，不隐留完整C |

两个fit policy都继续使用相同当前全key原生P64教师，并在最终输出覆盖P。它们共享同一个codec与量化分组，才能隔离“教师是否观察压缩缺陷”。

第一轮保留原rho签名值、不额外clamp，保留feature cast、alpha=6.4、selected kernel与Wo/FFN后继图。新字段和数值语义应显式登记，先验证native anchor输出不变、P teacher数量不变，再做成片。

INT8的分组尤其需要注意：每128个原始token、每head/channel计算scale。若只用保存的抽样面板重新求max，会改变实际编码器。正确轻资产应保留从完整C计算的group scales及原始组号；面板解码读取对应scale。

## 4. 40步运行模块需要另建的状态边界

### 逐层复用

缓存键至少包含 `(request,expert,CFG_branch,layer,anchor_model_time)`。状态在多次hit后仍有效，刷新或expert切换才失效；没有未来读者的最后anchor可以省去缓存构建。原生P教师需要完整W1/W2，其权重可用性和offload预取应在真实执行计划中记账。

当前HHLL运行器的step断言、pop-on-hit和固定层计数不满足这些条件。新native40运行器需要绑定原始checkpoint、原始CAL、15/25专家序列、双CFG和UniPC。

### guided-flow响应

新hook位于两条原生denoiser输出按CFG合并之后、native scheduler读取之前。输入是候选当前latent及真实model timestep；只能在预定full调用上得到原生输出标签。预测器在每个视频开始和expert切换时重置，UniPC历史继续遵循原生执行。

必须记录每步full/predict、两个分支调用数、有效割线秩、系数范数、离子空间距离、冷启动与回放调用。不能在candidate在线过程中读取共享Dense轨迹的未来flow标签。teacher-relative诊断若额外执行原生模型，应放在独立诊断任务并明确计费，避免污染正式计时。

## 5. 高效资产应保存什么

### 四步C-only共享采集

在原三CAL来源 `vbi_0032/0304/0456` 上捕获每层配对数据，P64与固定非P留出行分开标记：

- anchor C、A、rho，以及原始token坐标；
- hit selected输出、原生P教师、当前V均值和标准差；
- 完整原位置分组产生的INT8 scales；
- 必要的块尾代表行输入、原FFN缓存与拟合操作数，外部权重只保存身份；
- 全层误差、Gram、条件数、分组range与编码统计在GPU上流式归约。

旧 `Z/G` 只含128个非P行，缺少P上的当前观测以及实际块尾操作数，不能从中恢复新目标。它仍可作为旧joint64对照或历史provenance。

本轮最终选择P64＋H448，共512行。真实形状下，三CAL×40层×512行的BF16 C面板约 **0.586 GiB**；全部量化group scales约 **0.568 GiB**。后者可进一步根据选定面板涉及的组保存子集，但必须保留其完整原组生成语义。用于basis的三CAL全行二阶矩另为600MiB，不能用面板代替。

### 原始40共享轨迹

保留每步 `z_s`、原生guided flow、sigma、实际model timestep、expert与solver元数据。计入初态与终态后，每源41个latent＋40个guided flow，五源FP32主体约 **3.058 GiB**。它可供离线对照与初始化研究，不能充当在线候选的免费教师。

完整Q/K/V在单层单分支就约 **0.906 GiB**；遍历原始40的双分支和40层留存约 **2.831 TiB／来源**。一个BF16全attention logits张量约74.719 GiB。因此全量交互应边算边归约，仅保存诊断Gram、摘要和有限代表行。

### 视频、计时和评分的复用边界

每个arm的“5条视频”是五个独立source各一个质量输出。复用相同参考片不增加独立样本数。额外热身或计时渲染必须单独登记请求数，不能被“5条视频”掩盖。

质量原片、最终latent和固定评分可跨实验族复用，只要方法、输入和数值执行身份一致。候选的中间状态、线上教师、响应历史与路由不能跨不同闭环轨迹复用。正式时间以本轮匹配硬件和计时边界的收据为依据；旧job编号和旧QoS均仅是历史记录。

## 6. 证据与交付

`RUNTIME_BINDINGS.json` 提供：五源真实身份、三臂旧视频索引、当前18字段配置、真实CLI、三个新adapter契约、轻资产schema、复用条件和18份已读源码/记录的指纹。所有新adapter的状态均为 `IMPLEMENTATION_REQUIRED`，没有将配置或数学证书写成已经可运行的新GPU方法。

固定来源：

- [五源pilot执行与脚本](https://github.com/Qesire/FFNDS/tree/8ddfeeab7e531249b662c72fb7987368d933aa6c/research/20261128/graph_state_implementation/five_source_pilot)
- [完整50源公开身份](https://github.com/Qesire/FFNDS/blob/8ddfeeab7e531249b662c72fb7987368d933aa6c/research/20261127/centered_medium_eval/COHORT_50_PUBLIC.json)
- [旧150条原片指纹与相对路径](https://github.com/Qesire/FFNDS/blob/8ddfeeab7e531249b662c72fb7987368d933aa6c/research/20261127/centered_medium_eval/QUALITY_50_VIDEO_INDEX.json)
- [当前优化接口](https://github.com/Qesire/FFNDS/tree/8ddfeeab7e531249b662c72fb7987368d933aa6c/tools/ffnds_optim)
