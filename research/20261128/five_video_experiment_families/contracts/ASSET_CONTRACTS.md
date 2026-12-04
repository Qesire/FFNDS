# 资产、坐标与复用合同

本合同配合`protocol/SUITE.json`和`ASSET_TREE.json`。资产状态由实际producer receipt和文件SHA确定；`PLANNED`、静态schema通过、CPU数学通过不表示模型采集或成片完成。

## 1. 层级、身份和所有权

| 层级 | 内容 | producer | reader与复用条件 |
|---|---|---|---|
| protocol | SUITE、COHORT、schedule、metric policy、contracts | 本包编译器 | 每个run引用冻结SHA；改变协议建新run |
| input | 原图字节、原prompt、seed、cluster、初始噪声 | 原私有catalog＋运行端 | 同模型命名空间内所有族同source配对；原始图文只解析一次 |
| static model | checkpoint、条件编码、solver、CAL、后端 | 真实环境binding | 同一expert、branch、dtype和算子语义；D4/native40隔离 |
| compiled | C64 basis；原始40逐层CAL | 对应CAL producer | 只按输入/CAL/算法hash复用；DEV不进入训练 |
| capture | P/H坐标与张量、Dense轨迹、小Gram | 诊断采集 | 仅同输入反事实与离线评估；不直接供候选在线教师 |
| request state | 当前latent、C/A/rho、FFN锚、原生响应history | 各候选当前轨迹 | request/expert/CFG_branch/layer/anchor_time键；不同闭环不可混用 |
| quality | 每族五条MP4、RGB hash、final latent、trace | 族自身runner或验证过的archive import | 方法、输入、调度、数值执行身份相同才复用 |
| timing | fresh完整candidate/reference请求 | 干净配对runner | 相同allocation与边界，不能复用旧秒数或fork峰值 |
| metrics | 七维与配对诊断 | 已绑定评分器 | key含视频、输入图像、metric scope、代码、权重、预处理、seed |

每个模型/指标binding包含原文件SHA及可核查的实现、权重、版本、设备、TF32/精度、attention backend和预处理信息。recipe hash约束算法，runtime binding约束实际执行，两者共同决定复用资格。以source_id或“都是BF16”为条件均不足以判定同一资产。

## 2. materialize产生的路径

实际根目录由运行端指定，路径列在`TASK_DAG.json`和请求中：

| 相对目录 | 文件职责 |
|---|---|
| `protocol/` | 不可变协议、模型身份契约与receipt模板 |
| `runtime_private/` | 经哈希验证的真实prompt/path；不发布到研究仓库 |
| `shared/inputs/` | 按身份解析后的输入与条件缓存索引 |
| `shared/calibration/d4/` | 三CAL的全行C矩统计、面板及原冻结CAL引用 |
| `shared/compiled/d4/` | 公共C64 basis，只编译一份 |
| `shared/calibration/native40/` | 原始40独立CAL及生成recipe |
| `shared/references/d4/`、`shared/references/native40/` | 共享参考身份与文件索引，可链接内容存储，不重复复制 |
| `shared/traces/native40/` | Dense离线轨迹，不是候选在线history |
| `shared/metric_cache/` | 逐视频逐维缓存，完整身份key |
| `families/<id>/requests/` | 五份完整请求；实际私有输入另绑定 |
| `families/<id>/quality/`、`latents/`、`traces/` | 本族五条规范质量原片与对应状态 |
| `families/<id>/diagnostics/` | 本族窗口、teacher、预测误差与成本账 |
| `families/<id>/timing/`、`metrics/`、`logs/` | 各自独立运行产物和失败记录 |
| `receipts/`、`comparisons/` | producer回执、依赖状态、引用型比较报告 |

comparison只引用已有族，不再次生成五条参考片。timing重复单独保存，不覆盖规范quality输出，也不增加独立source数。

## 3. D4统计与面板

每source、low layer在step2保存`ctc:[head40,128,128] float64`及完整`row_count=31668`，即未居中C128的全原始token二阶矩。三CAL×40层共120条，纯数值载荷600MiB。producer分块累积而不落全C/Q/K/V，并记录每块原token区间，确保覆盖无重复。具体manifest与BF16 basis格式见`builders/README.md`。

每层保存P64及固定H448原token行，P按既有observer顺序保留，H明确排除P。面板坐标须在读取C值之前冻结。默认确定性规则：对所有非P token i计算`SHA256("FFNDS_DEV5_PANEL_V1|d4|source_id|low|layer|i")`，按digest字节及token ID排序取前448，再按原token ID排序保存。相同source/layer的四族使用同一个坐标资产；换H样本需要新panel身份，不能按误差挑行。

面板包括anchor C/A/rho、hit selected响应、原生P教师、当前特征/矩、P/H mask和对应原token坐标。实际block tail代表行另外绑定当前hidden/residual、gate、cross、norm、FFN锚和拟合系数，外部权重以SHA引用。H上的attention/FFN原生teacher是额外诊断成本，保存查询数，不纳入生成P64预算。

INT8 scale必须从完整原组生成：`group_id=i//128`，248组，尾组52行，`scale:[40,248,128] FP32`。抽样面板可只保存涉及组的scale及真实code，但不得从P/H采样重新估max。三CAL完整scale纯载荷约0.568GiB；三CAL×40层×512行BF16 C约0.586GiB。矩统计、面板、scale是不同资产，不相互冒充。实际A/rho、FFN尾部与格式元数据另计。

五DEV的同背景面板由冻结D4方法采集，仅诊断。可以和fresh参考质量pass合并采集，并分别交付对应receipt；该pass不用于正式计时。CAL采集共用输入，但仍严格标记CAL，不能将DEV面板并入C64矩。

## 4. Native40轨迹和窗口

latent与guided输出维度均为`[16,21,58,104]`。每源保留41个`z`（含初态与终态）和40个实际送solver的guided输出，FP32主体约0.61157GiB；五源约3.05785GiB。每步附`step/model_timestep/sigma/expert/full_or_predict/condition_sha/native_branch_count`。候选轨迹还记录预测器有效秩、系数范数、离子空间距离、四点原生history索引及scheduler身份。

Dense轨迹只供离线参考。每个候选的`owner_trace`依赖其自身五次质量生成。主flow诊断在step6/21/32读取owner当前模型输入，并从该轨迹重建最新四个同expert原生对；一次同输入双CFG teacher供四个预测器回放。teacher不推进solver、不写history。teacher窗口key是source/owner/step/binding，不能只用source/step跨候选复用。

S18固定四owner的60窗口/120分支/240误差定义主估计。rank3在同窗口增加rank3预测，S14采用自己的调用表；新owner的窗口另计，不扩充主S18估计的权重。teacher原始输出和输入hash一致时可重复分析同窗口，避免再次调用模型。

逐层W4/W8诊断只在layers0/19/39、steps1/9/16/24/36、两CFG分支保留P64＋H256和必要小Gram；这些都是两表中的hit。H以同样SHA规则、namespace=native40及expert/layer/source构造256行，跨W4/W8同坐标。全位置误差在线归约；自己的teacher/隐藏状态按自己轨迹采集。额外query、模型回放、传输与trace写盘单独记账。

## 5. 同时活跃状态与保留策略

原始40逐层缓存按`request/expert/branch/layer/anchor_step`管理，一次hit不删除。新anchor构建成功后替换旧状态；expert切换回收上一expert；最后step39没有未来读者，不建将被立即丢弃的cache。W4/W8均使用同一无损host布局与有界GPU暂存，所有restore/prefetch计入成本。

D4 prefix fork一次处理一个source，原始低噪状态主体约45.4GiB；只在状态闭包验收通过后复用。每个分叉必须恢复同一step3入口，不能保留上一分叉写坏的缓存或solver。fork可以减少重复去噪，不能把其峰值或分摊前缀时间当方法独立请求成本。

规范原片、最终latent、recipe与全部失败/计时回执长期保留。大中间量先产生可复现的轻量摘要及哈希；清理可再生payload前列出仍需它的消费者，不删除未消费资产。默认不持久化全层全step QKV：原始40双分支全40层的QKV约2.831TiB/源，远超本实验需要。

## 6. 回执和完成语义

每份receipt包括suite SHA、asset/task ID、任务spec SHA、producer代码与runtime binding、实际文件路径及SHA、实际请求/branch/query/字节/计时账。screen或acceptance同时含`decision=PASS|FAIL|INCONCLUSIVE`和证据路径。只有文件核验通过、所有前置usable且必要decision=PASS，节点才可被下游使用。

`status`是通用文件/依赖检查器。它不从任意JSON自动证明GPU数学正确；各producer必须先执行其typed合同，填入真实验收证据。缺文件、变更文件、未通过gate、缺父节点均阻塞依赖。gate是读取先前实验结论的控制边；在线数据祖先仍禁止Dense trace或DEV teacher。任何隐藏extra query或手工换teacher会破坏该方法身份。
