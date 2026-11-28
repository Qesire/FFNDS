# 四步 C-only 实验族：每族五条原片，比较组共享资产

2026-11-28。本文件依据本轮 experimental-design skill、已核对的 five_source_pilot 执行证据和 round24 恢复几何推导。状态为实验设计；没有新模型运行、视频或计时。

## 1. 实验族与比较组

一个**实验族**是一个冻结 method recipe 在相同五个 source、seed42 上各生成一条原片，故每族恰好五条质量视频。包含多个方法的研究问题称为**比较组**：它引用多个五视频族，而不复制其原片。计时重复、诊断前向、CAL 捕获和失败重试单独计量，不伪装成额外独立样本。

| 实验族 | 唯一干预 | 新质量视频 |
|---|---|---:|
| `d4_c64_sidecar` | C128→rank64 BF16；P 底座读取原生 C_P | 5 |
| `d4_c64_decoded` | 同一 C-rank64 编码；P 底座读取解码 C_P | 5 |
| `d4_c128i8_sidecar` | C128→INT8；P 底座读取原生 C_P | 5 |
| `d4_c128i8_decoded` | 同一 INT8 编码；P 底座读取解码 C_P | 5 |
| `d4_c64_decoded_tail` | 保持 rank64 和 decoded-P，仅换为恢复后实际块尾目标的 CAL basis | 5，后续条件性阶段 |

前四族构成一个2×2设计，**核心候选预算为20条新原片**。现有 frozen 和 Dense 各提供一个五视频参照族，满足身份契约时可按原始MP4和latent复用；它们不替代新鲜的同设备计时。第五族属于后续扩展，优化器和可微／有限差分路径尚须形成可验证实现，不能提前标记可执行。

## 2. 五源与 CAL 固定

| 来源 | 已冻结的筛查理由 |
|---|---|
| `vbi_0632` | 旧50源自然组的成像质量尾部 |
| `vbi_0016` | 旧50源场景组的成像质量尾部 |
| `vbi_1095` | 旧50源主体组的成像质量尾部 |
| `vbi_0440` | 旧50源明显绝对运动幅度差 |
| `vbi_0616` | 旧50源端点latent对Dense距离的中位附近 |

这五源是已有开发筛查集。它们来自冻结的job206224五十源记录，已被上一轮使用，不能再称为首次未见测试集。源图、完整prompt、seed42、source_cluster_id、初始noise/latent、832×464、81帧、16fps从真实cohort取回，不用source名称反推prompt。

CAL仅使用 `vbi_0032`、`vbi_0304`、`vbi_0456`，seed42。所有可学习basis、量化分组选择和训练超参数仅由CAL与实现检查决定；五DEV用于冻结设置后的比较，不在本轮挑秩、改P、改alpha或训练basis。

## 3. 四臂共用的方法合同

- FFN：原BF16 wide8192，tile8192、selected2560、P64与16 modes保持冻结；不叠加staging、factor、gauge或combined graph。
- 高噪attention：原 high OUT-ABS。低噪attention：原 mass-centered OUT-D，仅在40层的low anchor/hit更改C存储。
- 保留 A31 BF16、rho FP32、signed rho与原fallback、不作新增clamp；当前全V moments、selected支持、native P教师与P覆写保持原定义。
- 两种P接口共用alpha=6.4、受ridge的截距、相同32列X和同一求解实现。无正则bias／token均值删除不加入本组。
- exact-P 的意思是**近似底座**读取未压缩C_P；decoded-P读取该族统一解码的C_P。在同一当前输入的局部反事实回放中，两族的native P标签完全相同；闭环轨迹分开后，冻结的是教师算子和调用预算，不要求跨族标签字节相同，也不跨轨迹共享教师。
- anchor steps0/2，hit1/3；C新编码只发生在low anchor2并用于low hit3；原始RoPE位置和P64坐标保持一致。

### C-rank64 的冻结资产

三个CAL的原始C128按`(expert=low,layer,head)`流式累计未居中的二阶矩，求top64右奇异方向。学习的是C-only；不能加载旧joint159→64的basis代替。basis训练不使用任何DEV状态。编译后的encoder/decoder与BF16 cast字节在sidecar和decoded两个族完全共用。

第一次仅用该确定性C-only谱基形成比较。它不宣称最优任务表示，也不与旧joint64的paired目标混合，便于隔离P接口和编码资源转换。

### C128 INT8 的冻结格式

原位置连续128 token为一组，每组每head每通道FP32 scale；对当前anchor C取`max(abs(C))/127`，对零组使用约定的单位scale和零码。对称范围[-127,127]、round-to-nearest-even、无zero-point。末尾不足128行只统计真实行，group边界遵从原token序号，不因tile/切片重排。记录实际scale舍入和解码到原底座计算dtype的次序。

INT8没有由DEV训练的全局范围表；分组max来自生成时已经取得的当前anchor。两种P接口共用同一码字和scale。

### Sidecar资源口径

C-only的精确C_P sidecar为40层×40head×64×128×2 bytes，约0.024414GiB。生产布局可让decoded-P不保留它，但须分别记实际容量与写读成本。如果要纯粹隔离拟合机制，可在四臂都保留相同sidecar、对decoded-P禁止读取；此选择必须在正式计时前冻结，不能在质量和速度运行之间切换。

默认建议自然生产布局，并将上述24MiB差单列。rank64与INT8的C主码字均为128 bytes/token/head，A/rho保持相同；元数据并不相同。上一轮9.179/9.344GiB是所列状态预算，不是运行峰值。

## 4. 三个比较组的 estimand

### CG-D4-OBS：当前教师能否修正存储缺陷

两组配对为`c64_decoded−c64_sidecar`和`c128i8_decoded−c128i8_sidecar`。固定codec字节，仅改变P底座接口。

在相同frozen当前输入的局部重放中，校验

\[
\Delta O=H(I-KP)\delta C D_s.
\]

主机制量是恢复后非P缺陷相对于sidecar的变化，以及真实块尾输出变化。残差指标以每source为统计单位，先在其固定层/head/留出坐标内按明确权重汇总；这些子项不能作为额外独立样本。

竞争预测：可由X解释且P能代表的缺陷在decoded-P下减小；P噪声不代表非P时可能放大。报告两种codec的观测接口差及其交互，而不把两个codec合并成一个无条件改善值。

### CG-D4-CODEC：相同主码字预算选方向还是精度

分别在sidecar和decoded-P接口下比较INT8与rank64。记录基／scale元数据、编解码开销、实际峰值与整片墙钟，明确两臂是相同C主码字预算而非逐字节相同总状态。

这能判断新C-only接口更适合哪种资源转换。它不能单独归因旧joint64失败：旧方法还压A、目标不同且接口不同。

### CG-D4-TAIL：恢复后实际作用目标是否优于裸C谱目标

条件性第五族只和`d4_c64_decoded`比较，保留rank、dtype、P接口、所有runtime图与teacher。新的basis训练目标应先通过实际部署数值路径与真块尾重放核验，再冻结优化器和训练预算。

需要保留的尾部是Wo→gate→residual→cross→LN2→原FFN恢复器→gate；P链不变时其当前FFN拟合可复用。这个候选不能用替代FFN、任意endpoint低维fit或仅固定Gamma的ZG目标冒充。构造和optimizer尚未完备时标`METHOD_SPEC_GAP`，不输出伪ready命令。

## 5. 高效共享资产，少存大张量

1. 三CAL source目录、frozen校准包和权重身份只绑定一次。C-only raw basis通过流式二阶矩生成；不为两种P接口重跑CAL或重训basis。
2. INT8使用当前anchor分组统计；sidecar与decoded族共用实现与scale格式，尽可能复用CPU编译／kernel预热产物，但每次新请求从自己的anchor重建动态码字。
3. 在三个CAL上采集供机制检查的P64＋固定H448面板：C、A、rho、当前S和X、当前V矩、native Y_P、额外native Y_H、原Gamma以及必要FFN恢复量。保存原位置映射与dtype。局部反事实使用**同一frozen当前输入**，与候选自身闭环轨迹的质量测量明确区分。
4. H448按最终ASSET_CONTRACTS的数据无关SHA规则从原坐标的非P行提前选取，与既有P64组成512行面板。面板不足或P映射变化须先修正身份，不能静默改成“前448行”。旧builder只保存128个非P行与Z/G，缺P、新scale分组和尾部对象，不足以重建新机制，需补充采集。
5. native Y_H及调试尾部重放放到单独诊断作业；正式墙钟窗口中不加入额外教师、tensor dump或Gram计算。
6. 全N的下一attention centered-logit Gram只在确需解释局部与终端分歧时，以少量已登记层做在线归约；P/H面板本身不能提供该精确全N量。不得把仅P/H的Gram写成全图证书。
7. formal candidate每族五条原片、最终latent、四步指纹、输入身份、计时与峰值收据永久保留。评测结果按`video hash × evaluator identity × metric scope`缓存一次；多个比较组引用同一记录。

### 可选的共享前缀分叉

四个核心族只改变low编码与low hit3，s0/1的方法相同，s2的当前输出仍为native。因此在同source上可以研究“一次执行共同前缀到s3之前，再顺序分叉不同low-hit”的质量筛查。需完整保存／恢复当前latent、scheduler状态、40层FFN和attention锚状态、条件与计数器，逐次验证无跨fork污染，并用至少一个完整请求证明分叉结果对应同一个方法。

现有runner没有已经验收的安全fork接口，这只是可用的资产拓扑。每source的原始低噪主体状态约45.4GiB，默认不持久化五份大快照；优先单源在线顺序分叉或受容量上限约束的外部checkpoint。分叉计时仅记录增量成本；整片速度仍由存活候选的新鲜完整请求给出。若该优化被采用，应将预算表中的质量生成与完整计时请求分开重算，不能把前缀时间从候选方法总成本中删掉。

## 6. 参照、计时和评分复用边界

已有`00_frozen`与job206224的centered轨迹一致性经过旧收据验证。新方案只有在完整输入、权重、CAL、runtime数值路径、scheduler、prompt/noise与原片身份都匹配时，才复用它的质量原片与latent；Dense参照同理。旧速度只作为历史记录，新候选速度由同GPU分配的当前frozen配对获取。

初筛沿用已有模式：每族五candidate requests，分别取得五same-allocation frozen requests，arm先后顺序按冻结列表交替，各自单独热身。四族合计20candidate＋20reference正式请求；若参照视频验明与原片相同，保留一套五条质量原片并让计时收据引用它，重复请求不能当作新source。冷启动、热身、校准、诊断和失败重试另入总成本账本。

同一request的计时结束后读取最终latent并核对末步指纹，再保存；正式整片计时边界与旧协议一致，四步CUDA事件和峰值另记。先完成四族一次配对筛查；如果速度差接近波动，仅对筛出的候选追加交错重复计时，仍保持每族五个source身份。

评分保留七个既有VBench字段：imaging_quality、aesthetic_quality、motion_smoothness、subject_consistency、background_consistency、i2v_subject、i2v_background。全部同版本函数、相同scope。还报告最终latent relative L2、RGB RMSE、帧间差分误差，并提供每source同步盲比视频。相对frozen用于近似保真，相对Dense用于延续原目标，两种参照不混合。

## 7. 冻结的筛查判据与结论范围

### 执行与机制验收

- 五source身份齐全，无静默换图、换prompt、换seed；失败行保留，族标partial，不能用其余四行报完整均值。
- 原生P教师和最终P覆写逐tensor验明与指定原生调用一致；X/A/rho、support、FFN参数与当前配置一致。
- 当前输入固定时，两种P接口的CPU/组件实现符合声明的实数公式及实际dtype oracle；有限精度容差在运行前由量级和oracle确定，不在看到DEV结果后修改。
- 观测机制支持标签：每codec独立，五source里至少四个恢复后缺陷不增且source中位数严格下降，记`SCREEN_SUPPORT`；反向至少四个且中位数上升记`SCREEN_COUNTEREVIDENCE`；其余记`MIXED`。该标签描述本五源局部比较，不表示人群显著性或终端质量成立。

### 终端与资源判断

报告五source全部配对差、均值、中位数、最坏例和速度比的几何均值；不以token/head/frame总数增加样本量。资源优势与画质差异共同展示Pareto关系；五源用于决定是否值得扩大验证，不自动替换默认方法。新增严重动作、轮廓或纹理问题由同步人审记录具体source和时间位置；没有人审的族状态保持`VISUAL_PENDING`。

若局部缺陷改善而成片恶化，优先检查块尾／下一层交互和候选轨迹偏移；若INT8与rank64均无收益，保留实测并停止在这一预算上继续扫秩／scale。第五族只有在存在可解释的局部到下游损失且真实tail builder已完备时推进。

## 8. 现有入口与待实现接口

现有`tools/ffnds_optim/config.py`只接受BF16/FP32 attention code且使用joint history资产；尚无C-only和`probe_base_policy`。旧`run_five.py`还硬编码plan commit与旧source合同，`evaluate_five.py`硬编码旧ARMS。因此新JSON不能直接作为旧OptimizationConfig的可执行参数。

需要的新实现合同是C-only codec runtime、native/decoded P底座选择、C-only builder、四族counter与source绑定，以及动态族评分列表。已运行的CPU数学证书支持公式，不替代上述实际runtime接通与组件验收。root资产工具应生成`SPEC_ONLY`计划和依赖清单，遇缺失实现或来源身份时阻止启动，而非回退为frozen后仍沿用候选名称。

## 来源

- 当前机制：[round24完整推导](https://github.com/Qesire/FFNDS/blob/8ddfeeab7e531249b662c72fb7987368d933aa6c/research/20261128/topology_geometry_40step/CORE_TOPOLOGY_AND_REDESIGN.md)。
- 原五源计划：`round22_review/source/research/20261128/graph_state_implementation/five_source_pilot/EXECUTION_PLAN.md`。
- 实际五源与完成状态：同目录`SCHOOL_EXECUTION.json`。
- 输入/收据复核和计时：同目录`freeze_five.py`、`run_five.py`、`evaluate_five.py`。
- 旧attention CAL采集：同目录`build_pilot_attention_assets.py`。
- 当前冻结合同：`round18_freeze/readiness/FROZEN_METHOD_BINDING.json`；该文件为此前冻结候选身份，实际成功执行以job206224及pilot收据为准。
