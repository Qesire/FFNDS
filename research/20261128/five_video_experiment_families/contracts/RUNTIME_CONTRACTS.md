# 运行接入和完成标准

本包当前完成实验注册、依赖规划、CPU协议验收和离线数学编译。以下目标设备接口须分别接通，planner不会把未支持recipe传给旧runner后静默生成冻结方法。每个adapter先有代码身份，再有真实绑定的设备验收receipt。

| 接口 | 输入→输出 | 验收重点 | 当前状态 |
|---|---|---|---|
| `d4_frozen_runtime_binding` | 原冻结配置＋输入→四步原片/trace | 复核当前方法与archive身份；fresh计时边界一致 | 已有原运行器，需本次环境绑定 |
| `adapter:d4_capture` | 三CAL/五DEV冻结背景→全行矩/P64+H448/tail面板 | 原坐标、全行统计、完整组scale、CAL/DEV区分；记录额外查询 | 待接入采集hook |
| `adapter:d4_codec` | C/A/rho锚＋codec/Ppolicy→原图step3恢复 | 原native anchor不变；P/非P统一codec；sidecar显式所有权；160site/80anchor/80hit/5120P query；同codec配对码字相同 | 待实现和目标设备验收 |
| `adapter:d4_prefix_fork` | 一次前三步状态→多个独立末步原片 | 全状态恢复；重复/换顺序/完整请求输出一致；逻辑与物理计数分开 | 可选，待实现与验收 |
| `adapter:native40_dense` | 原权重/CFG/UniPC＋输入→Dense40 | 40真实time、41sigma、15H/25L、80CFG分支/源；原生scheduler history | 原模型接口需新运行绑定 |
| `native40_layer_cal` | 原始40三CAL轨迹＋冻结训练recipe→逐层静态资产 | 使用原始权重及双CFG；source隔离；新CAL内容及训练代码身份；W4/W8消费同一份 | producer与训练绑定待完成 |
| `adapter:native40_layer` | 原始40输入＋逐层CAL＋W4/W8→逐层近似视频 | 多hit不pop、expert/branch独立、末步无死cache构建、host/staging无损、教师权重可用与传输真实计账 | 待实现与验收 |
| `adapter:guided_flow` | 当前z/time与最近4对原生历史→guided输出 | 原生双CFG后/UniPC前hook；全非原生步无内部P教师；相同调度；更新时序、dtype、退化、无隐藏native补算 | 待实现与验收 |
| family scoring | 五片及完整运行身份→既有七维原始分数 | 不修改指标；cache按视频/图像/代码/权重/预处理/seed；完整五源 | 复用原评分器，新增family registry绑定待接入 |

## 1. 原始40的模型与CAL身份

`protocol/NATIVE40_CONTRACT.json`固定数学/调度合同，并保留历史原权重manifest身份。新运行必须核对实际权重文件，记录完整运行binding；历史hash不是当前磁盘可达性证明。方法结构、调用表、rank、dtype已在SPEC冻结，环境路径、设备、实际producer身份仍在执行前补齐。

原始40逐层CAL还需冻结真实训练producer的完整输入窗口、专家/分支统计、选择通道/P点/模态规则和随机数。W4/W8必须在观察五源结果前共同绑定同一成品；不能各自重拟合后仍把差异归因于W。若训练规则改变，生成新CAL版本和对应运行身份。当前D4或旧UA+C资产不视为兼容CAL；guided-flow路线不依赖逐层CAL，可独立推进。

## 2. 干净请求与诊断请求

质量生成可捕获trace，以支持机制比较；计时单独用fresh完整请求。warm wall从同步后的生成请求入口到VAE解码和视频序列化完成，warmup和模型加载单列，final latent诊断落盘在该边界之外。所有family/ref使用同一边界，记录具体函数/实现SHA。GPU step时间、全请求wall、cache-owned字节、峰值allocated/reserved、host/pinned、prefetch/restore流量分别记录。

新计时以同allocation、相同source和初始噪声的新reference为分母。旧archive秒数、同源prefix分摊时间、不同模型步骤预算均不能充当这个分母。若某族只改善容量，则按质量和速度约束报告容量收益，不把cache压缩比例标成整片加速。

native40 shadow在候选生成完成后按保存的输入重放denoiser，不更新solver或响应history。主四族同窗口回放控制owner轨迹差异；一次teacher给多预测器使用。所有额外分支、失败重试、热身和CAL采集记入研究成本ledger。

## 3. typed验收最小证据

每个acceptance receipt必须提供真实模型/设备或明确CPU fixture的证据类别、算子oracle与容差、执行计数、输入/输出hash、源码hash和环境binding。只有CPU fixture时不能给需要目标设备验收的节点填写PASS。接入者必须检查：

1. 请求中的source、模型命名空间、time/CFG与recipe完全一致；不支持的字段显式拒绝。
2. 数学代码与所绑定contract一致。D4有P覆写及锚输出oracle；flow有同窗口历史重建、dtype和调度oracle。
3. 实际原生调用/teacher query/cache build/transfer计数符合选定family；extra诊断不能藏在生成计数中。
4. 多source连续运行、expert切换、分支切换与重试不会读到旧request状态。
5. 质量原片可打开，MP4和decoded RGB均有hash，final latent及step trace与该请求对应。

预检和实现修复属于已建立方案的执行准备；screen PASS控制方案内下一阶段，无需额外人为许可流程。实际未完成时保持明确缺项，记录失败原因；本包不会自动发布新默认方法。
