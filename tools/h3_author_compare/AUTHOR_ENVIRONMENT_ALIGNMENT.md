# H3 原作者环境对齐与资源接近方案

更新日期：2026-12-16。

本文说明如何在 FFNDS 的可用设备上接近原作者实验，并区分质量复现、算法对照和速度复现。本文只保存通用环境与算法参数、证据边界及执行门槛。原作者源码、请求内容、参考媒体、逐样本结果和运行收据保留在授权私有环境；本文不复制这些材料。

**当前状态：已有 runner 只实现原作者执行方式，以及 Transformer 相邻两块一组的卸载。它尚未实现 conditioner 分片、两卡独立阶段执行、离线 condition bundle 接入、kaiqin 执行器桥接或新的 AdaLN 表转换。本轮没有 GPU 实验，也没有证明某种 A100 容量已满足完整 Ref2VA 请求。** 本文所列后续路径是研究对齐方案，不代表脚本已有这些能力。

现有操作入口与算法设置以 [README.md](README.md)、[EXPERIMENT_PLAN.md](EXPERIMENT_PLAN.md) 和 [author_first.json](../../configs/h3_author_compare/author_first.json) 为准。

## 1. 固定比较对象：两条作者版本线不能互相代替

| 对象 | 固定提交 | 本轮用途 | 不能据此声称 |
|---|---|---|---|
| 作者旧 main / M5 | `5c9e21f403f8d9a444028fda4137fc06bbee358b` | 保持原 Ref2VA 工作流、保护规则和 warmup 路由，作为直接对照 | 旧 masked 实现已经得到真实块稀疏 kernel 加速 |
| 作者 kaiqin 工程线 | `9c96237b8070f809c386183d7ec287d59bf6c778` | 后续执行器与真实稀疏 kernel 的候选来源 | 该线的设备、速度、日程或质量结果就是旧 M5 的运行条件 |

Git 历史显示，kaiqin 从独立根提交开始，并非上述 main 提交的后代。它包含不同执行器、实际 Triton kernel 和实验摘要。两条线必须分别保存版本、输入、条件缓存、日程和计时定义。私有证据入口：[main 固定树][author-main]、[kaiqin 固定树][author-kaiqin]。

当前 FFNDS 三臂继续固定为 `dense`、`author_m5`、`functional_m5`。新分支的执行器或 kernel 应在独立适配阶段通过等价检查，再由三个方法共享；不得只替换其中一臂。

原 main 有六种 case 的归档 dense/M5 端到端对照。原第七种多参考 case 有结构与单步诊断结果，但没有同类归档端到端对照。若把它纳入 FFNDS 三臂，应标为**新增端到端压力验证**，不能计入“复现作者已有的第七组端到端结果”。本文不公布原 case 内容或逐 case 数值。

## 2. 环境事实、作者表述与未知项

| 项目 | 已核实的内容 | 证据边界 |
|---|---|---|
| main GPU | README 写单次运行约需 96GB 显存；脚本选择一个可见 GPU | 这是需求表述与执行方式，未给具体 GPU 型号、节点总卡数或峰值收据 |
| kaiqin GPU | 研究记录写过 8×80GB GPU；engine 是单卡执行器 | 不知道具体型号；不能把多卡实验资源理解成单模型八卡并行 |
| kaiqin 内存 | 转换器和 engine 注释给出核心权重加 AdaLN 表约 42GB，并描述在 80GB 卡上执行 | 不是完整 Ref2VA 峰值、不是独立复现实测，也未解决 conditioner 阶段 |
| CPU / RAM / 互联 / 磁盘 | 缺少对应实验的明确收据 | 配置文件里的资源请求量不能当成已分配机器规格 |
| Python / PyTorch / CUDA / 驱动 | main 复用原环境；路径名不能证明版本 | 尚不能逐项还原原作者 resolved 环境 |
| Diffusers | main 安装脚本 pin 到 `f53d552036a0d1bd5570782a39cd40cfabf112bc` | pin 不能自动覆盖 Transformers、媒体解码器或其它依赖 |
| kaiqin 软件 | pyproject 提供 Python、PyTorch、Triton、Diffusers、Transformers 等版本下界 | 依赖下界不是作者实测版本，也不是完整 lock |
| 模型身份 | main 使用 `MiniMaxAI/MiniMax-H3` 的 Ref2VA 分区 | 历史下载和加载未固定 HF revision；模型名字相同不足以证明权重相同 |
| seed 与配置 | main 代码默认 seed 为 0；归档生成 JSON 保存了一部分路由和调用参数 | 历史 JSON 未保存完整 seed、CLI、backend、环境和模型 revision；代码默认不能补成历史运行收据 |
| 实际性能 | main 是 masked 全 QK 路径；kaiqin 有真实 Triton kernel | 代码存在与作者摘要不足以证明其在本集群的正确性和速度 |

私有核对路径：main 的 `README.md`、`scripts/env.sh`、`scripts/download_h3.sh`、`scripts/run_e2e.sh`、`h3attn/pipeline.py`、`h3attn/generate.py`；kaiqin 的 `pyproject.toml`、`context/archive/ITERATION_LOG.md`、`context/archive/experiments.jsonl`、`models/minimax_h3/engine.py`。这些路径均应按本节固定提交读取。

### 软件和权重需要绑定到实际文件

现有入口会记录版本、GPU、若干已安装源码 hash、模型 config 和 shard 文件身份；这有助于定位差异，但不等价于整个软件环境和全部权重的内容锁。已有 shard 身份采用本地快照、文件名、大小、mtime 等信息，**没有逐次重哈希全部大权重**。

在集群运行前，应把两类身份分开保存：

- **模型资产身份：** HF snapshot commit、各组件 config、权重索引和校验信息，processor/tokenizer、scheduler、VAE 与 audio VAE 同样属于该身份。
- **执行软件身份：** Python、PyTorch 与 CUDA build、驱动、Diffusers 完整提交、Transformers、Triton、FlashAttention、Accelerate、相关媒体解码/重采样库及实际安装来源。

只对少数 H3 类做源码绑定，不能保证 scheduler、VAE、预处理、attention dispatcher 和依赖模块都相同。公共仓库可以保存通用依赖说明和核对逻辑；与具体资产有关的完整 manifest 保留在私有输出目录。

## 3. 保持计算语义：精度、日程、几何与后端

### 3.1 BF16 不是把全部模块都转成 BF16

固定 Diffusers H3 实现保留输入 patch 投影、time embedder、输出头和 RoPE 频率的 FP32 边界；block 堆栈及其 AdaLN 投影使用 checkpoint 对应精度。输入会按模块权重 dtype 转换，进入 packed hidden stream 时再按原路径转换。不能为了降低显存而把这些边界统一改成 BF16，并把新增误差归给稀疏方法。[官方固定模型实现][h3-model]

量化、改变 FP32/BF16 边界、换 scheduler、减少帧数或步数，应分别形成新的实验条件。它们不是本轮原 M5 配对比较的自动 OOM 回退。

### 3.2 保持同一时间与位置语义

本轮冻结配置采用 30 个 sigma 网格点、29 次模型调用，前 6 次调用和第 0 层为 dense。Top-p 为 0.9，短段阈值为 1024，head group 为 8，row chunk 为 2048。M5 使用 warmup 实测路由并冻结。Top-p 数值不等于保留相同比例的 token pairs。

官方 H3 文档明确：`num_inference_steps` 包含终端零，因此模型求值次数少一次；视频和音频使用不同 scheduler，但共享同一次 Transformer 求值。Ref2VA 的引用顺序影响请求语义和共享音视频 rotary clock。[官方固定文档][h3-doc]

因此，分阶段执行和缓存必须保留：引用顺序、真实帧率和采样率、预处理结果、视频与音频 latent 的形状、packed token 索引、modality tag、原 position IDs，以及实际 video/audio timestep 数组。不能仅保存输出画布和 prompt，再假定已还原同一个输入。

### 3.3 dense 后端必须记录实际选择

main 的 dense attention 调用没有强制指定 FA2。固定 Diffusers 中，未覆写时默认 backend 为 `native`，它调用 PyTorch SDPA；实际 kernel 还会受安装、dtype、设备和运行配置影响。[默认设置][attn-constants]、[dispatcher 实现][attn-dispatch]

所以，应同时记录：配置的 backend、SDPA 开关、TF32/确定性设置，以及必要时通过 profiler 确认的实际算子。不能仅凭论文提到 FlashAttention，或系统安装了 flash-attn，就填入“作者使用 FA2”。

官方内存示例包含针对 Hopper 的 attention backend 示例；A100 环境应选择实际支持并验证过的后端，不能直接把示例中的后端名称视为跨设备处方。三个比较臂必须共享相同后端约定。使用另一后端时，先测 full-mask 与 dense 的数值控制，再判断算法误差。

## 4. 质量复现和速度复现分别需要什么

| 目标 | 必须对齐的内容 | 可以得到的结论 |
|---|---|---|
| 本地算法配对比较 | 同权重、同条件、同初始噪声、同日程、同精度、同 placement/backend；三臂在同机执行 | functional M5 相对本地作者 M5 的功能误差、质量、预算和新增成本 |
| 对照作者归档质量 | 在上述基础上，绑定作者当次模型 snapshot、输入资产与实际设置，并取得可验证 dense 参考 | 是否接近作者对应实验；缺失项仍要逐项注明 |
| attention 速度比较 | 同 GPU、同 kernel 语义、同 layout 与 mask 预算、预热/JIT 状态和计时边界；包含 router 与重排成本 | 同设备上真实 attention 路径的收益 |
| 完整请求速度比较 | 额外包括编码、传输、DiT、解码、输出保存和缓存命中规则 | 该部署方式下的用户可见延迟与吞吐 |

PSNR、SSIM、音频 SNR 和 log-mel 距离衡量相对 dense 输出的保真度，不直接证明语义质量、立体声结构或音画同步。比较前应要求长度、shape、fps、sample rate 一致，不能靠截断或隐式重采样吸收环境差异。

旧 main 的 masked attention 仍计算完整 QK。减少 pair 预算不能直接推出运行更快；归档 wall time 还包含请求与媒体保存等工作。第一轮应报告质量、预算与评分成本。真正速度结论要等三臂共享正确稀疏 kernel 后再给出。

更换 GPU 不会自动使本地算法比较失效，但会使跨机器绝对秒数失去直接可比性。没有作者设备和计时收据时，应描述“本集群同机配对结果”，不能描述为“复现作者硬件速度”。

## 5. A100 80GB、40GB和两张80GB的接近路径

先读取调度器实际分配和 `nvidia-smi`，确认型号、容量、驱动、可见卡数和空闲量。当前 `gpu:A100:1` 请求并没有证明得到的是 80GB 型号，也没有证明已经分配成功。

固定官方文档给出的静态规模是：Transformer 约 61.7GB，Qwen3-VL conditioner 约 62.1GB。文档也给出单80GB卡组件卸载和两80GB卡分阶段执行的方案。这些是组件量级与官方使用说明；不是本轮 Ref2VA 原 case 的实测峰值。[官方 Memory 章节][h3-doc]

### 5.1 一张 A100 80GB：组件轮换是首选接近路径

conditioner 与 DiT 不需要同时常驻。先按固定官方路径，让 ComponentsManager 在阶段之间卸载组件，再检查每个阶段自己的峰值。Transformer 除权重外还需要 QKV、FFN 激活、路由状态与临时缓冲；conditioner 除权重外也需要自身激活。官方示例中的预留空间不能替代本轮实际资源门槛。

现有 `placement=author` 保持原组件卸载；`placement=block_offload` 额外对 Transformer 采用相邻两块一组卸载。功能评分窗口的当前层和下一层必须同时驻留。相同 placement 必须用于三个臂，并分开记录各 placement 的结果。

缩小 masked 后端的 head group 或 row chunk 可以减少该路径的中间张量，但不能减少 conditioner 权重，也不能解决所有 FFN 激活峰值。若修改这些参数，应建立独立配置并三个臂一致，不能静默改掉冻结设置。

### 5.2 一张 A100 40GB：仅卸载 DiT 不足以说明完整流程能跑

conditioner 的静态权重量级已经高于单卡40GB预算。现有 `block_offload` 只处理 Transformer；它没有实现 conditioner 分片或逐层卸载。所以“DiT 能按两块卸载”不等于“完整 Ref2VA 请求能通过”。

保持原精度的候选路线包括：独立实现 conditioner 卸载/分片，或在能承载 conditioner 的设备上先生成并验证条件缓存，再把完全相同的缓存交给 DiT 阶段。两者都需要新的适配、收据和 dense 桥接。把 conditioner 或 DiT 量化能够改变内存条件，但会引入另一个数值变量，应作为独立实验。

降低分辨率或帧数可以用于工程 smoke；通过后仍需回到原 case 才能算本轮验证。若40GB路径尚未具备完整 conditioner 支持，应把失败定位到具体阶段，不应把它报告为稀疏方法失败。

### 5.3 两张 A100 80GB：分配独立阶段，不是显存合并

一种合理方案是一张卡负责 conditioner，另一张负责 DiT及其相邻解码阶段；在阶段边界传递经过验证的 pipeline state。两张80GB不是一个可任意分配160GB张量的设备，组件仍必须分别满足各自卡的驻留与临时内存需求。

官方给出了分离 conditioner 与其余工作流的两卡示例，示例针对 `t2va`。将同一思路用于本轮 `ref2va`，还必须保留引用媒体的编码顺序、状态和随机数消耗，并核对 state 中实际跨设备传递的字段，不能宣称官方示例已验证我们的 Ref2VA 路径。[官方两卡示例][h3-doc]

这种方案有助于减少重复主机传输，但不是当前单卡 runner 的已有模式。应把设备映射和传输时间纳入新的 manifest，先验证 dense，再接入作者 M5 和 functional M5。两张40GB也不能直接套用“两个大组件各放一张卡”的原精度方案。

### 5.4 主机内存与磁盘同样有门槛

CPU offload 需要在主机保存权重，加载和转换还可能产生暂存副本；模型快照、转换权重、离线条件和三臂输出会共同占用磁盘。当前作业文件中的主机内存和时限只是请求值，不是已验证的峰值预算。应分别记录加载、编码、去噪和解码阶段的失败位置，而非统一归为 GPU OOM。

## 6. kaiqin 约42GB路径：结构上可解释，执行上仍需桥接

私有证据入口：[engine][author-engine]、[转换器][author-convert]、[CLI][author-cli]。源码显示，该执行器接收离线 `condition-pt`，其中已有 prompt embedding、参考/初始 latent、token 与位置描述；去噪后释放 DiT，再加载 decoder。因此，约42GB的核心估计不包含完整 conditioner 阶段，也不等于运行峰值。

### 6.1 AdaLN 常量折叠成立的条件

记去噪噪声时间为 \(\tau\)，层为 \(\ell\)，模态 tag 为 \(m\)。这是 diffusion 时间，不是 RoPE 中描述媒体位置的物理时间。原调制可写为

\[
e(\tau)=\operatorname{TimeMLP}(\phi(\tau)),\qquad
A_{\ell,m}(\tau)=W_{\ell,m}\,\operatorname{SiLU}(e(\tau))+b_{\ell,m}.
\]

若权重、日程、条件噪声时间与 dtype/cast 次序固定，则 \(A_{\ell,m}(\tau)\) 不依赖当前 token 内容。可以对本轮所有实际时间值集合 \(\mathcal T\) 预计算调制表，再按原 token 的 timestep index 与 modality tag 读取。它替代的是固定日程上的重复投影与参数驻留，不需要改变 token 几何或训练权重。

数学函数相同不自动保证 GPU 逐 bit 相同：GEMM 形状、批量方式、cast 和后端都可能改变浮点舍入。应先沿原混精顺序生成表，再测调制张量和后续计算的误差。转换时间、表生成成本与缓存复用范围也要单列，不能当作不存在。

### 6.2 当前默认表没有覆盖本轮30点日程

已审计转换器的默认表收集50、25、20、12、8步的日程，并覆盖视频/音频 shift 与条件时间；不包含本轮30个 sigma 点的完整集合。engine 在未命中时还存在有容差的近邻查找。两点都意味着不能把现成表直接当成原main M5的数值等价替换。

桥接时应从**实际加载的两个 scheduler**导出全部时间数组和所有条件时间，保存其 dtype、值与 hash，据此重建表，要求每次读取命中原集合。不得通过近邻时间、插值或换成50点日程让程序“能跑”。若未来研究时间插值，那是新的近似方法与误差预算。

### 6.3 保持混精、文本refiner和输出语义

转换器不是无条件把全部原 tensor 转成 BF16；其余 core tensor 保留输入 dtype，time MLP按原权重dtype计算，AdaLN前再按原路径转换。engine仍保留文本refiner，只在固定prompt的generation起点计算一次。适配时应保持这些条件，不能被“pure BF16”描述误导。

缓存 refiner 的前提是输入、权重、mask、dtype和推理状态均固定。分阶段改变conditioning、修改model权重或启用随机层后，旧缓存就不再有效。输入投影、输出头及原position/RoPE也必须与官方dense路径逐项核对。

约42GB的文案未提供本轮峰值收据，GB/GiB也不能混读。它不足以证明40GB卡可完整驻留，更不能抵消运行时激活与路由空间。80GB上是有依据的接近选项，是否满足原case仍由完整运行决定。

## 7. 离线条件缓存必须保持 RNG 生命周期

官方H3请求使用一个generator，依次消耗条件噪声、目标视频噪声、目标音频噪声。相同seed只有在随机数消耗顺序也相同时，才对应同一请求。[官方 Generation constraints][h3-doc]

如果把conditioner/参考编码搬到另一阶段，却重新从seed启动目标噪声，或者跳过原本的条件噪声draw，视频和音频的初始latent可能已经改变。此时成片差异不能归给attention。

缓存方案至少选用以下一种可核验约定：

- 保存完整、已生成的初始video/audio latent及条件state，使三臂消费相同张量；或
- 保存每个随机阶段边界的generator state，恢复原设备/生成方式和draw顺序，再逐张量核对生成结果。

仅复制seed字段或分别建立三个同seed generator不够。缓存身份还应包括模型快照、预处理配置、原媒体hash、引用顺序、embedding、参考latent、noise timestep、position IDs、token tags、索引、mask和输出率信息。private bundle可以按允许范围存储，公共分支只保留schema与验证逻辑。

校准和shadow求值不应改变主轨迹generator状态、scheduler计数和真实模型调用数。新执行器或缓存接入前，要比较原始dense与改写dense的初始latent、refined text、各层hidden/QKV/RoPE、调制表、最终video/audio velocity，以及短轨迹和完整轨迹。先定位每一阶段的误差来源，再确定接受阈值；不能只看最终视频“相似”。

## 8. 最小执行顺序

1. **确认版本和资源。** 保持main M5固定提交；读取实际GPU容量、驱动与调度分配。校验本地模型snapshot、输入资产和完整软件身份，明确实际backend。
2. **跑原始dense资源门槛。** 选择一个原case，保持原几何、精度、30点日程和seed；记录加载、conditioner、DiT、解码各阶段。先用现有支持的placement，确认原始完整请求是否能结束。
3. **完成同机三臂。** dense通过后，在相同allocation和placement运行作者M5、functional M5。先验收保护与预算、合法候选/接受率、留出误差、数值重算控制和新增校准成本，再解释成片距离。
4. **按失败阶段适配。** 若资源门槛失败，明确是conditioner、DiT权重、激活还是解码。conditioner分片/离线缓存、两卡独立阶段或kaiqin桥接均为待实现的新路径；先完成其dense等价检查，再把三个臂统一迁移。
5. **扩展有归档对照的六case。** 保持同一配置与输出契约，再单独加入原第七种case作为新增端到端压力验证。不要把结构诊断记录当成既有端到端参考。
6. **进入真实速度阶段。** 接入经验证的同一稀疏kernel，核对mask、padding、重排/还原、RoPE与输出语义。分开报告router、kernel、DiT和完整请求；JIT/预热、重复次数、分位数、同步、显存和缓存命中规则一并保存。

这个顺序允许先完成可支持的本地配对研究。作者环境尚未完全还原时，结论限定为本地对照；取得作者收据后，再判断哪些差异仍影响归档质量或速度复现。

## 9. 一次性向作者索取的最小收据清单

以下仅是待索取清单，本文没有发送消息。

| 类别 | 所需内容 | 用途 |
|---|---|---|
| 运行归属 | main旧M5或kaiqin具体commit、实验id、完整CLI和实际生效配置 | 避免把不同版本结果混在一起 |
| 机器 | GPU具体型号、容量、数量、UUID、驱动；每任务可见卡；CPU/RAM；PCIe/NVLink与主要存储条件 | 判断容量、传输和速度差异；区分多case并行与模型并行 |
| 软件 | Python、PyTorch/CUDA build、Triton、FlashAttention、Diffusers、Transformers、Accelerate及媒体处理依赖的resolved版本或环境lock | 还原数值、解码与kernel选择 |
| 权重 | HF snapshot revision、各组件config、权重索引和可验证checksum；是否使用转换权重及转换程序版本 | 证明比较的是同一模型 |
| 请求 | 原case id、request/媒体hash、引用顺序、实际预处理输出shape、帧率和sample rate | 证明输入一致；内容在授权私有环境交接 |
| 随机与日程 | 实际seed、generator类型/设备、关键RNG state或初始latent、两个scheduler的真实时间数组 | 避免同seed但不同draw顺序和日程 |
| 执行 | dtype分布、实际backend/kernel、placement/offload、分片映射、head group/row chunk与相关环境变量 | 分离算法、数值与内存策略的影响 |
| 参考与计时 | 一组匹配的dense/M5原始输出和manifest；计时边界、预热/repeat、CUDA events或原始samples、峰值内存 | 建立可验证质量参考和同口径时间比较 |

## 参考与证据入口

官方资料使用本轮固定Diffusers提交，避免把后续文档更新当成历史运行事实：

- [MiniMax-H3 官方集成文档：工作流、日程、RNG和内存][h3-doc]
- [MiniMax-H3 官方Transformer：混精边界与计算结构][h3-model]
- [Diffusers attention backend默认值][attn-constants]
- [Diffusers attention dispatcher][attn-dispatch]
- [MiniMaxAI 模型仓库入口][h3-checkpoint]；该入口不是已确定的历史snapshot。

作者私有资料只以固定commit路径引用，需已有授权才能访问。本文的作者环境描述是文件审计结果，不是机器收据或独立GPU复现。

[h3-doc]: https://github.com/huggingface/diffusers/blob/f53d552036a0d1bd5570782a39cd40cfabf112bc/docs/source/en/api/pipelines/minimax_h3.md
[h3-model]: https://github.com/huggingface/diffusers/blob/f53d552036a0d1bd5570782a39cd40cfabf112bc/src/diffusers/models/transformers/transformer_minimax_h3.py
[attn-constants]: https://github.com/huggingface/diffusers/blob/f53d552036a0d1bd5570782a39cd40cfabf112bc/src/diffusers/utils/constants.py
[attn-dispatch]: https://github.com/huggingface/diffusers/blob/f53d552036a0d1bd5570782a39cd40cfabf112bc/src/diffusers/models/attention_dispatch.py
[h3-checkpoint]: https://huggingface.co/MiniMaxAI/MiniMax-H3
[author-main]: https://github.com/Nhckdvrl/omni-sparse-attn/tree/5c9e21f403f8d9a444028fda4137fc06bbee358b
[author-kaiqin]: https://github.com/Nhckdvrl/omni-sparse-attn/tree/9c96237b8070f809c386183d7ec287d59bf6c778
[author-engine]: https://github.com/Nhckdvrl/omni-sparse-attn/blob/9c96237b8070f809c386183d7ec287d59bf6c778/models/minimax_h3/engine.py
[author-convert]: https://github.com/Nhckdvrl/omni-sparse-attn/blob/9c96237b8070f809c386183d7ec287d59bf6c778/models/minimax_h3/convert_weights.py
[author-cli]: https://github.com/Nhckdvrl/omni-sparse-attn/blob/9c96237b8070f809c386183d7ec287d59bf6c778/examples/run_minimax_h3.py
