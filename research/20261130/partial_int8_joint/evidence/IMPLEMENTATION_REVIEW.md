# partial INT8 联合实现的独立审阅

## 当前结论与范围

已只读检查 `runtime/combo_runtime.py`、`eval_common.py`、`run_joint_eval.py`、`build_joint_binding.py`、`score_joint_eval.py`、`summarize_joint_eval.py`、`package_joint_videos.py`，以及冻结 u0-only/attention codec、历史 `ResidentJoint`/`exact_port`/生成参考、`diagnostics/run_joint_diagnostics.py`。没有启动 GPU 推理、生成新视频或修改运行代码。复算只涉及已有公共档案的分数与身份；实现者另行完成的 CPU 模拟明确不算真实视频或计时。

主要语义与身份链已可接受用于学校实际执行。审阅中发现的懒加载污染计时、初始化失败未落 ERROR receipt、当前 D/M 与旧质量基线未连接、timing/quality 版本未连接、评分失败与未运行混淆，以及并发打包读取/hash 不同版本的问题均已反馈并在后续源码中核到对应修正。**实际进程峰值、CUDA 释放、完整运行身份、官方分数与可播放视频仍待学校执行见证。**

## 已检查的实现语义

| 对象 | 检查结果 | 证据边界 |
|---|---|---|
| u0-only 分配 | `activate(F10/J11)` 直接调用已有 `u0_int8.make_port`；没有先显式建立 BF16 30.2 GiB 槽再追加压缩槽。`_Slots` 只量化 u0，保留 BF16 y0、z0k 和 u0-P64。 | 静态源码结论；GPU allocator 实际峰值尚未测量。 |
| FFN 探针 | `cached.u0[probes]` 返回 BF16 exact sidecar；全 token 命中用直接解码的 FP32 差分与 BF16 dub；最终当前 native P 输出覆写不变。 | 80 encoded / 80 exact-P reads / 80 direct anchors / 0 fallback 有运行时检查。 |
| attention 探针 | 新 low-cache 替换历史 C 为 `EncodedHistory`，`sidecar=False`；`decode_base` 解码整个 C，P 残差看见这一历史压缩误差。当前原生 full-key P teacher 和最终 P 覆写保留。 | 未把 attention decoded-P 扩散为 FFN decoded-P。 |
| 自身闭环 | 当前 `Experiment.render` 执行真实 HHLL；step2 锚点由候选自身前序输出产生。适配器没有读取冻结 M 的后续 latent/flow/cache。 | 第一原生步可一致；F10/J11 不应沿用 attention-only 的前三步一致结论。 |
| 轨迹清理 | attention bind 的 slots 位于每次 context 内，并在 finally 清空；FFN trajectory 在 finally 清 owner，bind 恢复原 hook。 | 正常与异常退出的结构已读；运行失败后可继续性未实测。 |
| 参数寿命 | 匹配 guard SHA 的 `resident.py` 将 slots、weights、selectors 放在 port 实例；`exact_port.prepare` 不全局缓存这些对象。全局 lookup 缓存为 128 KiB 表和编译 kernel，pointwise 缓存为 kernel。释放前、释放后及新建后 allocated 字节有运行记录入口。 | 未发现全局 memo 持有锚点槽；仍不能据此承诺 Python/CUDA 实际释放量。 |
| low-attention 字段容量 | 代码按每 128 token、每 head/channel 的 FP32 scale 编码；A31 与 rho 保留。 | 根 SPEC 曾误写 per-token-per-head，已反馈并由主代理修正。 |

历史底层来源来自提交 `2c4aa753761194994ee25ea8caba76a29445912d`，保存于 [implementation_source](implementation_source)；身份明细见 [IMPLEMENTATION_SOURCE_BINDING.json](IMPLEMENTATION_SOURCE_BINDING.json)。`resident.py` SHA256 为 `bce0d31d3f3c1c6981e55fbfed7846e993dd74e22176cac43378521efc7b218f`，`exact_port.py` 为 `dde8a2b4eff670c4e59c68f9b45ac5ad2139a1218e5221053e4abaeb383e8c43`，均与 u0-only 的冻结 guard 完全匹配。历史生成参考已经读到；实际学校 `generate_reference.py` 仍需按执行包约束核验。

## 正式计时的必要修正

`ResidentJoint.__init__` 令 `weights={}`；第一次经过每位专家的每层锚点时才调用 `prepare_static`，并增加 `new_packed_sites`。因此 `activate` 销毁 M00 port、再建立 J11 port 后，J11 的首请求会在被计时的轨迹内构造 80 个站点的静态张量。之后切回 M00 又有相同问题。

修正后的 `run_joint_eval.warm_for_formal` 按 `(arm, port_epoch)` 记录新激活 port，正式请求前完成窗口外 warm；每个正式 FFN 请求要求 `new_packed_sites == 0`。Dense 原生路径只需要首次 warm。准备次数、完成与尝试次数、setup 与 warm-request 秒数分别保留。实现者 CPU 控制流模拟在固定 108 个正式请求下得到 62 个附加 warmup，这不是实测成本，也不代表全部实验只有 258 个请求。

历史 `Experiment.render` 的 `record.wall` 从同步后完整 `pipe.generate` 开始，到同步结束，包含原生锚点、缓存构造、命中、VAE 解码和视频保存；CPU trace/video 哈希、receipt 写入位于这一窗口之后。新 wrapper 的外层 `perf_counter` 还包含这些收尾操作。汇总继续使用原冻结 `record.wall`，没有把 wrapper 时间混入。质量用 final-latent CPU capture 被正式计时拒绝；codec 关闭的是大码字 fingerprint/D2H，实际 scale 合法性检查的标量同步仍执行并明确记录。

新 D4/M00 的既有 warmup 和正式输出会比较原 50 源索引中的完整 decoded-RGB hash，不额外增加身份生成请求。timing 汇总核 cohort SHA、protocol SHA 与当前 adapter SHA，并记录 timing run SHA。每源先对三轮秒数作算术均值，再对来源的 `mean_reference_seconds / mean_candidate_seconds` 作几何平均；沿用原来源簇分层 bootstrap。此处的统计单位是 12 个来源，不是 108 次请求。

单独 `peak` 子命令只创建一位待测臂；独立 D4 进程不会提前实例化 attention CAL。它报告初始化峰值、正式请求 allocated/reserved、逻辑槽及设备。其他臂之间切换的共享进程峰值只作描述，不能替代五个独立进程的对比峰值。

## 旧 D4/M00 视频与 700 个分数复用

已精确保存原 50 源公共 cohort、CSV、summary、video index、school execution 与 metric audit。所有 1050 个旧分数在 CSV 和 summary 的源/维度/臂对应位置逐浮点完全相同；D4/M00 子集共 100 个完整视频、700 个分数，见 [REFERENCE_REUSE_INDEX.json](REFERENCE_REUSE_INDEX.json)。复算入口为 [build_reference_index.py](build_reference_index.py)，来源绑定为 [REFERENCE_REUSE_SOURCE_BINDING.json](REFERENCE_REUSE_SOURCE_BINDING.json)。

共同 generation-run SHA 为 `83d930ff0498db91d8facd66b0108e020afe7a40e4dbfd3339f13e252a028a9f`；原 metric-binding SHA 为 `bf79e3dc47b11a35a5c9ef3c238a3cb37ca01205d3357bcc4d5453ca25cc951e`；原 metric-scope SHA 为 `bf008598e5183cf6b0c88a08f8b525b6341acc65e890b4bb620562883654de1d`。原 evaluator 的 SHA 为 `70de41c15205f3fd58ed150396252b081b556915fc6ec163e0b0335a9b80e4db`，与当前 snapshot 相同。**QUALITY_50_SUMMARY 中的 `scorer_sha256` 是汇总器身份，不是这个 evaluator 身份。**

`build_joint_binding.validate_reuse` 已实现上述原 metric-binding 完整 SHA、正文 evaluator/scope、generation/cohort、输入和 MP4/RGB 一致性检查。`artifact` 要求原 run、原 full-method sidecar 与原 receipt 相符，原始 bytes 不修改；另在新 binding 中重定位最终 latent 路径并验证 hash。builder 实际完整解码 250 个视频后才标记 RGB 已验证。当前 evaluator 继续验证真实模块、模型资产、版本和预处理。身份不匹配时可选择 `--rescore-baselines`，在同一当前环境下重评分五臂的相同原片。

生成首先出 1095，不改变评分输入顺序：builder 按原 cohort 顺序构造 `records/sources`。这保留了旧 evaluator 每臂重置一次随机种子后顺序消费输入的条件。公共索引仍不代表本地已经解码学校原片或读到完整旧 binding，以上是准备执行的强制检查。

## 评分、失败与统计状态

`score_joint_eval.py` 在独立子进程调用冻结 evaluator，逐维保存 RUNNING / COMPLETE / ERROR attempt、退出码、日志和绑定身份。冻结 evaluator 的每臂部分结果只允许在相同完整 binding SHA 下恢复。汇总器把尚无结果且无 attempt 记为 NOT_RUN，把失败 attempt 或非法分记为 ERROR，把已经尝试但缺分记为 INCOMPLETE；均保留实际 n、缺失源与可用配对均值，不填零，也不据此 PASS。

七维统计核通过 `FunctionType` 只替换臂名和比较集合，保留原 `quality_summary`、`inspect_metric_rows`、容差与分层抽样。一次 10000 × 50 的索引贯穿全部臂和维度；J/M00 与 J/D4 各自给出七维判定，不能互相替代。交互量 `J11-F10-A01+M00` 只给源级值、均值和区间，不给它虚构非劣结论。原标签子集与各层描述另列。

生成 driver 在 GPU 初始化前建立初始运行 receipt，异常被记录为 ERROR；成功与已尝试请求数分别统计。独立峰值任务预先写 requested_arm/source，port 激活前另记 active_activation；分配或渲染失败会把对应 RUNNING attempt/activation 改为 ERROR，因此未进入 forward 的内存准入失败也能归属到正确臂。原始 partial runs 保留，不能把失败运行或尚未评分的来源从固定 50 源中选择性删除。

## 完整视频、latent 与时间指标

`run_joint_diagnostics.py` 有实际计算路径：读取带 hash/shape/dtype 的 CPU step3 最终 latent，计算 `||z_candidate-z_reference||₂ / ||z_reference||₂`；使用冻结 decoder 验 MP4、RGB、帧数、几何；以完整 81 帧的总 MSE 开方得到 RGB RMSE，再除 255；计算 80 个相邻差分的 RGB MAE；使用固定 Farneback helper 保留逐帧/16 帧窗口的时间、空间和运动指标。光流使用 uint8 输入且最长边缩至 320，其单位不能写为原分辨率像素。

每源对 D4 和 M00 共八个非自身配对。全片 RMSE 与 helper 的平均逐帧 RMSE 被分别表述，没有混为同一估计量。latent 四格交互量保留为完整轨迹的数值非加性，不唯一归因于某个物理机制；这些诊断不自行给出视频质量接受结论。

新 builder 与 diagnostics 的字段契约已逐项对应：`analysis_arms`，每行 `source_id/stratum/image_sha256/prompt_sha256/seed`，每臂 `path/sha256/rgb_sha256/full_method_receipt/full_method_receipt_sha256/final_latent`。复用的 D4/M00 必须具备实际旧 final-latent 文件及其 hash；代码没有用公开 scalar L2 反推张量。实际这些文件能否从学校归档取得仍需执行核验。

`package_joint_videos.py` 可以在质量运行尚未完成时交付 1095 的 J11/M00/D4 完整原片，后续加 F10/A01；完整交付要求 250 个原片。打包前实际完整解码验证，硬链接或复制原 bytes，不截帧、不改尺寸、不重编码。HTML 提供同步播放和原片下载。原预定 24 个源生成 J/M 与 J/D 共 48 组盲审，分层平衡 A/B 位置，评审 key 独立保存；空白人审表保持 NOT_REVIEWED。重打包要求已有 REVIEW_KEY 完全相同，按 pair_id/source 校验并保留已填 CSV 字段及额外列，不覆盖为新的空表；已填条目只标为存在或部分填写，不伪造质量接受。运行 JSON 的解析与 SHA 使用同一次 bytes 快照，避免持续出片的并发更新造成版本错配。本地没有真实视频，播放器播放能力未实测。

## 实际执行待验

- 学校真实 runtime、模型、fit、原完整 run/binding/视频/latent、评分 scope 与资产的可用性及 hash 检查结果。
- 新三个质量臂的自身完整 HHLL、所有计数器、A01 前三步身份与 F10/J11 仅原生第 0 步身份。
- 108 个正式计时请求无 lazy packing，实际准备开销、D/M 完整 RGB 同一性、allocator 释放与五个独立峰值。
- 三个新臂的 1050 个真实质量分、诊断、实际原片解码／播放与人审。没有这些产物就不能称 J11 获得质量或速度收益。
- 新学校并发作业 217764/217765 是 BF16 FFN + attention exact-C_P 的另一个五源四臂批次；没有进入本包的 J11 实测或 700 分复用索引。

本审阅对应文件的 SHA256 记录在 [IMPLEMENTATION_REVIEW_BINDING.json](IMPLEMENTATION_REVIEW_BINDING.json)，并核对实现者既有 CPU_VALIDATION 对各 Python 文件的版本绑定；没有另外扩大模拟或测试范围。本审阅的“通过”仅指已读代码与归档身份中没有发现对应语义冲突，不能替代 GPU 运行、正式测量、成片或人审证据。
