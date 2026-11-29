# 四步 u0-only INT8 + C128 INT8 decoded-P：实际评测入口

状态：代码、冻结依赖、CPU 控制流和统计核验已完成。当前工作区没有 Torch、GPU、学校模型/输入挂载或学校提交连接；这里没有生成新的模型视频、七项评分、实测时间或显存峰值。`CPU_VALIDATION.json` 明确标为 CPU 验证，不能当成模型结果。

此入口服务本目录的五臂方案。并行学校作业 `217764/217765` 的四臂、五源、attention exact-C_P 方案保留原身份；它没有本候选的 u0-only FFN 与 decoded-P 组合，不能作为 J11 的完成收据。

## 1. 实现与冻结依赖

| 文件 | 实际职责 |
|---|---|
| `combo_runtime.py` | 沿原四步模型闭环执行，按臂分配一个 FFN port，在原 low-cache 接口安装 C128 INT8 decoded-P |
| `run_joint_eval.py` | 固定 50 源质量出片；固定 12×3×3 正式计时；单臂独立进程峰值 |
| `build_joint_binding.py` | 绑定 250 个原片与 final latent；核查旧评分上下文，严格复用 700 个 D/M 分数，或五臂统一重评分 |
| `score_joint_eval.py` | 直接调用封存的 `eval_anchor10.py vbench`，保留每维尝试、失败日志和原 evaluator 的可恢复 parts |
| `summarize_joint_eval.py` | 复用原分层配对 bootstrap、95% CI、−0.005 边界和三态判据，增加两主比较与析因交互 |
| `package_joint_videos.py` | 首个 1095 三路或五路完整原片、同步播放器、全 250 原片、固定 48 个盲评对 |
| `verify_cpu.py` | 无 Torch 的队列、接口契约、暖机、失败记账与统计边界核验 |

`source/` 的 15 个文件保持 Git 原始字节。`SOURCE_BINDING.json` 绑定仓库 `Qesire/FFNDS`、commit `a6906e8f69aaf3e2e3e80a9fc68bce0dd4942f90`、每条原路径、Git blob、SHA256 和字节数。运行器不修改任何旧执行器。

底层 resident/exact_port 的精确历史字节及来源位于 `../evidence/implementation_source/` 与 `../evidence/IMPLEMENTATION_SOURCE_BINDING.json`。核查表明缓存 slots、80 站 prepared weights 由 port 实例持有，没有发现全局保留 anchor slots 的结构。真实显存仍以新独立进程测量为准。

### 数值接口

| 臂 | FFN | attention |
|---|---|---|
| D4 | 原生 | 原生 |
| M00 | 原 wide8192 BF16 | 原 high OUT-ABS / low mass-centered BF16 C128 |
| F10 | **仅 u0 INT8**，y0/z0k BF16 | 同 M00 |
| A01 | 同 M00 | high 不变，low C128 INT8 **decoded-P** |
| J11 | 同 F10 | 同 A01 |

FFN 直接调用原 `u0_int8.make_port(scope)`：沿每 token 的 5120 通道分成 128 通道组，先将 scale 舍入到 BF16，再 RNE 编码；原 FFN P64 u0 sidecar 保留。非 P 命中计算先做 FP32 `now − code × BF16_scale`，随后同时产生原来的 BF16 `dub` 与 FP32 `du`，没有先将 decoded u0 舍入为 BF16。

attention 调用原 `d4_codec.encode(..., basis=None, sidecar=False)`。FP32 scale 的分组轴是 **head × 128-token group × channel**，全尺寸 scale 为 `[40,248,128]`。解码乘法为 FP32，写回 BF16 C128，然后进入原 `decode_base`；历史 P 行来自同一个部署解码。当前全 key P64 教师、原 Schur fit、BF16 权重和最终 P overwrite 均由原模型执行。没有加入新的恢复 gain，也没有读取旧候选的中后段 flow 或缓存。

F10/J11 从 step 1 开始改变 FFN，后续 step 2 原生锚点沿各自状态生成；它们只要求相同初始噪声和 step 0 原生结果。A01 只在最后一步改变 attention，所以还核对前三个 flow/latent 与 M00 一致。

生产和计时关闭 codeword fingerprint 及整码 D2H、all-layer profile、route archive 和额外轨迹保存。原 codec 的 `valid.item()` **单标量 scale 有效性同步仍在实际路径内**，并计入候选时间；收据把它与整码 D2H 分开记录。质量任务只另外捕获自己的最终 latent，正式计时不启用该捕获。

## 2. 学校运行所需现有资产

所有路径由实际学校归档提供，不猜测私有路径：

- `RUNTIME`：原 job-201500/206224 可运行目录，含 `generate.py` / `generate_reference.py`、attention 实现、FFN release 和 LightX2V 依赖。原 FFN 的 sealed-source guard 会校验实际 `resident.py`、`exact_port.py`、`fourstep_anchor.py`、`fourstep_hit.py`。
- `FIT`：原冻结 fit，`FIT.sha256` 的 SHA256 必须是 `725e431a31b5bb339148ad8d09ca1d94f44053ea09d7baa3e77a84a0242a6cb1`。
- `COHORT`：原 50 源 private cohort，含真实图片路径与 prompt。文件 SHA256 为 `b49634f7e39eff8b76ffb6130129dd6316606f9ed703c8b13eab2d0a2333289f`，不是已去除 prompt 的 public cohort。
- `OLD_RUN`：原完整 job-206224 生成收据，可为 JSON 或 gzip；解压后 SHA256 为 `83d930ff0498db91d8facd66b0108e020afe7a40e4dbfd3339f13e252a028a9f`。
- `OLD_OUTPUT`：上述原始 output root。脚本由每个 receipt 的 `record.group` 解析原 MP4、原 JSON、full_method sidecar 和 final_latent；可以重定位归档，不改旧 sidecar 字节。
- `OLD_METRIC_BINDING`：原完整学校 metric-binding 正文，SHA256 `bf79e3dc47b11a35a5c9ef3c238a3cb37ca01205d3357bcc4d5453ca25cc951e`。
- `METRIC_SCOPE`：原七项 evaluator 的实际 scope，SHA256 `bf008598e5183cf6b0c88a08f8b525b6341acc65e890b4bb620562883654de1d`，含官方 metric 模块、权重、package versions、图片目录和预处理身份。封存 evaluator 本身还会校验这些实际文件。

旧 D/M 输入、100 个 MP4/RGB 双 hash、700 个分数已在 `../evidence/REFERENCE_REUSE_INDEX.json` 对齐。构建评分绑定时仍读取实际旧 metric binding 并验证视频字节，不能仅凭 public 索引宣称复用成立。

## 3. 出片：1095 先交付，随后完成 50 源

在现有学校 GPU 环境中，把下列 shell 变量设为真实资产路径；`ENTRY` 指向本仓库本目录，`OUT` 是新结果目录。这里只给运行入口，不提交或取消任何学校作业。

```bash
python "$ENTRY/run_joint_eval.py" quality \
  --runtime-dir "$RUNTIME" --fit-dir "$FIT" --cohort "$COHORT" \
  --previous-run "$OLD_RUN" --archive-root "$OLD_OUTPUT" \
  --out "$OUT/QUALITY_RUN.json"
```

队列先执行 `vbi_1095/J11`，再该源 F10/A01，其余源回到冻结 cohort 顺序并循环六种臂排列。1095 属于既定 50 源，**不是额外样本，也不是继续实验的画质门**。全部新增请求为 3×50=150。

第一个 J11 完整视频落盘后即写出 `FIRST_VIDEO_READY.json`。可在剩余生成继续时另行执行：

```bash
python "$ENTRY/package_joint_videos.py" \
  --run "$OUT/QUALITY_RUN.json" --source vbi_1095 --out "$OUT/review1095"
```

结果是可播放的 `index.html`、`vbi_1095.html`、81 帧原片和 `ORIGINALS_MANIFEST.json`。此时至少 J11/M00/D4 三条；之后重跑同一打包命令可加入 F10/A01。每条视频先核物理 MP4 hash、全 81 帧 RGB hash、832×464 和 16 fps，再原字节硬链接或复制。播放器联动播放、暂停与进度；没有重编码、缩帧或插帧。运行收据通过一次读取同一 JSON 字节获得快照和 SHA，避免在生成并发更新时混用两个版本。

质量运行按请求原子保存已完成状态、每条原收据和最终 latent；每次尝试在调用 render 前记账。`requests` / `total_generation_requests_completed` 表示完成请求，`requests_attempted` / `total_generation_requests_attempted` 保留失败尝试。初始化/加载/内存准入失败也写 ERROR；峰值任务保留所请求的臂和源。

**生成入口当前没有 resume 模式。** 失败收据和已有原片保留，禁止按画质挑选重试；技术失败需要先定位，再用清楚标识的新运行处理，不能把多个择优结果拼成原定一次样本。可恢复的是下述冻结评分器的 exact-bound per-arm parts。

## 4. 同卡正式计时与独立峰值

正式计时单独进程运行，不进入质量 tensor capture 路径：

```bash
python "$ENTRY/run_joint_eval.py" timing \
  --runtime-dir "$RUNTIME" --fit-dir "$FIT" --cohort "$COHORT" \
  --out "$OUT/TIMING_RUN.json"
```

保持原 12 源、三轮、六排列，D4/M00/J11 共 108 次正式请求。每个源都在每个序位见到每个臂一次。**D4 与 M00 重跑在同卡同会话，不能用历史秒数作分母。** 原完整请求 `record.wall` 是主计时，同时保留原四步 CUDA event 与外部完整 wrapper 用时。

切换 BF16/partial/native 时先释放旧 port，收集垃圾并清空空闲 allocator cache，再建新 port。resident 的 80 站静态权重在第一轮 native anchors 懒打包，因此每个新 port 在正式窗外做一次完整暖机；正式收据必须 `new_packed_sites == 0`。D/M 的这些现有暖机和正式请求还直接核对旧冻结 RGB 身份，不增加身份检查生成请求。

当前固定队列的 CPU 控制流复算为 **62 次额外计时暖机**，所以无失败时计时任务实际执行 170 次生成。它们的次数与 `wall` 都独立记录，不能把 258 core requests 当作全部计算预算。质量 150 + 正式 108 + 计时暖机 62 = 320；以下五个独立峰值进程各一暖机一测量，另加 10，共 330 次的规划量。真实结果以运行收据的 attempted/completed 账本为准，初始化、编译、打包和评分还有额外耗时。

每条峰值命令必须启动**新的 Python/GPU 进程**：

```bash
for arm in D4 M00 F10 A01 J11; do
  python "$ENTRY/run_joint_eval.py" peak \
    --runtime-dir "$RUNTIME" --fit-dir "$FIT" --cohort "$COHORT" \
    --arm "$arm" --source vbi_1095 --out "$OUT/PEAK_${arm}.json"
done
```

独立 D4 不加载未使用的 attention calibration 或 FFN slots。记录实际 max allocated/max reserved、设备与容量、FFN 槽字段和低 attention 载荷、请求是否准入成功。`init_peak` 仅描述 **Experiment 构造完成、建 port/calibration 之前**的峰值，不是全部启动过程总峰值；setup 另外记录构建前后 allocated 与时间。最终比较用暖机后的完整请求实测峰值，静态 33.6234 GiB 字段预算不能替代峰值结果。

## 5. 七项评分、两主比较与交互

```bash
python "$ENTRY/build_joint_binding.py" \
  --run "$OUT/QUALITY_RUN.json" --cohort "$COHORT" \
  --metric-scope "$METRIC_SCOPE" \
  --metric-scope-sha256 bf008598e5183cf6b0c88a08f8b525b6341acc65e890b4bb620562883654de1d \
  --previous-metric-binding "$OLD_METRIC_BINDING" --out "$OUT/METRIC_BINDING.json"

python "$ENTRY/score_joint_eval.py" \
  --binding "$OUT/METRIC_BINDING.json" --out "$OUT/scores"

python "$ENTRY/summarize_joint_eval.py" \
  --binding "$OUT/METRIC_BINDING.json" --scores "$OUT/scores" \
  --timing "$OUT/TIMING_RUN.json" --out "$OUT/SUMMARY.json"
```

若旧 metric binding 正文或环境身份不匹配，用 `--rescore-baselines` 代替 `--previous-metric-binding`，并给出实际新 scope 与它的 SHA；对同一 250 原片统一重评分，不混用两个 scorer 上下文。正常复用时新评分为 1050 格，旧700格对应原 D/M；重评分则共1750格。

评分 binding 的 records 恢复原 cohort 顺序，1095 提前出片不改变官方 metric 的输入顺序与随机数消费。官方七项函数、预处理、权重、归一化和 seed 都沿原 evaluator。`score_joint_eval.py --dim imaging_quality` 等可单维续算；每次尝试保留日志与独立 ERROR/COMPLETE 状态。缺结果不能写成零，也不能把失败作业标成未运行。

原统计核保持 17/16/17 分层、10000 次配对重采样、seed20261127、相同 indices 作用所有臂和维度、95% percentile pointwise CI、−0.005 容差及原浮点边界。主比较 J11/M00 与 J11/D4 分别给 PASS/FAIL/INCONCLUSIVE；F10/M00、A01/M00、J11/F10、J11/A01 解释分量。逐源 `J11 − F10 − A01 + M00` 是指标非加性，不能单凭它认定唯一物理误差机制。已暴露50源明确标 matched extension，不称新的确认性样本。

## 6. latent/RGB/动作诊断与完整盲评

父目录的诊断入口复用封存 `pixel_distance/decode` 与已有 Farneback，在所有81帧/80个相邻变化上计算，不进入正式计时：

```bash
python "$ENTRY/../diagnostics/run_joint_diagnostics.py" \
  --binding "$OUT/METRIC_BINDING.json" --out "$OUT/DIAGNOSTICS"

python "$ENTRY/package_joint_videos.py" \
  --run "$OUT/QUALITY_RUN.json" --all --blind --out "$OUT/review_all50"
```

诊断绑定真实 final latent，包含相对 L2、RGB RMSE、temporal delta 和既有运动度量；它们用于解释，与七项质量判据和人审分开。

完整包保留 250 个方法原片。24 个固定盲审源每层8个，形成 J/M、J/D 共48对；每层每比较 A/B 位置各4次。`blind/index.html` 只显示 A/B，方法映射保存在独立 `REVIEW_KEY.json`。初始 `REVIEW_FORM.csv` 的人审项为空；重打包核对 pair/source 和原 A/B key，保留已有填写和附加列，新增行才补入，不覆盖用户评审，也不自动填 PASS。

## 7. 已做验证与边界

```bash
python "$ENTRY/verify_cpu.py"
```

实际执行已验证15个 frozen Git blobs、150个唯一质量请求、1095/J11首位、36组108个正式请求、62次模拟暖机、正式 lazy-pack 为零的控制流、F/J 与 A 的不同步契约、失败尝试计数、原 CI 边界、交互零值和评分 ERROR 传播。所有新 Python 文件及 CLI 均可在无 Torch 工作区加载。

这些检查证明代码和 CPU 统计/调度契约的一致性；实际 CUDA admission、kernel 数值、80/80路径、250原片、七项分数、峰值与在线播放都待学校运行。运行器将对应真实证据写回收据，缺项保持 NOT_RUN/ERROR，不从旧 all-INT8 或 sidecar 作业转写为本候选结果。
