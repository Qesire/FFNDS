# D4 四族执行与证据审计

审计日期：2026-11-29。仓库：`Qesire/FFNDS`，固定 head：`d415e5ac091d982a891c116f004be64c597f72ad`。本次只读取代码和已公布结果；CPU 重算身份、计数与张量容量，未执行模型或 GPU。20 个引用源码/结果文件已按当前 Git tree 的 blob SHA-1 逐字节验证，记录见 `SOURCE_BINDING.json`。

## 1. 可以作出的肯定判断

四族已经执行了原定 C-only × P 底座的 2×2 完整闭环比较。每族五片，共 20 条新视频；另有五条 job 206224 的冻结参考原片。公开生成表中有 800 个逐源逐层码字指纹；CPU 重算确认两种 codec 的 sidecar/decoded 配对在全部 **400 个 anchor 对**上相同。这里的指纹覆盖 code、scale、basis 的真实字节，刻意不包含仅 sidecar 存在的精确 C_P。

当前结果已提供一种确定的机制分离：A31、rho、high attention、FFN、原生 P 教师和 P 最终覆写保持原路径，四族的变化集中在 low step 2 写入 C、step 3 读取 C 的边界。C64 与 INT8 的质量差因此可以归属于这个有界的表示/重构干预。P 策略配对则在相同 anchor 编码下比较了拟合时是否看见该编码的误差。

本轮公开证据覆盖**闭环视频质量**和**编码身份**。原方案另列的固定输入 P64/H448 机制回放、真实块尾缺陷与 next-attention 分析，尚未有本轮执行产物；不能把闭环终点分数代称这些局部机制量。这个边界直接决定下一步有区分力的计算应采什么，而不是阻止利用已有质量结果。

## 2. 原方案与真实实现对照

| 对象 | 实际执行 | 依据/边界 |
|---|---|---|
| 四族身份 | family ID 选择 C64/INT8 与 sidecar/decoded；其余配置固定 | `run_d4.py` 为特定四族适配器，记录 SPEC hash；并不是任意 recipe 的解释器 |
| 模型/FFN | `OptimizationConfig(name="frozen")`；真实 `wide8192` port | `runtime.py` 不启用 staged FFN、block streaming、joint159 或新 attention readout |
| high attention | 原 OUT-ABS | 新补丁只改 low_cache 和 low decode；high approximate 透传 |
| low anchor | 原 `MassCenteredLow.low_cache` 得 C、A、rho；只将 C 换为 EncodedHistory | 原 native anchor 输出由 `OnlineAttention.bind` 单独返回，不读取新 codec |
| A31 | BF16 `[40,31668,31]`，完整保留 | 每个 low anchor 断言 shape/dtype；未压缩或重训 |
| rho | FP32 signed 字段与原 fallback 保留 | wrapper 不修改 rho；原实现容许符合原语义的微小负 rho |
| C64 | C-only rank64 BF16；同一冻结 BF16 basis | 编码/解码均 FP32 GEMM，TF32 关闭；code 与重建 C 各自舍入为 BF16 |
| INT8 | 每原始连续 128 行、每 head/channel FP32 scale | 247 完整组加 52 行尾组；总 248 组；RNE、[-127,127]、零组 scale=1 |
| sidecar | 额外 `history.index_select(P)` 的 BF16 C_P | 解码后 `index_copy` 到完整重建 C 的 P 行；影响拟合底座 |
| decoded | 不保存精确 C_P；所有行使用同一解码 | 其 P 底座误差进入当前 ridge target |
| P 教师 | 每族自身当前 Q_P、全 K/V 的原 SDPA | 不是缓存标签，也不跨闭环轨迹借教师 |
| P 覆写 | 原 predicted.index_copy(P,truth) | 每个 low hit 额外 `torch.equal` 检查 P 恰等本次教师 |
| ridge | X=[1, BF16(phi_current)−A31]；alpha=64×0.1=6.4 | 原 CAL 不变，截距和其余列同受 alpha 惩罚 |
| 前三步 | initial、前三个 flow/latent hashes 等于冻结参考 | 每源完成前硬断言；新 C 只影响 step 3 |
| prefix fork | 没有启用 | 20 条候选均走完整四步请求；安全共享前缀仍是研究资产优化机会 |

这里的逐次断言通过，是执行记录的资格条件。公开 `D4_GENERATION_VERIFIED.json` 是摘要，仅展开 job、receipt hash、视频/RGB/final-latent/hash 和 40 层 code hashes；完整 `RESULT.json` 在学校 stage 写入更丰富的记录，其 counters 和 bytes 数组尚未同步进这个公开摘要。

本轮最终完成作业身份：C64 sidecar `213284`，C64 decoded `213226`，INT8 sidecar `213278`，INT8 decoded `213225`。应以生成验签表为准，而不是把早期 dispatch 文档里的三个作业号当作四族最终完成身份。

## 3. 恢复机制在真实代码中的位置

对一个 head 写出实际数学对象。low anchor 的中心化历史为

\[
C_0=\operatorname{BF16}\left[\bigl(Y_0-(1-\rho_0)S_0-\rho_0\mu_0\bigr)D_0^{\dagger}\right],
\]

其中 \(D_0\) 是 anchor V 的逐通道人口标准差，小于等于 \(10^{-12}\) 的标准差通道按原规则置零。hit 时读取当前 V 的 \(\mu_t,D_t\)，底座为

\[
B_t=(1-\rho_0)S_t+\rho_0\mu_t+\widehat C_0D_t.
\]

新 codec 先产出完整 BF16 \(\widehat C_0\)，再进入原已编译 decode 运算。其当前特征为 \(X_t=[1,\phi_t-A_0]\)，当前标签为全 key 原生注意力在 P 的输出。拟合残差后，P 还会最终覆写为当前教师。

因此 sidecar 并没有增加 P 教师的信息，也没有提高最终 P 行精度；两者这些操作相同。sidecar 提供的是**未压缩的拟合底座**。decoded 让回归 target 直接包含部署表示的误差，这才是本轮 P 接口比较的机制对象。

在共同当前输入的窗口里，令 \(E=(\widehat C-C)D_t\)，令

\[
K=X(X_P^TX_P+\alpha I)^{-1}X_P^T.
\]

不计最后 BF16 舍入时，sidecar 对非 P 的新增误差为 \(E_{\bar P}\)，decoded 为 \(E_{\bar P}-K_{\bar P}E_P\)。该关系可通过指定 P/H 面板逐项复算，但当前公开闭环汇总没有这些张量，所以尚不能给出本轮真实层上的 \(\|E-K E_P\|\) 或块尾作用值。

各族在 step 3 第一层有共同入口 latent，后续层会因非 P 差异改变 K/V、特征和教师。全程 same-code 身份仍成立，因为所有码字已在共同的 step 2 anchor 产生；它并不意味着 step 3 各层的当前 X 或标签相同。把这两种“相同”分清，才能既利用 2×2 闭环差异，又避免将它解释为所有层的固定输入回放。

## 4. 张量资源重算

下表均为 shape-derived 逻辑字节数，按 40 个 low 层同时驻留的 C/A/rho 字段统计。它不含 route、FFN 历史、模型权重、当前激活、分配器、工作区等。

| 字段 | 字节 | GiB |
|---|---:|---:|
| 原 C128 BF16 | 12,971,212,800 | 12.080383 |
| C64 BF16 或 C128 INT8 主码字 | 6,485,606,400 | 6.040192 |
| A31 BF16 | 3,141,465,600 | 2.925718 |
| rho FP32 | 202,675,200 | 0.188756 |
| INT8 FP32 scales | 203,161,600 | 0.189209 |
| C64 BF16 basis，静态 | 26,214,400 | 0.024414 |
| 精确 C_P sidecar | 26,214,400 | 0.024414 |

| family | C/A/rho/scale/sidecar 动态 GiB | 加上其静态 basis 的所列 GPU 驻留 GiB |
|---|---:|---:|
| 冻结 C128 BF16 | 15.194857 | 15.194857 |
| C64 decoded | 9.154665 | 9.179080 |
| C64 sidecar | 9.179080 | 9.203494 |
| INT8 decoded | 9.343874 | 9.343874 |
| INT8 sidecar | 9.368289 | 9.368289 |

C64 与 INT8 拥有同样的主码字预算；INT8 scale 是主码的 3.1325%。包含 C64 静态 basis 后，decoded 两族所列驻留只相差 **0.164795 GiB**。这为“保留 128 通道、降低数值精度”和“保留 BF16 精度、降到 64 维”的比较提供了明确的资源尺度。

sidecar 总量是 **25 MiB**，并非删除后就会取得明显整片资源优势的主体。它的研究意义主要在于拟合 target 的一致性。

`EncodedHistory.bytes()` 只算 numel×element_size。它不能识别 storage 别名、存活时间、分配器保留或其它模块状态；basis 在 40 层列表中预加载一次，各 history 只是引用，不能重复计成第二份 basis。当前公开摘要也没有这组 bytes 的实测值。上表因此是可复算的逻辑账本，不能称作峰值显存下降。

## 5. 真实执行成本与计时资格

每源完整生成强制断言 attention sites/anchors/hits/native P query rows = **160/80/80/5120**；FFN anchors/hits/tile rows = **80/80/8192**；新 low codec encode/hit/overwrite 检查各 40 次。本轮改变缓存表示，未减少这些原生/恢复调用。

当前是数值验收实现，具有三项具体成本：

1. 每个 low anchor 都执行 `history.fingerprint()`。该函数将完整 code、scale、basis 同步搬到 CPU 求 SHA。按实际 shape，一请求读取 C64 **6.064606 GiB** 或 INT8 **6.229401 GiB** 的 GPU 数据。这发生在 low_cache 内，属于生成窗口中的审计开销。
2. 每个 low hit 都先物化完整 BF16 C `[40,31668,128]`，单层 **309.258 MiB**。生产版可研究将 INT8 解码、明确 BF16 舍入、mass-base 运算按 tile 融合；完整参考路径已经提供了数值 oracle。
3. C64 编码、解码各增加约 **0.830158 TFLOP** 的 FP32 GEMM（40 低层，乘加按两 FLOP）；合计 **1.660315 TFLOP**。INT8不做这些 GEMM，但有分组 max/除法/round/scale 读写。C64 数学 rank 更小，不构成其墙钟一定更短的证据。

此外 INT8 每个 anchor 的 `valid.item()` 以及 low hit 的 `torch.equal` 都可能同步设备。最终 latent dump 位于 `model.render` 返回之后；它与内部 fingerprint 的计时归属不同。`D4_RESULTS.md` 明确写“当前无正式配对计时”，本轮公开新结果没有 wall、peak_allocated、peak_reserved 或 owned-cache 值。因此可肯定量化表示与低秩表示均能显著减少指定历史字段；正式速度和实际峰值竞争力由去除审计搬运后、原定同 allocation 完整请求配对决定。

本地旧归档 `joint_graph/generate.py` 的窗口为同步、reset peak、`pipe.generate`、同步；step flow/latent clone 在窗内，结束后才做 trace hash/video_digest。该文件可解释既有计时惯例，但本轮公开 generation 摘要没有展开学校 runner 源码身份，本文不以这个本地文件单独声明本轮 measured wall 的精确构成。

## 6. 已有资产与下一步有区分力的缺口

新的 `run_d4.py` 只有 `cal`、`video` 两个 action。CAL 对三源×40低层全 token 的 C 累积 FP64 \(C^TC\)，builder 按每源归一化再等权平均，求每 head 的 C-only top64；不混入 A31，也不做去均值。GPU reader 验证 `MODEL_CAPTURE`、rank64、model binding、各 basis 文件及 BF16 bit hash。当前仓库未包含实际 `STATS_MANIFEST.json`、矩阵 NPZ、basis MANIFEST 或新 P/H 面板内容；只有相应生成/验证代码与 stage/收据引用。

据此，最有增量价值的分析对象已经明确：固定同一当前输入、同一码字，在 P/H 上存下部署误差、恢复后误差，以及相同实际 Wo→gate→cross→LN→FFN 尾部作用。该证书会区分“codec 本身误差小”“P 拟合能消除的误差多”“后续块尾容忍该误差”这三种解释。当前五源终点数字已经有资格筛选主路线；固定输入证书负责将路线推进成有可解释机制的新构造。

若进一步用 A31 预测 C 来编码残差，现有新 CAL 的 \(C^TC\) 还不够，至少需同窗口 \(A^TA\)、\(A^TC\) 或真实 C/A 张量，并保留后续 BF16 舍入和 P 接口合同。不能根据 code hashes 反推出这些联合矩。

## 7. 可复算交付

- `recompute_runtime.py`：纯 CPU 重算，验证 20 份 canonical Git blobs、400 个 same-code pair、容量/元数据/GEMM 计数。
- `RUNTIME_RECOMPUTED.json`：机器可读结果与明确排除项。
- `SOURCE_BINDING.json`：当前 head、源码路径、Git blob SHA-1、SHA256 与原始 URL。
- `source/`：上述逐字节核验的输入快照。

本文没有创建新的模型结果，也没有将低层逻辑字节数代称全模型实测峰值。
