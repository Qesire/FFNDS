# 四步推导续篇：由已有端点构造连续恢复与条件缓存

日期：2026-11-29。延续 [R27 四步分析](../d4_recovery_and_conditional_cache/README.md)。本轮起点为研究分支提交 [541ce42](https://github.com/Qesire/FFNDS/commit/541ce42a51202d532dd960348d8339cda8d45819)，原模型证据为 d415e5ac091d982a891c116f004be64c597f72ad、D4 评分作业 214157。这里继续推导和实现研究原型，没有新增 Wan/GPU/视频运行。

## 1. 四步已完成完整分析，结论还可以继续推进

R27 已完成五源四候选加冻结对照的 175 项评分复算、25 条末端诊断、码字身份核查、实际执行审计和两类新构造。本轮又从三份原始 JSON 独立复算；逐源均值与上传汇总最大差 2.22e-16，同 codec 的两种接口之间共 400 对逐层码字哈希全部一致。使用的 R27 发布快照 58 个文件与当前研究分支的 Git blob SHA 全部匹配。

五源是 vbi_0632、vbi_0016、vbi_1095、vbi_0440、vbi_0616，seed 42，均为已暴露开发来源。参照是冻结四步 FFN/attention 方法，包含原 BF16 C128 历史；不是原生 Dense。

| 表示 / P 拟合底座 | latent 相对 L2 | RGB RMSE | temporal delta MAE |
|---|---:|---:|---:|
| C64 BF16 / 精确 C_P | 2.541161% | 0.01980104 | 0.01231325 |
| C64 BF16 / 解码 C_P | 2.354217% | 0.01952588 | 0.01221274 |
| C128 INT8 / 精确 C_P | 0.752046% | 0.01674112 | 0.01122616 |
| C128 INT8 / 解码 C_P | 0.732097% | 0.01679338 | 0.01124649 |

这张表支持以下具体判断：

1. **在当前预算和五源上，保留全部 128 个通道的 INT8 更接近冻结生成轨迹。** 相同 P 接口下，三个端点距离均在 5/5 源下降；latent 均值下降 70.4054% / 68.9028%。C64 与 INT8 主码均为每 token/head 128 bytes，含 A31、rho 和基/scale 的所列 low 状态仅相差 0.164795 GiB。
2. **C64 的恢复器应看见部署中的解码缺陷。** 同一码字下，decoded 接口的三个距离均在 5/5 源下降，latent 均值下降 7.3566%，美学分均值上升 0.124249 pp。
3. **INT8 的两种接口各有优势，适合引入连续校正强度。** decoded 的 latent 在 3/5 源下降、均值下降 2.6527%；RGB 在 3/5 源下降而均值上升 0.3122%；temporal delta 仅 1/5 源下降、均值上升 0.1811%。这些观察为按当前残差选择强度提供动机，还没有测得新选择器的模型收益。

视频质量维度单独保留：INT8 相对 C64 的背景一致性在 sidecar 下 5/5 下降、均值 -0.637085 pp；decoded 下 4/5 下降、均值 -0.314087 pp。INT8 decoded 相对 sidecar 的美学在 4/5 源上升，但 vbi_0440 下降 1.400352 pp，使五源均值为 -0.036485 pp。四族通过原数值门，原片人审仍记录 HOLD_REVIEW。latent 距离支持轨迹保真判断，视频品质由评分各维度和原片共同解释。

完整复算见 [EVIDENCE_REVIEW.md](EVIDENCE_REVIEW.md) 与 [REPRODUCIBLE_RECOMPUTATION.json](REPRODUCIBLE_RECOMPUTATION.json)。

## 2. 四步给出的特别清楚的计算边界

新 codec 在 step 2 的 low anchor 写入，锚点调用仍返回 native 输出。runner 强制核对初始状态、前三步 flow 与 latent 同冻结参考一致。实际干预因此发生在 step 3 的 low 专家 40 层，随后经过输出头、scheduler 与 VAE。每个 low 缓存只使用一次。

在最后一次去噪内部，早层输出会改变后层 selected、特征、教师与 FFN 输入。因此同码字配对固定了历史信息，逐层机制分析仍需使用共同当前输入。

归档的 Wan22StepDistillScheduler 最后更新为

\[
z_4=z_3-\sigma_3v_3.
\]

同源各臂的 z3 相同，在实数模型中

\[
\boxed{\Delta z_4=-\sigma_3\Delta v_3.}
\]

实际执行还包含 FP32 乘法和减法舍入。这使 D4 的末端 latent 差异直接对应最后一次 denoiser 输出差异；后面已经没有另一去噪调用。相同源内的差分夹角及绝对距离排序可以由此对应，latent 相对 L2 与 flow 相对 L2 则使用不同的归一化分母。

这也是四步与 Native40 的分析分工：四步更适合隔离最后一次调用中的表示和恢复作用；40 步还要同时分析多次命中、刷新策略以及误差沿去噪时间的传递。

## 3. 新方法：共享一个恢复器，闭式选择压缩校正强度

### 3.1 恢复实际对象

固定一个 low layer/head 和共同当前输入。N=31668 个 token，通道宽 d=128，A 和当前 Phi 的宽度为 31，X=[1,Phi-A] 的宽度为 32，P 抽取固定 64 行。A 是已存的锚点特征，C 是已存的归一化历史缺项，rho 是冻结的锚点系数。

记当前 selected 为 S，当前 V 的逐通道均值与标准差为 mu、D，当前 P 上 native teacher 为 Y_P：

\[
Q=(1-\rho)S+\rho\mu,\qquad
B=Q+CD,\qquad \widehat B=Q+\widehat C D.
\]

保存原 BF16 C_P，只需所有 40 low 层合计 25 MiB。在 hit 时形成

\[
r=\frac{Y_P-B_P}{\gamma},\qquad
q=\frac{(C_P-\widehat C_P)D}{\gamma}.
\]

r 是原方法需要恢复的残差，q 是新增存储缺陷；两者允许相关、同向或相消。当前 native teacher 与历史精确 C_P 是不同的信息。

沿用原 alpha=6.4，令

\[
R=(X_P^\top X_P+\alpha I)^{-1}X_P^\top,\qquad
\Gamma_r=Rr,\quad\Gamma_q=Rq.
\]

定义

\[
\boxed{
\widehat O_\eta=
\widehat B+\gamma X(\Gamma_r+\eta\Gamma_q),\quad 0\le\eta\le1,
}
\]

最后按原方法将输出转 BF16，并以本步 native teacher 覆写 P。

eta=0 对应精确 C_P 的 sidecar 接口，eta=1 对应实际 decoded 接口。两路系数在 32×128 的小空间合并，全 token 仍只有一次 X 读出。

R27 的 beta 方法改变压缩分量的正则化谱；这里直接调整该分量的整体强度。eta 是只作整体缩放、选择可闭式计算的更简参数化；它与 beta 族一般互不包含，beta<alpha 等情形仍属于另一类谱调整。

### 3.2 让强度适应总误差，而非只适应压缩缺陷大小

令 H=X_P R、h_i=H_ii。对固定设计和固定绝对 alpha，ridge 的留一残差为

\[
e_{r,i}=\frac{r_i-(Hr)_i}{1-h_i},\qquad
e_{q,i}=\frac{q_i-(Hq)_i}{1-h_i}.
\]

对留出的行，真实缺陷 q_i 一直存在；从其他 probe 预测的校正才由 eta 控制。所以正确联合误差是

\[
a_i-\eta b_i,\quad
a_i=e_{r,i}+q_i,\quad
b_i=q_i-e_{q,i}=\widehat q_i^{(-i)}.
\]

最小化其平方和得到

\[
\boxed{
\eta_*=
\operatorname{clip}_{[0,1]}
\frac{\sum_i\langle a_i,b_i\rangle}
     {\sum_i\|b_i\|^2}.
}
\]

分母为零时取 eta=1；该目标对此方向没有区分。分子衡量预测校正与原有总误差是否对齐，分母衡量校正本身有多大。这个对象直接表达了为什么“压缩误差大就多补偿”不够完整：是否有利由总误差与校正的关系决定。

固定 X、alpha 和舍入前目标时，凸二次函数给出

\[
\operatorname{PRESS}(\eta_*)\le
\min\{\operatorname{PRESS}(0),\operatorname{PRESS}(1)\}.
\]

这是选择函数的数学性质；同一 PRESS 不能再当独立测试分数。其在 H448、后继模块和视频上的作用应按真实数据判断。

### 3.3 实现与资源已经具体化

[NumPy 原型](continuous_joint_recovery.py)已通过 [独立逐个留出重拟合](verify_continuous_joint_recovery.py)。最大恒等式误差 1.0644e-14，覆盖满秩与秩亏、两个端点、严格内点、残差相消、零缺陷、scale_r、零标准差通道及最终 P 覆写。证据为合成 CPU 算术，不包含 Wan 激活。

[独立 Torch 适配器](codec_gain_runtime.py)保留真实 schur_fit 的运算次序：先 Cholesky 求 R，再用 R 乘目标；两个端点直接选回对应系数。它已通过语法检查，本环境没有 PyTorch，尚未做 Torch/GPU 运行。

Torch 候选分别从实际精确/解码底座直接计算两个 FP32 target，再形成系数差值与联合目标；不要求已舍入的 r 与物理 q 相加后逐字节等于 direct decoded target。NumPy 公式证书与这一部署数值合同分别记录。

一个实际接口问题已处理：原 EncodedHistory.decode 在含 sidecar 时会覆盖 P 行；直接拿该结果估计 q 会得到零。新适配器复用码字，以不覆盖 P 的解码取得实际 C_hat，历史 C_P 另读，且保持 BF16 C 的原舍入边界。接入位置在 low approximate，那里才能同时取得 X、teacher 和正则化。

| 项目 | 新候选的变化 |
|---|---:|
| 精确历史 C_P | 25 MiB / 40 low 层 |
| native P 查询 | 沿用原 64 行 |
| Gram 分解 | 沿用一次 |
| 全 token X 读出 | 沿用一次 |
| 额外主要小收缩 | 约 2.523 GFLOP / 请求 |
| 原全 token 恢复读出 | 约 415.079 GFLOP / 请求 |

小收缩约为原读出算术的 0.608%；这不是墙钟比例。现有验签中的 D2H 码字哈希和全层 C 物化也须计入对应路径。实际接入与冻结边界见 [EXECUTION_REVIEW.md](EXECUTION_REVIEW.md)。

## 4. 用已有端点区分两种机制解释

现有四候选的距离差分说明：decoded 的距离收益在 C64 中更大。进一步要区分“相同校正与不同原误差对齐程度不同”以及“codec 使校正向量本身改变”。

记相对冻结参考的四个末端误差为 e_CS、e_CD、e_IS、e_ID。标量距离交互为

\[
\|e_{ID}\|-\|e_{IS}\|-\|e_{CD}\|+\|e_{CS}\|,
\]

而向量交互为

\[
J=e_{ID}-e_{IS}-e_{CD}+e_{CS}.
\]

两者不同。例如 e_CS=(1,0)、e_CD=(0,0)、e_IS=(1,1)、e_ID=(0,1) 时，两种 codec 的接口校正同为 (-1,0)，J=0，但标量交互是 2-sqrt(2)>0。因此 R27 的五源标量交互成立，向量层面的关系还有可提取的信息。

每个源从已有最终 latent 计算

\[
G_{ab}=\frac{\langle e_a,e_b\rangle}{\|z_{\rm ref}\|^2}.
\]

4×4 对称矩阵只有 10 个独立数，其中四个对角已可由现有距离核对，新增信息主要是六个交叉内积。它足以计算校正夹角、与负误差方向的对齐和真正的向量交互。对校正 c=e_decoded-e_sidecar，有精确分解

\[
\|e_{\rm sidecar}\|^2-\|e_{\rm decoded}\|^2
=-2\langle e_{\rm sidecar},c\rangle-\|c\|^2.
\]

[endpoint_gram.py](endpoint_gram.py)已实现逐源读取与等权聚合，可直接复用原 final.safetensors，使用原生成回执的文件哈希绑定 20 个候选。它不运行模型。合成恒等式与文件读取路径已验证；真实末端数组未同步至当前工作区，因此本轮没有填造真实 Gram。

学校执行者应从评分作业 214157 的实际参数取得 stage 和 reference-latents 目录，不依历史项目路径猜测：

~~~bash
python endpoint_gram.py \
  --stage "$D4_STAGE" \
  --reference-latents "$D4_REFERENCE_LATENTS" \
  --generation-receipt ../d4_recovery_and_conditional_cache/statistics/source/D4_GENERATION_VERIFIED.json \
  --out D4_ENDPOINT_GRAM.json
~~~

## 5. 条件缓存：明确它节省的资源，并让数据决定编码形式

R27 提出复用已存 A31。对实际 BF16 码字 Z32 和基 U_b，令

\[
D_0=ZU_b^\top,\qquad M=A^+(C-D_0),\qquad
\widehat C=\operatorname{BF16}(D_0+AM).
\]

最终 cast 前，

\[
C-(D_0+AM)=(I-AA^+)(C-D_0).
\]

这给出同一码字下的裸 C 误差投影关系。其额外 M 每 head 仅31×128 FP32，所有40层合计24.21875 MiB；原有 A 同时服务当前变化特征和历史解码。所列 low 状态约由 INT8 的9.343874 GiB降至6.170428 GiB。

这次进一步明确：预cast线性重建满足

\[
\operatorname{rank}(ZU_b^\top+AM)\le32+\operatorname{rank}(A)\le63.
\]

它的资源优势来自复用已付费的 A 和逐anchor自适应M。相对于固定C64全局子空间，它可以改变与当前锚点相配的表示方向；实际能否用更少字节保住信息，要看真实线性残差谱。

应按每个校准来源分别求

\[
\Sigma_{\rm residual}
=\sum_j\frac{w_j}{N_j}
\left[
C_j^\top C_j-
C_j^\top A_j(A_j^\top A_j)^+A_j^\top C_j
\right].
\]

这里是指定无截距线性预测的残差二阶矩；没有假设它等于一般概率模型中的真实条件协方差。先残差化再平均，对应每anchor独立M。新增三源AᵀA/AᵀC约180.5 MiB即可得到第一份判断量。

四步的全通道 INT8 结果还给出一个可比较的表示分岔：

\[
M_q=A^+C,\quad R_C=C-AM_q,\qquad
\widehat C=
\operatorname{BF16}\bigl(AM_q+\operatorname{dequant}Q_4(R_C)\bigr).
\]

这种表示给全部128个坐标分配4bit，与rank32 BF16具有相同主码字字节数。含FP32 scale后相关状态6.347430 GiB。它需要的实测判断与低秩路线不同：

| 表示路线 | 最有区分力的统计 |
|---|---|
| A31 + 条件rank32 | 线性残差谱尾、实际码字/最终cast误差、恢复后缺陷 |
| A31 + 全128坐标低精度 | 预测后逐组最大幅值、实际量化误差、恢复后缺陷 |

最小二乘降低总能量，并不确定每个量化组的最大值。已给出能量3→2但max 1→4/3、量化误差反而增大的可复算例子。因此后者应在M确定、A/C仍在内存时流式记录分组幅值和真实codec误差。当前先补同一份条件统计，按结果选择表示，无需同时启动两个新视频族。

完整推导、反例和字节证书见 [数学续篇](MATHEMATICAL_REVIEW_AND_SIMPLIFICATION.md) 与 [CONDITIONAL_BOUND_CERTIFICATES.json](CONDITIONAL_BOUND_CERTIFICATES.json)。

## 6. 近邻方法与当前研究位置

- [SparsePR 作者项目页](https://pardistaghavi.github.io/SparsePR-website/)描述当前调用的精确探针与仿射残差恢复。这是共享组件；本轮新增对象是历史存储缺陷、原底座残差的联合选择与已有状态辅助解码。
- [ERQ 原始会议论文页](https://proceedings.mlr.press/v235/zhong24a.html)明确将激活量化误差降低建模为ridge并更新全精度权重。本轮保持权重，调整在线历史恢复系数。
- [ResCom v2](https://arxiv.org/abs/2610.35955v2)及[作者实现](https://github.com/Logistic0825/ResCom)使用显式激活舍入残差拟合低秩输出补偿。本轮只保留历史P64缺陷，结合当前teacher与共享32维恢复，不保存全行舍入残差。
- [Golub–Heath–Wahba原文](https://pages.stat.wisc.edu/~wahba/stat860public/pdf1/golub.heath.wahba.pdf)讨论ridge选择、PRESS与GCV；本轮用固定设计的逐行PRESS，不用平均杠杆值替代各行分母。

这些原始来源支持组件归属。当前贡献命题具体为：在真实跨步缓存中，利用已知存储缺陷与原残差的相关性选择校正强度，并复用已存特征降低新增状态。闭式系数和条件残差化属于可解释构造；论文贡献还需要对应的模型效果和匹配近邻对照。

## 7. 下一份证据的顺序

1. **先读取已有五源最终latent。** 输出端点Gram，直接检验校正方向与误差相消，无新生成。
2. **恢复侧做一次共同输入回放。** 在相同码字、X、teacher上比较eta=0、1和闭式eta；记录P选择值、H448及真实块尾。按端点是否复现与H/尾部作用决定后续视频候选。
3. **表示侧补A/C联合统计。** 先看条件谱，顺手在M拟合后读取分组幅值与codec误差；由这些数据决定rank32或全坐标低精度的下一分支。
4. **完整成片与生产计时接在入选构造之后。** 当前INT8仍是已有实测支持的保真/缓存参考，现有视频用于用户判断画面；新方法时延与峰值使用真实构建、单次hit、完整请求边界。

这一顺序围绕两个可检验主张推进：恢复器能否用现有观测更好地利用已知缺陷；已有A31是否让C有更小的条件信息量。

## 复算与文件入口

在本目录执行：

~~~bash
OPENBLAS_NUM_THREADS=1 python run_cpu.py
~~~

这会重新读取已发布的D4评分，并分别运行新恢复器、条件表示边界与端点Gram的CPU构造核验。真实评分与合成证书保留各自的证据标识。

- [连续恢复原型](continuous_joint_recovery.py) / [独立验证](verify_continuous_joint_recovery.py)
- [Torch接入候选](codec_gain_runtime.py) / [执行审阅](EXECUTION_REVIEW.md)
- [端点Gram工具](endpoint_gram.py) / [独立评分复算](independent_recompute.py)
- [CPU验收](CPU_ACCEPTANCE.json) / [源绑定与文件哈希](MANIFEST.json)
