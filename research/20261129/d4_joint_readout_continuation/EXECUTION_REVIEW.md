# D4 执行审阅与最小恢复器候选

日期：2026-11-29。审阅输入为 R27 发布快照，证据 head `d415e5ac091d982a891c116f004be64c597f72ad`。本次执行范围是源码阅读、静态算术和候选 Python 语法编译；本环境及主运行环境均未安装 PyTorch，因此没有把候选适配器计为 Torch 或 GPU 运行通过。数学闭式的独立 NumPy 证书由同轮数学审阅提供。

## 1. 真正改变的时空位置

`runtime/source/run_d4.py::videos` 用 `patch_state` 只包装 `online.low_cache`、`online.approximate` 和 `online.decode_base`。原 `OnlineAttention.bind` 在 step 2 先计算 native flash attention，用其写 low cache，随后仍返回该 native 输出。四族只替换缓存元组的 `state[2]`，不替换该步返回值。

step 3 调用 `approximate(q,k,v,slots.pop(layer),"OUT-D")`。因此：

- 同一源的 step 3 入口 latent 与所有缓存来自共同前三步；各层码字是 step 2 在共同轨迹生成的。
- 每个 low cache 在四步中只命中一次，消费之后被 `pop`；不能把条件缓存的锚点构建成本摊到多次低噪使用。
- 只有 step 3 layer 0 的当前输入必然在四族间一致。随早层输出分开，后层 selected、X、teacher、V moments 都随轨迹改变。
- `OptimizationConfig(name="frozen")` 使 `uses_optimized_attention=False`、`needs_custom_ffn=False`；运行旧 `MassCenteredLow` 与 wide8192 FFN，不走另一个 `AttentionSession` 的 joint compression/streaming 实现。

R27 对前三步相同、低噪 40 层干预和 same-code 的叙述与这些语句一致。码字的 same-code 不应扩展为 step 3 全层特征相同。

## 2. 状态的实际含义与舍入边界

对一个 low layer/head，以 token 为行：

\[
A_0=\operatorname{BF16}((S_0P_v)T),\quad
C_0=\operatorname{BF16}((Y_0-(1-\rho_0)S_0-\rho_0\mu_0)D_0^\dagger).
\]

`A0` 宽度31，是所选注意力输出的 CAL 特征；`C0` 宽度128，是经当前 value 标准差归一化的历史缺项。rho 沿用冻结的 signed 值与异常重算。C64/INT8 都先重建 BF16 C，再送给编译的 FP32 mass base：

\[
\widehat B=(1-\rho_0)S+\rho_0\mu+\widehat C D,
\quad X=[1,\operatorname{BF16}((SP_v)T)-A_0].
\]

恢复使用当前 native 全 key 的 P64 teacher，原 `scale_r` 是低噪 CAL 的共享标量。原恢复对截距也使用 alpha=64×0.1=6.4。最后全行输出转 BF16，然后原样覆写 P64 teacher。

sidecar 与 decoded 的最终 P 都是该次 native teacher；sidecar 的作用是让拟合标签减去精确 BF16 C_P 形成的底座。其作用不在最终 P 行精度。

## 3. 下游实际作用链

R27 对应原生 transformer 在 self attention apply 返回后执行：

1. 合并 head 后经 `self_attn_o`；
2. self-attention gate 乘法、residual 相加；
3. `norm3`、当前 cross-attention query，固定 context 的 K/V，cross-attention output projection；
4. cross residual 相加、`norm2`、FFN 条件调制；
5. wide8192 FFN 在其当前输入上执行既有恢复、native P 验证及自身缓存读取；
6. FFN gate/residual，进入后一层；
7. 末层之后 head norm、调制与投影，scheduler，再 VAE。

已读原生源为 R24 的 `native_snapshots/native_transformer_infer.py`。其中 native FFN 源描述的是原模型操作；D4 的 FFN 函数已由 wide8192 port 包装，因而不能拿原生 FFN 的两个矩阵乘充当 D4 真正执行成本。原生拓扑与既有 `JointTail.replay` 的 Wo→gate→cross→norm→FFN 链一致。

### 3.1 四步终点还有一个更强的解释

R24 已归档 `native_step_scheduler.py::Wan22StepDistillScheduler.step_post`：最后一步不再加下一 sigma 项，

\[
z_4=z_3-\sigma_3 v_3.
\]

两个候选共用 z3 时，在实数模型中

\[
\Delta z_4=-\sigma_3\Delta v_3.
\]

所以 D4 latent 差异直接反映最后一次 denoiser 输出差异，不含下一次 denoiser 的误差递推。实际有 FP32 乘法和减法的舍入项。既有蒸馏契约给出的 `[1000,750,500,250]` 与 `sample_shift=5` 对应最后 sigma 约5/8；应以当前 scheduler 运行记录确认具体值。latent 相对 L2 与 flow 相对 L2 的归一化分母不同，不能直接互换。绝对范数在同一源中的比例和排序则受上述关系约束。

## 4. 比 beta 搜索更小的恢复器

固定 alpha，只改变 codec 已知缺陷恢复量的强度。记 direct targets：

\[
r=(Y_P-B_P)/\gamma,\qquad d=(Y_P-\widehat B_P)/\gamma,\qquad q=d-r.
\]

`q` 这里用两个真实 FP32 底座目标之差定义；它在实数算术中等于 `(C_P−Chat_P)D/gamma`。这样保留实际减法及解码的数值路径，不强迫已经舍入的 `r+q` 恰好等于 direct target。

令

\[
R=(X_P^\top X_P+\alpha I)^{-1}X_P^\top,
\quad\Gamma_0=Rr,\quad\Gamma_1=Rd,
\]

\[
\Gamma_\eta=\Gamma_0+\eta(\Gamma_1-\Gamma_0),\quad 0\leq\eta\leq1.
\]

eta=0 是 sidecar，eta=1 是 decoded。两个小系数在全行读出前相加，仍只有一次 `X @ Gamma`，不加 native query。此候选是固定原收缩谱的连续增益族，与改变 beta 的谱收缩族不同；二者只共享部分端点，不能声称一个严格包含另一个。

### 4.1 选择目标必须保留 direct q

用 H=XpR、h=diag(H)、固定 alpha 的留一拟合：

\[
\widehat r_{-i,i}=((H r)_i-h_i r_i)/(1-h_i),
\quad
\widehat q_{-i,i}=((Hq)_i-h_iq_i)/(1-h_i).
\]

部署的留一误差为

\[
a_i-\eta b_i,
\quad a_i=d_i-\widehat r_{-i,i},\quad b_i=\widehat q_{-i,i}.
\]

相应闭式为

\[
\eta_* = \operatorname{clip}_{[0,1]}
\frac{\langle a,b\rangle}{\lVert b\rVert^2}.
\]

b=0 时所有 eta 在这一目标上相同，取1保持 decoded。这里不能写成 `loo_r + eta*loo_q`：直接部署的 codec 缺陷 q 不随 eta 缩放。

head 独立选择与整层合并选择是两个明确的共享假设。首版可沿用原每 head 回归的颗粒度，每 layer/head 一个 eta；每请求40×40=1600个标量。若按层共享，需要先对所有 head 的 numerator/denominator 求和，再求一个比值，不能平均40个 eta。低噪 `scale_r` 目前跨 head 共用，所以现有物理 Frobenius 目标与归一化目标的此项选择一致；未来引入 head-specific scale 时需要在目标里恢复物理权重。

## 5. 最小接入边界与已写代码

候选文件 `codec_gain_runtime.py` 提供 `fit_joint_gain` 与 `bind_joint_gain`。它是可导入的 PyTorch 适配候选，已通过 `py_compile`，当前未执行 Torch/GPU。

适配器覆盖 low `approximate`，因为 `decode_base(selected,rho,history,mean,scale)` 看不到 X、teacher、原正则，不能在该接口内正确实现新恢复。它保留旧 selected、两次 CAL 特征乘、BF16 特征舍入、native teacher、moments、最终 BF16/P 覆写，只替换恢复小系统和标签构成。

D4 外层 `patch_state` 会把 `decode_base` 改成接受 EncodedHistory 的 wrapper，因此新 context 要在外面先捕获原接受 Tensor 的 decoder。读取 `dataclasses.replace(history,probe_history=None)` 只复制小 Python 对象，复用 code/scales/basis 存储，并得到未经精确 P 覆写的真实部署 C；原 history 的 exact C_P 仍用于 r。

单独提供新 runner 时只需四处显式扩展：

1. 新 family ID（例如 `d4_c128i8_joint_gain`）与固定 scope，旧四族定义不变；
2. anchor 强制 `sidecar=True`，仍用原 encode、code hash 和 basis；
3. 在现有 `patch_state` 外包 `bind_joint_gain`，新 family result 单独标识；
4. render 返回后记录40层 eta、PRESS端点、选择值与分母，保留原 trace/counters/P overwrite断言。

不能把新 wrapper 偷套进 `d4_c128i8_sidecar` 后仍输出原 family ID。当前提交的适配器故意不重用旧 family 标签写结果。

### 5.1 与 frozen schur_fit 的数值顺序

真实 frozen `attention_panel_fit.py::schur_fit` 使用 `L=cholesky(Xp.T@Xp+alpha I)`，`R=cholesky_solve(Xp.T,L)`，最后 `R@target`。候选保持这一顺序；先 `Xp.T@target` 再解小系统属于实数等价、不同 FP32 舍入顺序。

为了让 eta 两端直接选回原计算系数，代码分别形成 `Gamma0` 与 `Gamma1`，eta恰为0或1时 `where` 选择对应系数，避免 `Gamma0+(Gamma1−Gamma0)` 的有限精度取消。实际全模型端点仍须与原四族做同输入验证：子集 P 形状下的编译 pointwise 调用、GEMM选择与最终 BF16都可能影响逐字节等同性。没有GPU证据时应称算子接入候选，不能称原成片端点已复现。

## 6. 增量资源

精确 sidecar为40层×40头×64行×128通道×2字节=25MiB。R、系数和诊断均只在当前层处理，不持有全行新误差场。

每请求额外的主要小矩阵算术，按40层合计：

- 多一份 `R@target`：0.838861 GFLOP；
- 两份 P上预测供LOO：1.677722 GFLOP；
- diag(H) 可逐元素点积得到，无须物化64×64 H；约0.006554 GFLOP。

合计约2.523136 GFLOP，是原一次全行32维读出约415.079GFLOP的0.608%。不含小量归约、clip和elementwise；这只是算术分母，不是实际时间比。旧R/Cholesky仍只形成一次，全行读出也只一次。详见 `STATIC_COST.json`。

现有D4每请求还有码字D2H哈希约6GiB和每层完整BF16 C物化约309MiB；这些既有审计/内存成本会淹没小系统的算术变化。若测速度，应使用独立生产计时路径，同时保留质量验签路径的数值oracle。

## 7. 最有价值的下一次核验

这项候选不需要新 CAL 模型、额外 full native query或大规模新视频。一次已有源的同输入 replay，即可同时得到 eta=0、1、自选eta 在 H448 的真实误差与现有 JointTail 尾部作用，确认 P的联合LOO是否能预测H/下游收益。固定当前输入和最终P覆写的条件不可省略。实际视频仍按用户原质量判断由原片审阅，不把P/H MSE当视频品质结论。

本轮新 adapter 的有效交付边界是：明确的代码接入、一次reader/一次全行收缩的构造、精确端点在实数算术中的定义与静态成本；模型收益和运行时间尚未产生。
