# Native40 guided-flow 预测器执行契约

版本：`NATIVE40_GUIDED_PREDICTORS_V1`。本文件补齐 `native40_design.md` 中四个预测器的算子、数值和退化定义。它定义待实现的 reference 算法；不代表已经完成模型或 GPU 验收。`vgen` 和 `scalar` 分别是 velocity-generator reference 与 scalar-input-response control，不是 D3-Cache 或 RFC 的官方复现。

冻结执行时应把本文件的 SHA256 纳入每个 flow recipe 的指纹。尤其 scalar 的“四点二次拟合”在这里明确为**四点、三系数、等权普通最小二乘**；通过减去拟合在最新原生时间处的值来提取变化方向，不另选三个差分点的锚定回归。

## 1. 边界、坐标与状态

一次原生观测为

\[
 (z_i,t_i,v_i),\quad z_i,v_i\in\mathbb R^D,
 \quad D=16\times21\times58\times104=2\,026\,752,
 \quad t_i=\operatorname{model\_timestep}_i/1000.
\]

`z_i` 是该候选实际提交原生模型的当前 latent，`v_i` 是原生两条 CFG 分支按绑定的原生运算路径组合后、实际提交 UniPC 的 guided 输出。条件张量、expert、guidance=3.5、预处理和 dtype 都由同一个 native40 binding 冻结。将已有原生读出转换到 FP32 保存，不能另行重算 CFG 组合并改变标签。

预测器处理最新四个**同请求、同 expert、同条件**原生输入输出对，按调用先后排序为 `0,1,2,3`，最新点记为 `a=3`。调用顺序中的模型时间严格递减。历史最多四对；只有原生完整调用可追加历史，预测值、shadow teacher 和 Dense 参考标签均不能进入候选历史。

输入几何统一为

\[
 \xi_i=\begin{bmatrix}\operatorname{vec}(z_i)/\sqrt D\\t_i\end{bmatrix}
 \in\mathbb R^{D+1},\qquad
 \Delta\xi=\xi_s-\xi_a.
\]

时间权重固定为 1。solver 的 FP32 sigma 用于原生 UniPC；上述坐标与导数分母用实际整数 `model_timestep/1000`。两者分别保存，不能互换。条件输入在一个窗口内固定，因此不追加到本次输入割线坐标。

历史的大向量保存为 FP32，小 Gram、投影内积归约、SVD、最小二乘系数和矩阵指数使用 FP64。实现允许分块计算大向量作用，不能物化 `D×D` Jacobian 或 generator。所有比较器最后均把预测转换到绑定的原生 guided 读出 dtype，再送入 UniPC；诊断也比较这个转换之后的值。记录实际历史、临时向量、转移和分解开销，不能把四点历史实现按“仅 rank2 两条割线”的最小字节表计费。

## 2. 调度与冷启动

主表 S18：

```json
[0,1,2,3,9,14,15,16,17,18,24,28,31,33,35,37,38,39]
```

压力表 S14：

```json
[0,1,2,3,8,14,15,16,17,18,24,30,35,39]
```

这两个表都包含每个 expert 的前四次原生调用。所有非原生步都有四对同 expert 原生历史。专家切换时隔离/清空预测器历史，保留原生 UniPC 的历史规则。S18 每源 18 个完整步、36 次分支求值；S14 每源 14 个完整步、28 次分支求值。所有预测器在同一表下比较，预测器的额外运算单独计时。

在一个原生检查点，先用已有历史计算 forecast，再执行原生调用，最后追加该原生对。原生调用本身决定送入 solver 的输出。四对历史尚未形成时，完整方法的检查点 forecast 记录为 `null / COLD_START`，不把冷启动缺失当成零误差；这不影响生成，因为冷启动步骤均为原生步。

非原生步发现历史不足、expert 或 binding 不匹配，属于执行错误，停止并保存失败。无自适应额外原生查询、回滚、动态 clamp 或隐藏重算。

## 3. Hold

\[
 \widehat v_s=v_a.
\]

虽然实际作用只需最近一个输出，该对照保留同样的四点原生历史可用性和原生调用预算。四点历史若为诊断统一采集而存储，应计入相应采集账本；干净计时可以只保留算法自身所需状态，但调用表与结果必须一致。

## 4. Velocity-generator reference

构造仿射增广状态

\[
 q_i=\begin{bmatrix}v_i/\sqrt D\\1\end{bmatrix},\quad
 Q_-=[q_0,q_1,q_2],\quad
 \dot Q=\left[
 \frac{q_1-q_0}{t_1-t_0},
 \frac{q_2-q_1}{t_2-t_1},
 \frac{q_3-q_2}{t_3-t_2}\right].
\]

各分母是负的真实时间差；保持其符号。任一 `abs(delta_t)<1e-12` 表示无效窗口，报告执行失败，不能以 slot index 替代真实时间。

对 `Q_-` 做经济 SVD，令

\[
 Q_-=U\Sigma V^\top,\qquad
 \mathcal I=\{j:\sigma_j>10^{-4}\sigma_1\},\qquad
 r=\min(3,|\mathcal I|).
\]

取保留方向后定义

\[
 A=\dot Q V_r\Sigma_r^{-1},\qquad B=U_r^\top,
 \qquad L=AB.
\]

这与指定截断下 `L=dot_Q @ pinv(Q_-)` 一致。若有效秩为零，返回 hold。记 `delta=t_s-t_a`，预测为

\[
 \widehat q_s=e^{\delta AB}q_a
 =q_a+A\,[\delta\phi_1(\delta BA)]\,Bq_a,
 \qquad \phi_1(X)=\sum_{k=0}^{\infty}\frac{X^k}{(k+1)!}.
\]

直接通过一个至多 `6×6` 的矩阵指数获得方括号，不逆 `BA`：

\[
 \exp\begin{pmatrix}\delta BA&\delta I_r\\0&0\end{pmatrix}
 =\begin{pmatrix}e^{\delta BA}&\delta\phi_1(\delta BA)\\0&I_r\end{pmatrix}.
\]

取 `q_hat` 的前 D 个分量乘 `sqrt(D)` 得到 `v_hat`。因为 `dot_Q` 的最后一行是零，增广常数在精确算术下保持 1；将其偏离量作为数值诊断，不做除以末坐标的射影归一化。预测出现非有限值时记录失败，不增加 native 调用或限制指数来掩盖结果。

相邻差分是导数的有限差分估计。即使真实过程来自自治仿射 ODE，本拟合也不保证恢复连续 generator 的精确真值；CPU 验收应比较“小矩阵指数作用”与**同一个拟合 generator** 的小维稠密指数，不能把差分近似误差当作实现错误。

## 5. Scalar-input-response control

它使用当前输入变化的大小，但不使用该变化在输入空间中的方向。输出变化方向来自同一四点输出历史的二次时间回归。

先定义 `h=max_i abs(t_i-t_a)`。若 `h<1e-12`，返回 hold。定义

\[
 u_i=(t_i-t_a)/h,\quad u_s=(t_s-t_a)/h,\quad
 T=\begin{bmatrix}
 1&u_0&u_0^2\\1&u_1&u_1^2\\1&u_2&u_2^2\\1&0&0
 \end{bmatrix},\quad
 V_{\rm obs}=\begin{bmatrix}v_0^\top\\v_1^\top\\v_2^\top\\v_a^\top\end{bmatrix}.
\]

四点等权最小二乘为 `C=T^dagger V_obs`，其中 `C` 为 `3×D`。采用 FP64 小矩阵 SVD/QR；若相对数值秩小于 3（SVD 判定 `sigma_j > 1e-12*sigma_1`），按退化规则返回 hold，记录 `TEMPORAL_FIT_RANK_DEFICIENT`。本次固定调度的严格异时四点在精确算术下满列秩。

不需要物化 `C`。先计算四点权重

\[
 w^\top=[0,u_s,u_s^2]T^\dagger,\qquad
 d_{\rm time}=\sum_{i=0}^3w_i v_i
 =p(u_s)-p(0).
\]

该差值使变化方向在 `t_s=t_a` 时为零，实际输出锚点始终是 `v_a`，不把回归截距当成新的原生锚点。最近两点确定幅度：

\[
 g=\frac{\|v_a-v_2\|_2}{\|\xi_a-\xi_2\|_2},\qquad
 m_s=g\,\|\Delta\xi\|_2,\qquad
 \widehat v_s=v_a+m_s\frac{d_{\rm time}}{\|d_{\rm time}\|_2}.
\]

若输入分母或方向范数小于 `1e-12`，返回 hold 并记录原因。若输出差分为零，则 `g=0`，输出自然退化为 hold。`minimum_denominator` 作为退化判据，不以 `max(denominator,epsilon)` 放大本来不可识别的方向。任何非有限中间量按公共失败规则处理。

这是 scalar 参数中 `temporal_direction_degree=2` 的明确实现选择；更换为三差分锚定回归、插值、多项式导数方向、不同时间权重或不同退化阶次，都需要新 recipe 指纹。

## 6. Input multisecant rank2 / rank3

使用同样四个原生对，以最新点为锚点：

\[
 S=[\xi_0-\xi_a,\xi_1-\xi_a,\xi_2-\xi_a]
 \in\mathbb R^{(D+1)\times3},\qquad
 Y=[v_0-v_a,v_1-v_a,v_2-v_a]\in\mathbb R^{D\times3}.
\]

令 `S=U Sigma V^T`。保留严格满足 `sigma_j>1e-4*sigma_1` 的方向，再按 family 取至多 2 或 3 个方向；不添加 ridge，`lambda=0`。输出为

\[
 c=V_r\Sigma_r^{-1}U_r^\top\Delta\xi,\qquad
 \widehat v_s=v_a+Yc.
\]

`c` 为三个历史差分的系数，rank2 也使用全部四点历史。SVD 有效秩不足时用可识别的低秩；`S` 全零时有效秩为 0，返回 hold。rank3 family 只放宽秩上限，不能同时改变历史长度、刷新时间、regularization 或阈值。

可用 FP64 的 `S^T S` 和 `S^T delta_xi` 实现小矩阵计算。以 Gram 求得的负舍入特征值截为零；特征值截断必须对应 `sigma` 的相对阈值平方 `1e-8`，不能把 `1e-4` 直接作为相对特征值阈值。若用 Gram 实现，CPU 验收须与直接薄 SVD 的结果对齐。记录奇异值、有效秩、`||c||`、`||(I-U_r U_r^T)delta_xi||/max(||delta_xi||,1e-12)` 与时间跨度。

## 7. 同窗口交叉回放与预算

四个主 history owner 是 `hold_s18 / vgen_s18 / scalar_s18 / ms_r2_s18`，诊断步固定 `[6,21,32]`。一个窗口键为 `(source_id, history_owner_family_id, scheduler_step)`。每个 owner 必须保存自己的完整输入 latent 轨迹、原生步 guided 输出、原生步掩码及 binding 身份。模型输入 `z_s` 取 denoiser 调用/预测之前；原生历史输出取该候选实际完整调用的结果。

对每个窗口，固定同一个当前输入、最近四个同 expert 原生历史、时间、条件、expert 和 CFG。按本契约从这组公共窗口数据分别计算 hold、vgen、scalar、MS-r2 四个预测；一次原生双 CFG denoiser-only 调用产生共同 teacher。teacher 和交叉预测均不修改原候选的 solver 或 history。原始候选自身预测应与从该窗口重算的同名预测对齐，这也是历史重建的验收。

| 计数项 | 主阶段数量 |
|---|---:|
| history owner | 4 |
| 每个 owner 的来源 | 5 |
| 每个来源的窗口 | 3 |
| native teacher 窗口 | 60 |
| teacher 分支求值 | 120 |
| 四预测器对共同 teacher 的误差 | 240 |
| 交叉重算额外 native 调用 | 0 |

每个窗口误差定义为

\[
 e_{i,o,s,m}=\frac{\|\operatorname{cast}(\widehat v_{i,o,s,m})-v^*_{i,o,s}\|_2}
 {\max(\|v^*_{i,o,s}\|_2,10^{-12})}.
\]

先在窗口内配对，再对每个来源等权汇总四个 owner、三个步骤：

\[
 E_{i,m}=\frac1{12}\sum_{o=1}^4\sum_{s\in\{6,21,32\}}e_{i,o,s,m},\qquad
 R_{i,c}=\frac{E_{i,MS}+10^{-12}}{E_{i,c}+10^{-12}}.
\]

独立分析单位是五个 source，另外报告 history-owner 分层。任一预登记窗口缺失，主机制结论为 `INCONCLUSIVE`，不能静默删窗或改变 owner 权重。只有各候选自身轨迹上的 teacher 误差不构成输入方向增益的独立证据。

S14 和 rank3 扩展各自新增五条质量原片；如果继续使用三点 shadow，每个新增 family 另记 30 次分支调用。其 owner 窗口另行分组，不能混入主 S18 的四 owner 均衡主估计。rank3 机制比较须在同一窗口中同时重算 MS-r2 与 MS-r3；若复用已保存的同窗口 teacher，不增加 native 查询，只增加本地预测计算。对 S14，vgen 与 MS 必须使用同一份 S14 原生调用表。

Dense40 trace 用于共同参考、开环谱/表示诊断；它不能替代这些 owner 窗口、候选原生历史或候选当前输入上的 teacher。全部视频仍由各自闭环生成，交叉回放没有生成新的质量视频。

## 8. 实现前验收与本次数学核对

实现接入前至少应核对：恒定输出下四预测器均返回 hold；同窗口预测不依赖 owner 名称或未保存的私有状态；MS 在观测 rank2 输入子空间上的已知线性映射可恢复；低秩 exp 作用与同一个拟合 generator 的稠密小维实现对齐；scalar 二次时间方向与四点 OLS 结果一致；任意 expert 切换不混入前一个 expert 的历史。GPU 接入再核对实际 CFG、dtype、scheduler 调用数和保存/重建一致性。

本文件编写时执行了 FP64 小维 CPU 数学核对（NumPy/SciPy，固定 RNG seed `251128`）：低秩指数作用与同拟合矩阵的稠密 `expm` 最大绝对差 `3.33e-16`，增广末坐标为 `1.0`；四点二次方向的构造误差 `9.44e-16`；观测 rank2 子空间上的多割线线性响应误差 `4.44e-15`。这些数值核对验证上述代数等式，不是 native40 模型实验、实现性能或视频质量结果。
