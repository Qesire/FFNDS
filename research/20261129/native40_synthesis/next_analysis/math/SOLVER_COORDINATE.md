# 预测采样器中的 m：最小构造与只读回放入口

## 真实接口与候选

本仓库已绑定的 WanScheduler 在 `step_post` 先把实际入口 latent 与 guided flow 转 FP32，再调用

\[
m_s=z_s-\sigma_s v_s.
\]

这个 m 在 UniC 校正之前计算，随后写入 `model_outputs`；`last_sample` 保存的是校正后的 sample，不能替代 z_s。σ 必须取 `solver_sigmas_FP32[s]`，不能取截断的 `model_timesteps[s]/1000`。m 是当前 guided 模型响应的坐标表示，不假定它就是真实最终干净视频。

候选仅保留最新同 expert 原生调用的 m_a，在跳过步使用

\[
\widehat m_s=m_a,\qquad
\boxed{\widehat v_s=(z_s-m_a)/\sigma_s.}
\]

`solver_coordinate.py` 中 `predict_m_hold` 的参数没有 teacher，也不更新 scheduler。实际原生时间表、expert 隔离、CFG 和 solver 继续按原运行契约；原生刷新才能更新 m 锚点，预测出的 m 不进入原生历史池。

## 当前状态中的运输项

与 flow-hold 比较，新增量是

\[
d_{transport}=
\frac{z_s-z_a+(\sigma_a-\sigma_s)v_a}{\sigma_s}.
\]

真实所需增量满足精确恒等式

\[
v_s-v_a=d_{transport}-\frac{m_s-m_a}{\sigma_s}.
\]

因此候选选择的是“m 在该窗口比 raw flow 更适合零阶保持”这一结构假说。它利用当前 z 的完整向量和已知 solver 坐标关系，不在旧 R2 内任意调整系数。新方向是否落在旧 R2 或完整历史 Y 空间中，由回放测量，不在推导中预先断言。

若 z_s−z_a=(σ_s−σ_a)v_a，则 d_transport=0，两种 hold 相同。这个情形包括理想恒定 flow 的直线运输；坐标重写不会在这种情况下凭空产生收益。

## 误差单位与有限精度

固定当前 z、σ，在实数中

\[
\widehat v-v=-\frac{\widehat m-m}{\sigma},\qquad
\|\widehat v-v\|=\frac{\|\widehat m-m\|}{\sigma}.
\]

同一窗口内的绝对误差排序只差正标量，改变预测对象之所以可能有用，是因为不同时间的 m/flow 关系和当前 z 改变了有限预测器的表示。相对 m 的误差以 ‖m‖ 为分母，与相对 flow 的误差不是同一指标。reader 仍用 native guided-flow 范数评分，同时输出 m 误差除以 σ 和 flow 分母后的对应值。

首版 CPU 原型明确保存 FP32 m，按 FP32 计算逆变换；另提供 FP64 数学参考。真实 solver 再次计算 z−σv̂ 会产生 FP32 往返误差。reader 单独记录往返 m 的 L2/maxabs、FP32/FP64 flow 差异和坐标恒等式差异，不宣称 NumPy 与 CUDA 按位等价。

原生 40 个模型步骤 σ₀…σ₃₉ 都为正，终点 σ₄₀=0 不再有模型调用，也不能使用逆变换。当前 S18 预测步骤中最小 σ 为 0.3568876982，最大逆尺度约 2.802001877；step37–39 继续原生。若将来改时间表并接近 σ=0，应明确新的最低 σ 与误差尺度政策；本原型在 σ≤0 时直接拒绝，不静默增加原生查询或改变 recipe。

## CPU 正反例界定了假说

构造四条完全相同的过去观测 z_j=m₀+σ_jv₀、v_j=v₀，再给当前输入 z_s=m₀+σ_sv₀+δ。

- 若真实算子是 F₁(z,σ)=(z−m₀)/σ，m-hold 精确，flow-hold 漏掉 δ/σ。
- 若真实算子是 F₂(z,σ)=v₀，flow-hold 精确，m-hold 多出 δ/σ。

两种算子共享四条历史与当前可见输入，表明这个坐标候选是在选择结构假说。证书中正例误差从 0.25795 降到浮点噪声；反例正好相反。两者都是合成数学构造，不是 Wan 结果。

## 只读增列：无新增模型调用

在现有学校资产可读的环境，从本目录运行：

```sh
OPENBLAS_NUM_THREADS=1 python replay_solver_coordinate.py \
  --stage /actual/path/to/native40_flow \
  --shadow /actual/path/to/existing_skip_teachers \
  --windows both \
  --out /actual/path/to/SOLVER_COORDINATE_REPLAY.json
```

`--stage` 路径须由实际运行资产提供；也可用已有 replay 的明确 path/SHA256 manifest。没有这些大张量时，运行脚本不能由现有 JSON 汇总代替。

reader 复用原 `trace_arrays`、generation receipt、模型契约与 source binding 验证；skip teacher receipt 自身还固定到 SHA256 `374df266a9f5dad3b50b6233592d1332817d46f99ddbb293d52daaa927576bea`，再验证其中每条 teacher 文件哈希。它在原 200/60 个窗口追加：

1. m-hold 的 FP32 与数学参考 flow 误差及其相对同窗口 Hold 的有向几何；
2. 实际 rank2 R、完整历史 Y、R 加当前运输方向的 oracle，用于区分截断、旧信息池和当前方向的作用；新增方向分别按 `precast` 数学参考与 `FP32_derived` 实际原型增量计算，同时记录各自位于 R 外的范数，防止把微小舍入新增方向解释成结构变化；
3. 输入位移范数、相对子空间外距离、输入奇异值；
4. m/flow 误差单位关系和 FP32 往返误差。

所有 oracle 在预测形成后才读 teacher，只写诊断；没有 scheduler 更新、teacher 回写或新视频。200 个 checkpoint 继续属于探索性样本，60 个 skip 窗口保持原取样。通过离线 reader 也不代表新候选已经通过闭环成片。

## 状态与成本

最小在线构造保存一个原生 m 场，其元素数与一个 guided flow 相同，为 D=2,026,752 个 FP32 值，约 7.73145 MiB。m 在原生 scheduler 中已计算，但若跨预测步保持原生锚点，需明确复制或独立生命周期，不能误读随后被预测步骤滚动覆盖的 `model_outputs[-1]`。每次 hit 是当前输入的逐元素减法与尺度除法，不需要 rank2 小系统。

当前代码仅是参考实现和已接好验证链的只读 reader；尚无真实 m-hold 窗口指标、生产 CUDA 验证、正式计时或闭环成片。
