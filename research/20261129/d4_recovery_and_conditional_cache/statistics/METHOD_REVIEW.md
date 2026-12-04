# Two-source recovery 独立审查

## 结论

更新后的数学候选通过本次独立审查：current sigma 与 scale_r 的单位一致；β=α 与 decoded、β=∞ 与 sidecar 的关系成立；最终 P 覆盖正确；联合 PRESS 保留原底座残差与 codec 缺陷的交叉项，并在构造性相消例中选择正确的 β=α。审查对象是 CPU float64 原型与合成代数证书，尚不包含真实层激活、BF16/FP32 执行误差、端到端质量或时延验证。

审查程序为 `review_two_source.py`，结果为 `METHOD_REVIEW_CHECKS.json`。结果内记录被审查主文件 SHA256。未改动主方法文件。

## 1. 单位、两个端点与 P 覆盖

以一个 head 为单位，定义 `S=(1-rho)*selected+rho*mean`，`B=S+decoded_C*current_sigma`。原型使用

\[
r=(T_P-S_P-C_P\Sigma_t)/s_r,\qquad
q=(C_P-\widehat C_P)\Sigma_t/s_r,
\]

以及 `A_lambda=(X_P^T X_P+lambda I)^(-1) X_P^T`，输出为

\[
Y_{\bar P}=B_{\bar P}+s_rX_{\bar P}(A_\alpha r+A_\beta q),\qquad Y_P=T_P.
\]

这里的 `Sigma_t` 必须来自 hit 的当前 V，符合真实 `attention_mass_centered_low.py` 的 `moments(v)` 与 decode。精确保存的 C_P 指冻结 BF16 历史 C 的无额外损失副本；它不是原生注意力真值。r 是未追加 codec 的原有恢复残差，除时间漂移外还可含底座传输误差及原有 BF16 编码误差。

- β=α 时，`r+q=(T_P-B_P)/scale_r`，两路回归合并为当前 decoded 路径。
- β=∞ 时，codec 系数为零，拟合使用精确保留的 C_P。非 P 行等于 sidecar 路径；最终 P 均直接写入 T_P。
- 在 float64 的线性代数中，scale_r 在读出中消去。本次以 0.17、1.7、17 三种 scale_r，且包含负 rho 与 current_sigma=0 的通道，独立验证输出最大差 `1.9984e-15`。
- `s_r X(B_t+B_q)` 可用一次全 N 行读出实现；这条代数事实不等于 GPU 已实现融合或获得加速。新增 C_P sidecar、小矩阵求解与选择器仍要计入资源。

## 2. codec-only PRESS 的反例与联合 PRESS 的必要性

若 `r=-q` 且 `q=X_P W`，使用相同 α 的两路系数严格相消。单独减弱 codec 的惩罚会破坏相消，即使 codec 自身恢复更准确。

独立 CPU 构造得到：codec-only PRESS 选择 β=0，其 codec 留一 MSE 为 `5.0677e-29`；但在已知真实输出为零的非 P 行上，输出 RMSE 为 `1.0557969`。β=α=6.4 时，非 P 输出 RMSE 为零。这是对“codec 缺陷风险单独降低即可改善总输出”这一蕴含的具体反例，不是实际模型失败证据。

更新后的选择器使用

\[
e_i(\beta)=
\frac{r_i-(H_\alpha r)_i}{1-h_{\alpha,ii}}+
\frac{q_i-(H_\beta q)_i}{1-h_{\beta,ii}},
\qquad
\operatorname{PRESS}(\beta)=\operatorname{mean}\|e_i(\beta)\|^2.
\]

该式正确：固定 X、α、β 时，留出行的 decoded 总目标是 r_i+q_i，两个独立 ridge 的留一预测相加，因此残差相加后才平方。它保留交叉项。β=α 等价 decoded 路径的普通留一误差；β=∞ 将留出行当作非 P 行，用 decoded 底座评估 sidecar 路径。PRESS 期间不能执行最终 P 的 truth 覆盖，否则评分恒为零；当前代码处理正确。

本次对随机目标与相消构造，独立公式和逐行 64 次 refit 最大差为 `4.4409e-16`；更新的主实现与独立公式最大差为 `2.6645e-15`。相消构造中联合 PRESS 选择 β=6.4，得分为零。

## 3. 可支持的证据范围

- 每折固定的是绝对惩罚 α、β；若未来把 penalty 定义成样本数乘 λ，必须明确留一时是否保持同一绝对值，不能混用两种目标。
- 当前分数在 recovery 的归一化单位中，物理输出 MSE 为 score×scale_r²。对同一个 head 的 β 选择不受这个公共因子影响；若将来跨 head/layer 汇总一个 β，需要明确尺度权重。
- 选择所需的是既有 P64 native 输出、保留的 C_P、解码 C_P 和已有 X；无需额外 native 查询。保留 C_P 是一项真实额外缓存，不能称全部输入均仅来自 P64 native 查询。
- 留一误差衡量 probe 上的局部预测。固定 P 的取样方式、非 P 空间结构与后续模块作用仍可能使非 P 或视频质量排序不同。
- 合成 rank64 信息碰撞展示无附加结构假设时的表示不可辨识方向。它没有证明同样的两种历史都位于真实 Wan 可达状态流形上；不宜当作真实模型不可恢复误差的数值下界。

## 4. 与当前五源实测的连接

C64 decoded 相对 sidecar 在五源的 latent、RGB、temporal delta 参考误差均降低；误差 DID 在五源均显示该收益大于 INT8 中的对应收益。这为研究部署表示与恢复接口的匹配提供了实测动机。

这些是各自闭环轨迹的末端结果，不能解释为固定输入的 `K q_P` 已恢复了某个百分比，更不能把 latent 均值下降 7.357% 写成局部 codec 信息恢复率。后续需要固定同一输入、X、teacher 和码字，在 P/H 上分别记录 r、q、各自留一残差与交叉项，再观察块尾作用。

另外，INT8 对参考 latent/RGB 的优势与背景一致性下降并存；vbi_0440 也出现 latent/RGB 更近而美学更低的情形。因此即使联合 PRESS 改善同窗 native 输出误差，最终评估仍应保留各维质量，而不将该局部误差当成完整视觉目标。

## 5. 输入验证

初版 `scale_r=+inf` 会通过 `>0` 检查并产生 NaN。已向父任务报告；更新版要求有限且正数，本次复核确认已拒绝该输入。正常有限参数下未发现上述核心公式或选择器实现的错误。
