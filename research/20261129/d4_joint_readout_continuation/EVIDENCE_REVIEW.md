# 四步 D4：独立复算与可继续提取的端点几何

## 复算结果

本次直接读取 R27 `statistics/source/` 中的 `D4_VBENCH_VERIFIED.json`、`D4_VIDEO_AND_LATENT.json`、`D4_GENERATION_VERIFIED.json`。证据绑定提交为 `d415e5ac091d982a891c116f004be64c597f72ad`，评分作业 `214157`。五源为 vbi_0632、vbi_0016、vbi_1095、vbi_0440、vbi_0616，seed 42，均为已暴露开发源。

175 项质量分数、25 条端点记录完整。逐源等权均值与上传 aggregate 的最大差为 2.22e-16。同 codec 的 sidecar/decoded 配对共 400 层码字哈希完全相同。以上核查的是公开证据清单和数值，没有重新读取学校原始视频字节。

| 候选 | 末端 latent 相对 L2 | RGB RMSE | temporal-delta MAE |
|---|---:|---:|---:|
| C64 sidecar | 0.025411612591 | 0.019801042673 | 0.012313246080 |
| C64 decoded | 0.023542174520 | 0.019525875654 | 0.012212738895 |
| INT8 sidecar | 0.007520458031 | 0.016741116615 | 0.011226157931 |
| INT8 decoded | 0.007320965563 | 0.016793382821 | 0.011246493011 |

同 P 接口比较，INT8 的三个端点距离均在 5/5 源下降。latent 相对 L2 的均值下降为 sidecar 70.4054%、decoded 68.9028%；RGB RMSE 下降 15.4534% / 13.9942%；temporal-delta MAE 下降 8.8286% / 7.9118%。这些百分数是“均值差/基准均值”。latent 下降约 70% 应保留为 latent 距离结论，不能转写为视频质量提高约 70%。

同码字 C64 比较，decoded 的三个距离均在 5/5 源下降，均值相对变化分别为 −7.3566%、−1.3897%、−0.8163%；美学分也 5/5 上升，均值 +0.124249 pp。INT8 中改为 decoded 的效应则更小：latent 3/5 下降、均值 −2.6527%；RGB 3/5 下降但均值 +0.3122%；temporal-delta 仅 1/5 下降、均值 +0.1811%。

质量评分有明确取舍：INT8 相对 C64 的背景一致性在 sidecar 中 5/5 下降、均值 −0.637085 pp；decoded 中 4/5 下降、均值 −0.314087 pp。INT8 decoded 美学相对 sidecar 在 4/5 源上升，vbi_0440 单源下降 1.400352 pp，令五源均值变为 −0.036485 pp。仍保留完整五源估计。

四族均通过冻结数值门，完整视频盲审状态仍为 HOLD_REVIEW。数值门指定的五个均值指标和两个单源尾部指标，应与另外单列的主体/背景一致性区分。

## 容量与执行

按 N=31668、H=40、d=128、L=40、A 维数 31、P64 重新计算：C64 BF16 码和 C128 INT8 主码均为每 token/head 128 bytes，总计 6.040191650391 GiB。C64 静态基 0.0244140625 GiB，INT8 FP32 group scales 为 0.189208984375 GiB。计入 A31 和 rho 后，decoded 的已列 GPU 常驻状态分别为 9.179079532623 和 9.343874454498 GiB，差为 0.164794921875 GiB；sidecar 各再加 0.0244140625 GiB。

这些是形状账本，不是峰值分配实测。公开 D4 generation summary 未提供配对 wall time/peak memory。`run_d4.py` 的完整请求结束断言核对前三步 flow、latent 和初始状态；公开摘要只携带生成作业及 receipt 哈希、成片/端点/码字身份，因此应表述为“执行器强制核对且作业完成”，不要表述为本次重新获取了前三步 tensor 字节。

## 新的可判别问题：标量 DID 与向量交互

令四个相对冻结对照的末端误差向量为 e_CS、e_CD、e_IS、e_ID。当前报告中的 DID 是

`||e_ID|| - ||e_IS|| - ||e_CD|| + ||e_CS||`。

它在五源的 latent 均值为 +0.001669945602，RGB 为 +0.000327433225，temporal-delta 为 +0.000120842266，三个量均 5/5 为正。这准确说明 decoded 的**距离收益**在 C64 更大。要解释算子组合，应另外计算

`J = e_ID - e_IS - e_CD + e_CS`。

标量范数非线性，标量 DID 非零可以与 J=0 同时成立。一个直接反例为 e_CS=(1,0)、e_CD=(0,0)、e_IS=(1,1)、e_ID=(0,1)：两个 codec 的 decoded 校正完全相同，J=0，标量 DID=2−sqrt(2)>0。当前观察因此同时兼容“相同校正对不同误差方向有不同效果”和“codec 确实改变校正向量”两类解释。

### 复用已有最终 latent 即可区分

对每个源保存归一化误差 Gram：`G_ab=<e_a,e_b>/||z_ref||²`。4×4 对称矩阵只有 10 个独立实数，可以计算：

- 两个 codec 的 decoded 校正向量的夹角；
- 校正是否沿原误差的反方向，以及校正量是否过大；
- 真正的向量交互 `||J||/||z_ref||`；
- 两个 codec 的剩余误差是否方向接近。

例如 c=e_decoded−e_sidecar，则平方距离收益恰为 `−2<e_sidecar,c>−||c||²`。仅有“收益”时无法区分对齐和幅值；Gram 将两者拆开。若真实最终更新满足同源 `Δz=−sigma3 Δflow`，这些角度也适用于最后一次去噪输出差分，归一化幅值需要相应分母换算。

这项分析只读取已生成端点，无需新视频。它仍然描述闭环末端变化；逐层因果机制继续由固定输入窗口定位。

## 已交付的实现与使用

`endpoint_gram.py` 提供 `summarize(reference, candidates)` 数组接口及 manifest CLI，支持 `.npy` 和 `.safetensors`。候选顺序固定为 C64 sidecar、C64 decoded、INT8 sidecar、INT8 decoded。输出逐源结果与源等权聚合，不把 tensor 元素当独立样本。

现有运行器实际输出为 `<stage>/<family>/<source>.final.safetensors`，张量 key 为 `latent`；参考来自评分命令的 `--d4-reference-latents/<source>.final.safetensors`。`run_d4.py` 的 `final_latent_sha256` 是文件 digest，helper 可据 `D4_GENERATION_VERIFIED.json` 对 20 个候选绑定并校验。公开快照没有这两个学校绝对目录，也没有参考 latent 的预期文件哈希；helper 会记录实际参考文件哈希，不冒充已完成与原始 archive 的认证。

调用现有学校目录：

```bash
python endpoint_gram.py \
  --stage "$D4_STAGE" \
  --reference-latents "$D4_REFERENCE_LATENTS" \
  --generation-receipt D4_GENERATION_VERIFIED.json \
  --out D4_ENDPOINT_GRAM.json
```

或提供含精确路径、key、可选 SHA256 的 JSON manifest。实际目录须取评分作业 214157 的命令参数，不能由项目历史路径猜测。

CPU 核验已包括：上面的 J=0 反例；随机矩阵 Gram 与直接向量交互一致；平方距离收益恒等式；`.npy` manifest 端到端读取、文件哈希、形状和两源等权聚合。真实 D4 Gram 尚未生成，因为当前工作区没有已保存的最终 latent 数组。

`independent_recompute.py` 重新从三份原始 JSON 计算完整质量/距离配对表与容量；结果为 `REPRODUCIBLE_RECOMPUTATION.json`。`GRAM_SELFTEST.json` 只记录合成数学核验。
