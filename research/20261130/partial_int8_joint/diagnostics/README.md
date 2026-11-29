# 完整视频与最终 latent 诊断

本入口在实际生成后运行，不加载生成模型，不进入正式计时，不设置局部指标通过才生成的条件。五臂共用 [EVALUATION_SPEC.json](../EVALUATION_SPEC.json) 的同源输入、seed42、832×464、81帧、16fps；`METRIC_BINDING.json` 由本轮的 `runtime/build_joint_binding.py` 绑定真实文件。

```bash
python research/20261130/partial_int8_joint/diagnostics/run_joint_diagnostics.py \
  --binding /ABS/METRIC_BINDING.json \
  --source vbi_1095 \
  --out /ABS/JOINT_DIAGNOSTICS

python research/20261130/partial_int8_joint/diagnostics/run_joint_diagnostics.py \
  --binding /ABS/METRIC_BINDING.json \
  --out /ABS/JOINT_DIAGNOSTICS
```

`/ABS` 表示学校环境的实际产物路径。首片视频打包本身可在生成1095后立即执行，不需等待这个完整50源评分binding。上面 `--source` 用于对已经绑定的首片单独导出诊断；第二条能复用同一绑定下完成的逐源结果，最后保存50源索引。

需要原学校评分环境中已有的 NumPy、PyTorch、safetensors、imageio-ffmpeg、OpenCV。本地CPU源码／小矩阵检查不冒充视频诊断运行。

## 输出及单位

每源对 D4 和 M00 分别比较其余四臂，共8个配对。保存每个候选／参照的身份，提供以下实际计算：

- `final_latent_relative_l2`：自己第3步结束后的 `||z_candidate−z_reference||₂ / ||z_reference||₂`；CPU读取已验hash的最终tensor，未重放旧状态。
- `rgb_rmse_0to1`：整片全部像素MSE开方后除255；不是逐帧RMSE的均值。
- `rgb_mae_0to1` 和 `temporal_delta_rgb_mae_0to1`：复用原 `eval_anchor10.pixel_distance`，分别使用81帧与80个相邻转移。
- 原 `ffnds_video_metrics.evaluate` 的全帧观察、16帧窗、帧间变化、Farnebäck位移、成对光流差、前后流一致性和原工具的逐帧RMSE汇总。光流单位为最长边320缩放坐标下的像素。
- 四臂最终latent交互 `z_J11−z_F10−z_A01+z_M00` 对M00范数的相对L2。非零表示完整轨迹数值非加性，不能单独归因为某一个物理机制。

工具保留旧运动指标的公式与阈值。低运动参照的幅度比可能不稳定，应同时查看分子分母及原视频；运动增大、latent距离更低、图像差更小，都不单独代表画质或动作成功。结果的人审字段保留 `NOT_REVIEWED`，不产生VBench通过标志或伪造耗时。

每源写 `SOURCE/VIDEO_LATENT_AND_MOTION.json`，完整索引为 `DIAGNOSTICS_INDEX.json`。缺失／损坏输入直接报具体错误，不填零。恢复要求相同binding和适配器，且视频与最终latent实际字节仍匹配。

## 精确复用的代码

| 函数 | 原文件与固定版本 | SHA256 |
|---|---|---|
| 全片RGB解码、pixel_distance | `research/20261124/attention_wide8192/results/joint39/c_dense_baseline/eval_anchor10.py`，父版本 `4ca330a6...`；本轮 `runtime/source/` 快照 | `70de41c15205f3fd58ed150396252b081b556915fc6ec163e0b0335a9b80e4db` |
| 原有全帧光流／时序诊断 | `tools/ffnds_video_metrics.py`，父版本 `4ca330a6e9de43a737cc0fc2307673b2f2b50f3b`；本目录 `source/` 精确快照 | `0c6ab066674adb2a04097978ced52abcd7cbf1125918b74d59cf976a56ffec66` |

后者Git blob为 `7916aadcb3ce135aa4f362fd1bf7a4730040a44c`。入口在导入前核对这两个代码文件的SHA，原公式不重新实现。
