# Wan2.1 T2V 四步方法的冻结源码

这八个 Python 文件保留了学校实验使用的字节。三种方法共用同一套重校 FFN、校准参数和请求评测入口。两个 31 列方案分别替换第三、四步的 attention 计算，FFN 均保留两次真锚。成片、画质分、时间与显存见[对应结果](../README.md)。

| 文件 | 实际作用 | 对应的学校作业 |
|---|---|---|
| [ffn_recal.py](ffn_recal.py) | 按 I2V 的逐源 512 token 面板重新采集 T2V FFN，拟合 40 层的两个时序位置 | 226547 |
| [attention_recal.py](attention_recal.py) · [seal_recal.py](seal_recal.py) | 在 Dense 和重校 wide8192 两种背景上采集 attention，拟合并封存其与 FFN 参数的对应关系 | 226552、226553、226555 |
| [evaluate_recal.py](evaluate_recal.py) · [run_wan21_j11.py](run_wan21_j11.py) | 双锚 J11、Dense 的生成与配对评测，以及三种方法共用的 attention/FFN 接口、轨迹断言和稳态计时 | 226603、226605、226607 |
| [compact_attention.py](compact_attention.py) | 第三步计算当前路由、31 列特征和探针拟合，第四步用当前探针更新历史读出的标量与截距 | 227175、227176、227177 |
| [pca_residual_attention.py](pca_residual_attention.py) | 第三步执行全行 attention，从真实残差拟合 31 维基，第四步用当前探针作正则化回归 | 227192、227194、227193 |
| [frozen_260.py](frozen_260.py) | 按预先固定的提示词运行 Dense 及三个候选，记录四步张量、核对共用轨迹并评分 | 227206、227208。[第 260 条协议](../receipts/holdout/LOCK_PROMPT_260.json) |

## 如何核对源码

原文件来自学校作业的本地提交目录 `work/wan21_j11_recal/`，公共 J11 入口来自 `work/wan21_j11_transfer/`。15 份输入清单均以归档提交器离线重建，并逐份对上相应学校提交收据的 `input_sha256`。每份完整清单的键为文件名，值为该文件的 SHA-256。按文件名字典序逐行拼接“摘要、两个 ASCII 空格、文件名、LF”，取整个清单的 SHA-256 即得收据值。[各作业输入清单及收据摘要](job-inputs.json)

`run_wan21_j11.py` 单独由已验证的 `evaluate_recal.py` 在 `setup` 中强制检查文件哈希，冻结副本的 SHA-256 与代码内写定的 `4e2e340604af4d15ebac6f96aeccfcea762e9238838e7c1d28416fba588dc21e` 相符。[评测入口](evaluate_recal.py)

在保留 LF 换行的源码目录中运行 `sha256sum -c SOURCE.sha256`，可检验八个文件的字节。[逐文件摘要](SOURCE.sha256)

## 完整运行所需资产

实际运行还要加载与收据一致的 LightX2V、Wan2.1-T2V-14B 底模和四步蒸馏权重、官方配置与提示词、FlashAttention 2、PyTorch/CUDA，以及已有 FFN/attention 运行时和拟合模块。生成需要 `PARAMS.json`、80 组逐位置 FFN 参数和 `attention.pt`。从头重校还依赖采样器、旧 attention 拟合输入与三源采集。官方评分使用冻结的 VBench 模块、元数据及三个指标的模型权重。这份快照用于核验实现。独立复跑需先配齐上述资产。[校准及评测记录](../README.md)
