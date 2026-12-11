# Wan 机制学习与研究树：02 Flow Matching、生成调度与误差传播

日期：2026-12-11。接续 [01 输入与独立研究枝](01_INPUT_BRANCHES.md)。定位 G01/G02/G07/G08/G09/G10；不改变当前运行方法或授权。

## 1. 连续生成的数学对象
条件 c 为文本与 I2V 首帧。数据潜变量 z~p_data(z|c)，噪声 eps~N(0,I)。采用 Wan 推理噪声方向 sigma=1 (noise) → 0 (data)。线性路径 x_sigma=(1-sigma)z+sigma eps，监督速度 v=eps-z。平方损失下最优边缘预测 E[eps-z | x_sigma,sigma,c]。训练配对直线不等于 learned marginal ODE 的每一条积分轨迹直线。求解 dx/dsigma=v_theta(x,sigma,c)，最终 VAE decode。
[Flow Matching](https://arxiv.org/abs/2210.02747)、[Rectified Flow](https://arxiv.org/abs/2209.03003)、[Wan report](https://arxiv.org/abs/2503.20314)。原报告若用 noise→data 正向 t，则 t=1-sigma、速度符号反转。

## 2. 模型与积分器
v_k=v_theta(x_k,sigma_k,c)，h_k=sigma_k-sigma_{k+1}>0。实数 Euler x_{k+1}=x_k-h_k v_k。等价 clean estimate zhat=x_k-sigma_k v_k，噪声端估计 epshat=x_k+(1-sigma_k)v_k。LightX2V 原生先减 sigma_k v_k，非终步再加 sigma_next v_k，FP32 后转回 latent dtype，合并算式不保证位一致。
[上游 main scheduler](https://github.com/ModelTC/LightX2V/blob/main/lightx2v/models/schedulers/wan/step_distill/scheduler.py)；固定运行的[源码与轨迹审计](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/research/20261022/R12_E0_runtime_reconstruction.json)。2026-12-11 已经通过 GitHub 读取 [固定 LightX2V 版本的调度器源码](https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/schedulers/wan/step_distill/scheduler.py)，与仓库保留审计吻合。

## 3. HHLL 四步的实际时间
configured=[1000,750,500,250], shift=5, sigma(u)=5u/(1+4u), model timestep=1000*sigma。已核对 native sigma=[1,.9375,.8333333134651184,.625]，终点0。
| step | expert | sigma | h |
|---|---|---:|---:|
|0|high|1|.0625|
|1|high|.9375|.104166687|
|2|low|.833333313|.208333313|
|3|low|.625|.625|

固定输入 flow 误差的直接 latent 更新系数为 h：末/首=10，末/第二≈6。不能等同于局部FFN到终端视频的敏感度；实际传播及误差方向决定终局。
[UB1 历史验证](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/docs/28_固定步间计算预算对照.md)：25/50/50/75% 主FFN宽，全球50%主MAC，原正式20完整FFN 1.546111×；补充20 imaging 下降3.166%，未跨源验收。原预算并非由 h 推导。

## 4. 原始多步模型 O、四步蒸馏 D 与候选 S
O: [官方 Wan2.2 I2V](https://github.com/Wan-Video/Wan2.2/blob/main/wan/image2video.py) 支持 FlowUniPC、FlowDPM-Solver++，通常执行条件与负文本两条分支，v_cfg=v_null+w(v_cond-v_null)。[CFG](https://arxiv.org/abs/2207.12598)，[UniPC](https://arxiv.org/abs/2302.04867)，[DPM-Solver++](https://arxiv.org/abs/2211.01095)。
D: 固定 FFNDS LightX2V 四步蒸馏、CFG disabled、HHLL；其参数、训练和采样器均可与 O 不同。[LightX2V 文档](https://lightx2v-en.readthedocs.io/en/latest/method_tutorials/step_distill.html) 说明 DMD 和 CFG 蒸馏路线；[DMD2 NeurIPS 2024](https://arxiv.org/abs/2405.14867) 分布匹配与模拟推理态多步训练。DMD2 具体训练配方与本项目冻结权重尚未逐项绑定；不宣称轨迹或损失完全相同。减少模型求值次数（NFE）、减少每次执行成本是不同优化轴。
S: 在 D 基线上改 FFN。相同 seed/图/文本/调度保证对照，D 本身与 O 的生成差异单独核对。四步同专家仅两次前向，跨专家不能直接把 FFN 当同一函数。

## 5. 闭环误差：精确有限状态分解（ALG，实数 Euler）
设 dense 状态 x_k^D，候选 x_k^S，d_k=x_k^S-x_k^D；固定条件及专家下 v_k^D(x), v_k^S(x)。若候选带缓存，v_k^S 还隐含其真实历史状态。
e_k=v_k^S(x_k^S)-v_k^D(x_k^S)（同候选输入、整网 flow 偏差）。
P_k=d_k-h_k[v_k^D(x_k^S)-v_k^D(x_k^D)]；
N_k=-h_k e_k；
d_{k+1}=P_k+N_k。
平方范数 = ||P||²+||N||²+2<P,N>。历史轨迹变化、当前候选作用、交叉项分别测量；相同输入的局部 FFN 差异还需经过层后缀、head 才成为 e_k。
局部线性化：A_k=I-h_k J_x v_k^D；d_K≈-sum_k (A_{K-1}...A_{k+1}) h_k e_k，d_0=0，忽略高阶项。终端像素再经 decoder Jacobian；视频运动/纹理等任务目标不能以全局 MSE 自动替代。实际有限精度需原生重放验证。
现有[旧版发现谱系](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/research/EXPERIMENT_FINDINGS_ATLAS.md) 已记录局部误差、前缀、整网状态和有符号交叉项研究；[当前图谱](../EXPERIMENT_FINDINGS_ATLAS.md) 提供逐位置锚点、成片质量与反例。

## 6. 从这里已经能够推导哪些研究机会？

本阶段已收口；[机制回顾](MECHANISM_REVIEW.md)、[文献清查](LITERATURE_AUDIT_20261211.md) 与 [机会优先队列](RESEARCH_PRIORITY_QUEUE.md) 是当前统一入口。AutoTarget 是 solver-aware 缓存对象及 Euler 端点等价的新增直接先例。

R07–R09 的新增文献初查与研究问题见[研究机会总表](RESEARCH_OPPORTUNITIES.md)，包含 Align Your Steps、AlignCache 及固定调度内的 FFN 预算优化。以下保留本讲初始推导。
R07 采样/预算：G01/G08。UniPC、DPM-Solver++、Rectified Flow、DMD2；将步长/状态传播与每步真实省算联合建模。保持 D4 训练匹配时间表为基准，先改变计算精度或 probe 分配。h 只作直接权重；若改变 solver/时间点，单独检验蒸馏权重适配。
R08 轨迹感知近似/误差校正：G19→G07→G08。TaylorSeer https://arxiv.org/abs/2503.06923 ; SenCache https://arxiv.org/abs/2602.24208 ; Chipmunk https://arxiv.org/abs/2506.03275 。研究当前输入增量、方向敏感性、带历史状态的闭环，结合当前 FFNDS 逐位置锚点。以同预算、同源输入、原生 flow 有限干预及成片验收区分 h 权重和真实 downstream sensitive direction。
R09 条件引导与分支复用：G03/G07。CFG https://arxiv.org/abs/2207.12598 ; FasterCache https://vchitect.github.io/FasterCache/ ; DMD2 https://arxiv.org/abs/2405.14867 。研究条件与无条件的共享/差模、条件敏感度与训练式 guidance 蒸馏。四步冻结 D 已关闭显式 CFG，优先对 O 或明确存在双分支的版本研究。
以上是理论推导与定向文献索引，未跑新 GPU 实验。下一讲：[信息依赖分解与 DiT Block 入口](03_INFORMATION_DEPENDENCY.md)，由调度差分返回 patch 表示，并分解每层 residual、时间调制、文本与位置依赖；继而深化 Self/Cross-Attention 与 FFN。
