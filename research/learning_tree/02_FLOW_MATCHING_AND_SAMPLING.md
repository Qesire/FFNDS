# 第二讲 · 每次去噪究竟往哪里走？

[第一讲](01_INPUT_BRANCHES.md)里，车还是照片上的车，待生成的视频却从一整段噪声出发。现在把生成过程暂停在第一轮结束时。如果此时模型已经给出了一份完整的视频预测，继续调用它有什么用？

## 一次前向覆盖多长的时间？

先看两个方向的变化。在片中，红车从路灯左边开到右边。在生成过程中，车在哪里、背景怎样移动、哪一块路面刚刚露出，都可以在同一次写回中得到修正。第一次前向和最后一次前向覆盖相同的片中时长。沿去噪步观察同一个位置，看到的是模型对这处内容的多次修订。

这里把模型给出的方向叫作**速度**。它和生成中的潜视频一样大。想象锁定一台完全静止的相机，拍一辆停着的车。所有物体都可以静止，模型仍然需要把噪声逐渐变成车和背景。这个例子足以说明去噪速度与物体运动速度的区别。

## 训练时沿直线混合，为什么采样时还要转弯？

先看标准的线性流匹配。训练时取一段真实视频的编码 $z$ 和噪声 $\epsilon$，组成 $x_\sigma=(1-\sigma)z+\sigma\epsilon$。对这对样本，沿 $\sigma$ 增加的方向，速度始终等于 $\epsilon-z$。

模型只拿到混合后的状态、时间和条件。同样一团模糊的红色，可能来自车头已经过灯的样本，也可能来自还差一点才过灯的样本。两种干净画面搭配不同噪声，都能解释眼前的状态。在平方损失下，最优预测取这些可能速度的条件平均。往前走一小步，再看新的状态，各种解释的相对可能性就会变。**沿途重新估计方向，采样轨迹就可能弯曲。**

[Flow Matching 原文](https://arxiv.org/abs/2210.02747)给出条件路径与边缘速度场的关系。[Diffusion Meets Flow Matching 的交互图](https://diffusionflow.github.io/)让你改变数据分布的宽度，直接观察积分轨迹。[CMU 对平均速度的讲解图 2](https://www.cs.cmu.edu/~csd-phd-blog/2026/mean-flows/)进一步区分瞬时方向和整段位移。这里借标准训练目标解释速度的含义，蒸馏模型还会受到自己的训练目标约束。

<details>
<summary>复现图中的小实验 · 给同一个噪声起点两种可能的终点</summary>

把一整段视频的表示简化成一个抽象坐标。设数据端只有 $z=+1$ 或 $-1$，前者的先验概率为 $\pi$。令噪声 $\epsilon\sim \mathcal N(0,1)$ 与 $z$ 独立，$u=1-\sigma$ 从噪声走向数据，$x=(1-u)\epsilon+uz$。在同一进度给定 $x$，两个条件高斯的方差相同，中心分别为 $u$ 和 $-u$。取密度比，得到

$$
\log\frac{p(z=+1\mid x,u)}{p(z=-1\mid x,u)}
=\log\frac{\pi}{1-\pi}+\frac{2ux}{(1-u)^2}.
$$

对某个给定终点，经过当前点的直线斜率是 $(z-x)/(1-u)$。用上面的后验概率平均两支斜率，得到此处的边缘速度。图中的曲线从同一初始噪声出发，逐段按这个速度积分。虚线则始终沿当前切线画到数据端。这里的纵轴只是一维合成状态，两个终点也没有指定为真实的固定镜头和跟拍。

</details>

## 决定一步走多远的是谁？

Wan 的记号从噪声端 $\sigma=1$ 走向数据端 $\sigma=0$。模型给出 $v_k$，调度器指定相邻两点之差 $h_k=\sigma_k-\sigma_{k+1}$。这套四步配置的实数更新为

$$
x_{k+1}=x_k-h_kv_k.
$$

把当前方向一直延长到数据端，得到暂时的终点估计 $\hat z_k=x_k-\sigma_k v_k$。[实际调度器](https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/schedulers/wan/step_distill/scheduler.py#L42-L49)先求这个估计，非末步再加回 $\sigma_{k+1}v_k$。所以模型每一轮都能给出一份终点估计，采样器却只沿这个方向走到下一个时间点。下一轮会根据更新后的整段视频重新判断。

换到 [H3](02B_H3_INPUT_AND_LOOP.md)，若把进度写成 $u=1-\sigma$，速度也随坐标方向反号。比较两个模型时，先看一次写回究竟从什么状态走向什么状态，再比较两条时间表和实际解法。

## 为什么同一段视频会换一套权重？

[Wan2.2 作者的架构说明](https://github.com/Wan-Video/Wan2.2#introduction-of-wan22)把高噪声专家的重点放在整体布局，低噪声专家的重点放在细节。这里的选择发生在一次去噪调用的层面。它没有把车交给一个专家、把路灯交给另一个。FFNDS 的固定四步配置前两次调用高噪声专家，后两次调用低噪声专家。跨过边界时，上一轮写出的整段潜视频接着往下走，但处理它的权重换了。

[LightX2V 的蒸馏说明](https://lightx2v-en.readthedocs.io/en/latest/method_tutorials/step_distill.html)解释了如何把多次求值与引导的效果训练进少步模型。对照时，先固定蒸馏权重和采样器，只改那一处待验证的算子。直接拿官方多步结果与修改后的四步结果比较，会把权重、引导和求解器的差异混在一起。

## 一次偏差怎样留到成片？

假设某一步把车头的轮廓改偏了一点，下一步恢复原模型。原模型现在看到的已经是改过的画面。它可能修正之前的偏差，也可能顺着错误的边缘继续加强。要把这件事看清，可以保留两份状态，让原模型分别读取它们，再用候选方法读取其中改过的那份。前一组比较揭示历史状态的影响，后一组比较揭示本步算子在同一输入上增添的变化。

<details>
<summary>展开四步时间表、原始模型与蒸馏版本、闭环误差推导</summary>

[上游 main scheduler](https://github.com/ModelTC/LightX2V/blob/main/lightx2v/models/schedulers/wan/step_distill/scheduler.py)；固定运行的[源码与轨迹审计](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/research/20261022/R12_E0_runtime_reconstruction.json)。2026-12-11 已经通过 GitHub 读取 [固定 LightX2V 版本的调度器源码](https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/schedulers/wan/step_distill/scheduler.py)，与仓库保留审计吻合。

### HHLL 四步的实际时间
configured=[1000,750,500,250], shift=5, sigma(u)=5u/(1+4u), model timestep=1000*sigma。已核对 native sigma=[1,.9375,.8333333134651184,.625]，终点0。
| step | expert | sigma | h |
|---|---|---:|---:|
|0|high|1|.0625|
|1|high|.9375|.104166687|
|2|low|.833333313|.208333313|
|3|low|.625|.625|

固定输入 flow 误差的直接 latent 更新系数为 h：末/首=10，末/第二≈6。不能等同于局部FFN到终端视频的敏感度；实际传播及误差方向决定终局。
[UB1 历史验证](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/docs/28_固定步间计算预算对照.md)：25/50/50/75% 主FFN宽，全程 50% 主 MAC，原正式20完整FFN 1.546111×；补充20 imaging 下降3.166%，未跨源验收。原预算并非由 h 推导。

### 原始多步模型 O、四步蒸馏 D 与候选 S
O: [官方 Wan2.2 I2V](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/image2video.py) 支持 FlowUniPC、FlowDPM-Solver++，通常执行条件与负文本两条分支，v_cfg=v_neg+w(v_cond-v_neg)，其中 v_neg 表示负提示分支的预测。[CFG](https://arxiv.org/abs/2207.12598)，[UniPC](https://arxiv.org/abs/2302.04867)，[DPM-Solver++](https://arxiv.org/abs/2211.01095)。
D: 固定 FFNDS LightX2V 四步蒸馏、CFG disabled、HHLL；其参数、训练和采样器均可与 O 不同。[LightX2V 文档](https://lightx2v-en.readthedocs.io/en/latest/method_tutorials/step_distill.html) 说明 DMD 和 CFG 蒸馏路线；[DMD2 NeurIPS 2024](https://arxiv.org/abs/2405.14867) 分布匹配与模拟推理态多步训练。DMD2 具体训练配方与本项目冻结权重尚未逐项绑定；不宣称轨迹或损失完全相同。减少模型求值次数（NFE）、减少每次执行成本是不同优化轴。
S: 在 D 基线上改 FFN。相同 seed/图/文本/调度保证对照，D 本身与 O 的生成差异单独核对。四步同专家仅两次前向，跨专家不能直接把 FFN 当同一函数。

### 闭环误差：精确有限状态分解（ALG，实数 Euler）
设 dense 状态 x_k^D，候选 x_k^S，d_k=x_k^S-x_k^D；固定条件及专家下 v_k^D(x), v_k^S(x)。若候选带缓存，v_k^S 还隐含其真实历史状态。
e_k=v_k^S(x_k^S)-v_k^D(x_k^S)（同候选输入、整网 flow 偏差）。
P_k=d_k-h_k[v_k^D(x_k^S)-v_k^D(x_k^D)]；
N_k=-h_k e_k；
d_{k+1}=P_k+N_k。
平方范数 = ||P||²+||N||²+2<P,N>。历史轨迹变化、当前候选作用、交叉项分别测量；相同输入的局部 FFN 差异还需经过层后缀、head 才成为 e_k。
局部线性化：A_k=I-h_k J_x v_k^D；d_K≈-sum_k (A_{K-1}...A_{k+1}) h_k e_k，d_0=0，忽略高阶项。终端像素再经 decoder Jacobian；视频运动/纹理等任务目标不能以全局 MSE 自动替代。实际有限精度需原生重放验证。
现有[旧版发现谱系](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/research/EXPERIMENT_FINDINGS_ATLAS.md) 已记录局部误差、前缀、整网状态和有符号交叉项研究；[当前图谱](../EXPERIMENT_FINDINGS_ATLAS.md) 提供逐位置锚点、成片质量与反例。

</details>

## 从这里已经能够推导哪些研究机会？

把同一份近似预算分别放在早期或晚期。只根据步长判断，晚期的速度误差在本次写回中更显著。如果早期差异改动了整条运动轨迹，后续的反馈也可能让早期干预主导终局。记录每次干预后的整网速度、下一步输入、车头和灯杆的轨迹，就有办法分辨这两种解释。

<details>
<summary>展开 R07–R09 与研究索引</summary>

本阶段已收口；[机制回顾](MECHANISM_REVIEW.md)、[文献清查](LITERATURE_AUDIT_20261211.md) 与 [机会优先队列](RESEARCH_PRIORITY_QUEUE.md) 是当前统一入口。AutoTarget 是 solver-aware 缓存对象及 Euler 端点等价的新增直接先例。

R07–R09 的新增文献初查与研究问题见[研究机会总表](RESEARCH_OPPORTUNITIES.md)，包含 Align Your Steps、AlignCache 及固定调度内的 FFN 预算优化。以下保留本讲初始推导。
R07 采样/预算：G01/G08。UniPC、DPM-Solver++、Rectified Flow、DMD2；将步长/状态传播与每步真实省算联合建模。保持 D4 训练匹配时间表为基准，先改变计算精度或 probe 分配。h 只作直接权重；若改变 solver/时间点，单独检验蒸馏权重适配。
R08 轨迹感知近似/误差校正：G19→G07→G08。TaylorSeer https://arxiv.org/abs/2503.06923 ; SenCache https://arxiv.org/abs/2602.24208 ; Chipmunk https://arxiv.org/abs/2506.03275 。研究当前输入增量、方向敏感性、带历史状态的闭环，结合当前 FFNDS 逐位置锚点。以同预算、同源输入、原生 flow 有限干预及成片验收区分 h 权重和真实 downstream sensitive direction。
R09 条件引导与分支复用：G03/G07。CFG https://arxiv.org/abs/2207.12598 ; FasterCache https://vchitect.github.io/FasterCache/ ; DMD2 https://arxiv.org/abs/2405.14867 。研究条件与无条件的共享/差模、条件敏感度与训练式 guidance 蒸馏。四步冻结 D 已关闭显式 CFG，优先对 O 或明确存在双分支的版本研究。

</details>

## 自测

如果在最后一次前向之后只改变采样器的步长，这次预测的速度也会改变吗？

<details>
<summary>按发生的先后核对</summary>

固定模型输入和时间，已经算出的速度保持不变。步长改变的是写回位置。若改动发生在中途，下次调用还会读到这份变化。调整整张时间表则可能连模型输入的时间也一起改动。

</details>

[下一讲 · 同一张照片为什么每一步都能产生新影响？](03_INFORMATION_DEPENDENCY.md)
