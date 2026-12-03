# FFNDS 的可复用认识与分层设锚的出发点

Wan2.1 四步学生上，首步已经给每层留下了全场 FFN 状态。这里的“分层设锚”专指**第三步哪些层值得再做一次全场 FFN，并把真实状态交给末步**。截至上一轮，成片已比较过第三步所有层都刷新、所有层都沿用首锚，以及只切换真实输出或新缓存的两种诊断。由这些实验可以给选层规定目标和对照，具体层集仍须在真实轨迹上评定。[全层刷新四格](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/THIRD_STEP_REFRESH.md)

## 认识是怎样积累的

| 研究转折 | 能重复核对的现象 | 对后续设计的约束 |
|---|---|---|
| 从四步复现中发现旧方法的失效方式 | Wan2.2 的 Chipmunk 适配方案在 11 个开发来源上，运动平滑相对原生的配对中位差仅 −0.166 个百分点，连续运动幅度与同源原生之比的中位数却只有 0.5112。Wan2.2 前两步和后两步分别使用两个专家。Wan2.1 四步共享权重，末步 FFN 输入到第一步、第三步的距离比中位为 1.8763，三个来源的 40 层全部大于 1。 | 四步时一次遗漏的写入可跨过很长的输入距离。光流幅度要与平滑分同时测量。距离反映锚点老化，尚未证明蒸馏本身导致漂移，也没有给出应刷新哪些层的排序。[旧法复现](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261117/ffnds_strict_reproduction/QUALITY_AND_COST.md) · [调度与输入距离](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/FOUR_STEP_RECOVERY.md) |
| 识别可以便宜重算的主项 | Wan2.2 第 19 层在 11 个开发来源上，以只用 FFN 锚点的门后点和邻边误差为 100。按顺序重算选中通道、加入未选通道的线性响应、拟合 16 个模态、接上完整探针读出，误差依次为 68.38、25.30、23.35、22.86。 | 保留预编译的折叠线性响应。当步少量原生标签帮助估计未选通道合写的剩余非线性。各段数字是依固定顺序计算的边际变化。[算子与逐项消融](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/FOUR_STEP_RECOVERY.md) |
| 检验单锚能否预测余下非线性 | Wan2.1 第 13 层首末步，最大的 1% 位置－通道组合承载 22.68% 的隐藏余量能量，最大的 1% 固定通道只承载 3.06%。选定的 32 个遗漏通道中，只用首锚预测预激活位移的留出 $R^2$ 为 0.522，对未来预激活则为 0.0089。 | 差分里包含已知的旧端点。估计新状态时须剥离这一来源的可预测性，同时测旧项打乱、当步项打乱和最终输出。[非线性的实际分布](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/NONLINEAR_GEOMETRY.md) · [旧项与未来项对照](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/ANCHOR_WRITE_COMPENSATION.md) |
| 把局部校准接回视频生成 | Wan2.1 分层分步调整旧场保留率，在九个层步的留出联合误差上降低 23.97%–51.18%，但在三条配对视频上主体与连续运动均下降。用首锚替换全部第三步锚时，美学均分从 63.562 降至 56.497，连续运动从同源原生的 78.96% 降至 69.22%。 | 层内残差适合定位误差，最终选层还要测其对后续层、末步及成片的作用。用视频帧数充当来源数会虚增精度。[补偿的成片对照](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/ANCHOR_WRITE_COMPENSATION.md) · [单锚成片](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/ANCHOR_ESTIMATION_RECOVERY.md) |
| 分开第三步的两种用途 | Wan2.1 三个共同来源上，第三步由近似改发真实输出，第四步读首锚时，连续运动下降 2.066 个百分点。第四步读新锚及晚段包时，连续运动上升 5.871 个百分点。交互 +7.937 个百分点，三源均为正。按双锚减单锚方向的末端投影计，约 19.59% 来自第三步即时潜变量变化，23.46% 来自该变化在旧锚下继续传播，56.95% 来自给相同末步起点换新锚及晚段包。 | 一次刷新既可写进当前轨迹，也可为末步留下状态。按层保留完整“发出＋建锚”动作最贴近生产机制。全层四格把缓存与晚段参数一起切换，两者各自的成片效应仍未识别。[四格评分和末端张量](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/THIRD_STEP_REFRESH.md) |

## 哪些量、哪些联合值得校准

**FFN 应估计通道写到输出空间后的有限变化。** 设 $U$ 为实际到达层输入，$z=UW_1+b_1$，$Y=\phi(z)W_2+b_2$。令 $Q$ 包含选中通道的真实非线性与其余通道的折叠线性项，$H=Y-Q$。首锚底座恰为 $Q(U_s)+H(U_a)$，其误差为 $H(U_s)-H(U_a)$。tanh-GELU 可精确写成 $\phi(z)=z/2+g(z)$，$g$ 为随 $|z|$ 增长的偶函数。一个通道从锚到当前的遗漏响应为 $(1/2-\beta)\Delta z+\Delta g$，合写后还会沿 $W_2$ 相消或相加。上述恒等式在同权重、实数运算下成立，实际回放还包含 INT8 首锚和 BF16 舍入。[有限变化与舍入核查](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/NONLINEAR_GEOMETRY.md)

**必须先扣除当前读出已经能解释的写入。** P64 表示当步计算 64 个位置的全宽真值。若固定输入、特征和标签线性读出 $L$，给底座增加 $D$ 并重拟探针后，在未观测位置 $H'$ 真正增加的是 $d=D_{H'}-LD_P$。设 $e$ 是原先留出误差，$J$ 包含门控与逐点、邻边权重，则净平方收益为 $2\langle Je,Jd\rangle-\|Jd\|^2$。Wan2.1 第 13 层两个生产步对中，模态和核联合拟合比仅用核降低 2.427% 的联合平方误差，但比先模态再核只低 0.149%。已有结构有互补作用，更复杂的求解本身提供的增量很小。该恒等式检验同一固定输入下的候选，全网改变输入后的误差需要重新实测。[联合读出的受控复算](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/ESTABLISHED_FUNCTIONS.md)

**选择宽度、预测秩和精算层数是三个不同的问题。** Wan2.1 第 13 层 1→4 的独立固定输入实验中，在其 FP32 加半幅核基线上，秩 4、16、64 的廉价预测分别降低 8.38%、9.25%、9.03% 的联合平方误差，允许读取留出答案时秩 64 却可覆盖 55.99%。提高表示上限、从 64 个位置辨识系数和改变整网动力学各有代价。上一轮真实三个旧方向加两个新方向，逐来源看双锚答案来组合，也只涵盖 3.749% 的实际单双锚终点差异平方。有理由扩大干预范围，现有数字无法锁定最佳层数。[秩与预测性的分离](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/NONLINEAR_GEOMETRY.md) · [五个实际终点方向](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/THIRD_STEP_REFRESH.md)

**浅层与中深层观测到了不同的结构。** 固定同一输入和双锚目标时，第 0 层把第三步 P64 的平均残差广播到末步，留出联合平方误差下降 10.834%。只用第四步本身的 P64 下降 27.812%。对第 13、26 层，提供第三步真实全场遗漏作离线参照，可分别下降 81.782%、80.665%。只给正确配对的第三步 P64，则只有 0.694%、0.544%。真实全场参照使用了额外标签。第 13、26 层表现出的信息缺口适合提出选层候选，单凭三个层的局部数据无法断言整个深段应同时刷新。这批视频中只用第四步 P64 的方案通过原单锚探索门槛，美学提高 0.041 个百分点，仅占单双锚美学差距约 0.58%。[不同层的固定输入与整片对照](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/THIRD_STEP_REFRESH.md)

## 注意力和 FFN 哪些认识可以共用

若 $Z$ 为选区归一化后的注意力输出，$\rho$ 为遗漏的概率质量，$\bar V_o$ 为遗漏键的条件值均值，则 $O-Z=\rho(\bar V_o-Z)$。给定 $\rho$ 仍需知道向哪个方向补写。当两种算子均已在当前输入重算廉价主项，剩下的任务都是从旧状态和当前少量原生观测恢复**遗漏的输出写入**。但“向首锚存更多”只在新增量覆盖当前仍难以估计的方向时才有价值。Wan2.1 固定输入注意力控制中，把真实旧遗漏状态的误差定为 1，仅把中心化写入换成当前真值，留出门后平方误差降至 0.2851，仅换遗漏概率则为 0.9866。完整按头历史增益与关闭历史的末步成片对照，主体三源均升、平均仅 +0.0212 个百分点，成像与美学均值下降。[遗漏状态受控替换](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/COMPACT_INTERVENTION.md) · [按头增益的成片](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/PROFILE_VIDEO_RESULTS.md)

近似注意力有独立的耗时作用，优先权主张应落在具体机制上。Re-ttention 的式 8–10 已包含保留概率和尾部写入。冻结共同路由、概率和旧状态后，FFNDS 可单独检验的增量是以当步 value 均值、尺度解码旧的中心化写入，并接入当前原生探针。在 Wan2.2 四个压力来源×四层的该项对照，冻结旧坐标的投影前留出平方误差为使用当前坐标的 1.2559 倍，14/16 个面板改善。实验没有运行对方完整路由和更新规则，尚无同预算端到端胜负。Wan2.1 六格同卡 A100 去噪计时中，单开近似 FFN 省 1.432 秒，单开 Compact 注意力省 9.535 秒，两者同开省 10.794 秒。另一个明确的比较是在固定原生 FFN 时，注意力从双锚换到单锚 Compact，**完整请求**又省 4.752 秒。这是一个提示、每臂热身一次并计时三次。[最近的公式对照与方法原文](https://arxiv.org/html/2505.22918v3#S4.SS2) · [坐标控制与先例](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/MARGINAL_CALIBRATION.md) · [六格计时复算](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/ESTABLISHED_FUNCTIONS.md) · [请求与去噪分解](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/FOUR_STEP_RECOVERY.md)

## 选层时应保护哪些成片结果

**困难样本要能改变待估参数。** 若当前无约束二次拟合为 $Ga=c$，加入来源 $i$ 后的参数变化为 $(G+G_i)^{-1}(c_i-G_i a)$，条件是矩阵可逆且解仍处于可行域内部。既有 Wan2.2 实验中，等预算普通供体对一个共享注意力运输系数的移动是困难供体的 7.20 倍。四个独立压力来源上，困难供体相对普通供体成像赢三条、美学赢一条，未达到预设的成像改善标准。对一个层集，困难应具体到哪个来源的主体、运动或成像受损，以及可用的层干预是否沿正确方向改写。逐帧幅度、局部残差和提示语义的预测力要分别检验。[困难供体的参数和视频对照](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/MARGINAL_CALIBRATION.md)

**平均达标与同片各维同时达标需要分别报告。** Wan2.2 既有 50 源、每源一个种子的三臂视频中，压缩联合配方相对 BF16 联合参照在七项维度均值上都达到预设 0.5 个百分点非劣界限。相对原生四步为五项。改问每个来源是否七维都没有退超过 0.5 个百分点，分别只有 36/50、18/50。这个较大样本来自 Wan2.2，不能作 Wan2.1 分层配方的效果量。Wan2.1 上一轮 24 条视频对应八臂共用三个提示，每提示一个种子，五项评分和每片 40 对光流都有价值，但既有开发提示上的提升仍需新提示和新种子复核。[50 源主实验](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/research/20261130/partial_int8_joint/school_execution/MAIN_COMPARISON_RESULTS.md) · [逐来源再分析](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/ESTABLISHED_FUNCTIONS.md) · [Wan2.1 的评分单位](https://github.com/Qesire/FFNDS/blob/0c8839bd6fd8bd911eed24588032cfb4be0a94ae/reports/20261201/unified-probe-calibration/THIRD_STEP_REFRESH.md)

在固定的 40 层 Wan2.1 日程，若第三步给 $k$ 层增加完整锚，每片共有 $40+k$ 个全场全宽 FFN 站点和 $120-k$ 个仅取 64 行的全宽站点。令 $N=32760$，则全宽行数为 $(40+k)N+64(120-k)$。第一步全算、第四步仍按每层既定锚恢复，这个计数在所有同 $k$ 层集间相等。它使“少花多少原生计算”可检验。实际层序、缓存寿命、权重包的驻留和额外矩阵乘会影响时延。若层集使主体和运动改善却牺牲成像，或使局部误差下降却没有缩短完整请求，两项结果都应保留。选层的判据最终应同时给出**真实时延、到指定参照的终点变化、同源成片的各维配对差与退化来源数**。

## 分层干预后的更新

**可以只在部分层建立第三步锚。当前仍以全 40 层的双锚 Compact 为质量参照。** 在两个面板中，中部 10 层都比平均深度相同的分散 10 层更接近双锚终点，分散组都保有更高的平均运动幅度，两组的平均美学排名却发生翻转。把全 40 层缩到十层，整片实测少用 0.39–0.50 秒，原有全场缓存池仍占 25.12 GiB。若目标是少存信息，可以单独决定每一层何时发出真实输出、何时保留历史、保留哪部分。固定相同读出器，第 13 和 26 层从首锚保留旧场的最优比例很低，在第三步建锚后保留部分旧场却相当有用。 两种取消第 13 层存储的方案都使开发组美学与运动幅度均值下降。两批层集比较共 35 段视频，另有 6 段存储干预，合计 41 个不同原片、205 项视频评分、1,640 对连续光流。

[分层成片、同卡耗时及存储决策](LAYER_ANCHORS.md)
