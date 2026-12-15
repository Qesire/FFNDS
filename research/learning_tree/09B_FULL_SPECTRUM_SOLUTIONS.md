# 全结构研究机会的后果、恢复过程与数学结构

日期：2026-12-15。各项沿用整模型研究谱的算子、依赖和生命周期；本表补足可执行恢复过程。来源事实、数学推导和模型内实测按原条目分别标识。

[完整恢复推导](09_CONSTRUCTIVE_PHASE_RECOVERY.md) · [文献操作清查](09A_CONSTRUCTION_LITERATURE.md) · [原研究谱](08_FULL_STRUCTURE_RESEARCH_SPECTRUM.md)

## S01 · 只执行条件读出所依赖的编码前缀

**作用位置与前提。** encode；固定端口读取 Qwen hidden_states[50]，即语言 block 49 后的状态，却执行完整 64 层。

**具体后果。** 把模型配置直接截短会让 final norm 提前落在原中间读出处，改变条件。

**恢复过程。** 在原 block 49 输出处提前返回 hidden_states[50] 的同一张量；只保存该读出，不执行后十四层或提前施加 final norm。对照原完整条件编码器逐元素核验。

**数学结构。** 依赖闭包与提前返回：输出仅依赖其祖先节点。

**实际成本。** 主要影响请求准备，不减少每步 50 层主干；长视频去噪占比大时收益被摊薄。

**证据范围。** 固定源码推出的依赖剪枝，未测 H3 性能。

**来源。** [1](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/encoders.py)

## S02 · 缓存固定条件的入口计算

**作用位置与前提。** encode；H3 context_embedder 与两个 refiner 只读固定条件；目标 latent 在主干入口前才加入。

**具体后果。** 把固定条件入口与受当前时间调制的状态混为一体，会跨调用复用错误的条件 K/V。

**恢复过程。** 缓存编码、投影和 refiner 之后的 C0，以条件、权重、原布局和数值路径为键；本次 AdaLN 与 joint block 从 C0 正常执行。

**数学结构。** 部分求值：先固定参数化函数中与动态输入无关的子图。

**实际成本。** 缓存 N_c×5376；节省随调用次数增长，需计入 offload/搬运与构造成本。

**证据范围。** 源码依赖已确认；原生数值/墙钟待测。

**来源。** [1](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py)

## S03 · 按真实读者区分固定 K/V 与动态条件状态

**作用位置与前提。** entry；Wan CA 的文字 K/V 不读取视频；H3 第一次 joint attention 后的条件状态已经读取目标音画。

**具体后果。** 直接缓存 H3 深层条件会漏掉当前媒体写入的消息；只压低维状态而仍计算全部非线性也未必省算。

**恢复过程。** 以完整条件状态为教师，构造能接收媒体又影响音画的低维基；用 DEIM 式 U(PᵀU)†PᵀF 只观测选定条件 query 的更新，再恢复原条件行。全部原位置 K/V 继续提供媒体读取；P 选择整行观测且 PᵀU 满列秩，控制条件数并测真实后缀响应。

**数学结构。** 输入—输出降阶与离散经验插值；这是待实现的 H3 迁移，稀疏观测必须在原算子中可单独求值。

**实际成本。** 只压条件行可能覆盖较小算量；若同时避免这些行的 Q/O/FFN，收益取决于条件长度和 kernel。

**证据范围。** 生命周期分界为源码事实；动态消息低维是待测假说。

**来源。** [1](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/model.py)；[2](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py)

## S04 · 按唯一时间类计算调制

**作用位置与前提。** entry；相同时间类共享时间网络结果。H3每层AdaLN线性层2688→96768，50层约13.0B权重，只读取少量不同时间。

**具体后果。** 同一步逐 token 重复求控制向量，会以小 batch 反复读取大调制权重。

**恢复过程。** 枚举 schedule 中实际时间—模态配对，保留原 FP32 SiLU→线性 dtype 顺序，批量生成每层六组向量；用原索引 gather 回 token，不修改时间定义。

**数学结构。** 等价类商与公共子表达式消除：相同控制输入只求一次。

**实际成本。** H3需比较少批量控制权重读取与预计算表容量，保留FP32 SiLU→BF16线性顺序；Wan unique-time优化已见固定LightX2V，不重复计收益。

**证据范围。** 源码级等价机会；历史 R03 已记录。

**来源。** [1](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/model.py)；[2](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py)

## S05 · 在入口紧凑坐标上折叠投影

**作用位置与前提。** entry；入口每个 patch 的源维数远小于残差宽度；线性 patch 投影后，norm 的标量统计可在紧凑坐标计算。

**具体后果。** 入口源维数较小，却先展开到残差宽度再做 norm 与 QKV，会重复执行可在源坐标完成的线性运算；直接在源坐标做普通 norm 又会改变原统计。

**恢复过程。** 令入口 h=Az+b。把原 RMSNorm 的平方范数写成 z 的二次型；LayerNorm 沿 h 的 D 维输出特征轴中心化，即使用 C A 与 C b，其中 C=I−11ᵀ/D，再计算同样的二次型及原均值。原 epsilon、逐通道参数与当前调制全部保留，将下游线性投影折叠到 A、b 上，以原 norm 分母恢复 Q/K/V。每个原 token 仍使用原位置；残差在需要时按 Az+b 展开。

**数学结构。** 仿射子空间上的部分求值、二次型统计与线性算子复合；紧凑表示保持原 norm 的度量。

**实际成本。** 原 R10 首层 QKV 主 MAC 局部减量大，但全 Wan 主干覆盖约 0.3%；不作为整体主线。

**证据范围。** Wan 已有 FP64 合成代数验证；H3 是有条件推广。

**来源。** [1](https://github.com/Qesire/FFNDS/blob/76edab7ed88e6a39c06799851443acd8c1e5dbbe/research/learning_tree/03_INFORMATION_DEPENDENCY.md)

## S06 · 保持逻辑位置地改变执行布局

**作用位置与前提。** entry；4³、每声道 64、文本 64 是候选分块；原编码、位置和角色由模型定义。

**具体后果。** 重排后重新编号会改变相对旋转；把新增硬件 padding 当真 token 会改变分母。

**恢复过程。** 建立 perm、inverse_perm 与原 token metadata 的同一索引表，Q/K/V、mask 和时间调制一起 gather；新增槽位 mask 后执行，inverse scatter 回原输出。按共享 kernel tile 打包逻辑块。

**数学结构。** 排列等变性与共轭 mask；原位置是数据，物理地址是实现。

**实际成本。** 计入 gather/scatter、额外 padding、访存和通信；理论非零块数量不等于已执行 tile。

**证据范围。** 置换等变为代数事实；既有合成边界例已验证。

**来源。** [1](https://github.com/Qesire/FFNDS/blob/76edab7ed88e6a39c06799851443acd8c1e5dbbe/research/learning_tree/05F_H3_NATIVE_GEOMETRY_AND_LAYOUT.md)

## S07 · 让路由摘要识别 RoPE 相位分散

**作用位置与前提。** attention；旋转后均值会因块内相位相消变小；均值 logit 也不能确定 exp-sum 或最终写回。

**具体后果。** 相位相消后的均值可以正确地为零，但 exp(logit) 仍有很大的质量，普通池化会漏选该块。

**恢复过程。** 先保留实际旋转后的 Q/K。在内容原型内可保存位置谐波与 value 加权谐波，经 Bessel 系数恢复 Z/U；更一般时使用 query 锚点的联合矩或正权原 token 求积。恢复式和实测小例见第九讲。

**数学结构。** 群表示、标记经验测度、傅里叶—Bessel 展开与正权求积。

**实际成本。** 摘要阶数、采样行数和候选数计入 router 成本；路由若依赖完整 QKV，不能追溯省掉投影。

**证据范围。** 池化反例已成立；新摘要的收益未测。

**来源。** [1](https://github.com/Qesire/FFNDS/blob/76edab7ed88e6a39c06799851443acd8c1e5dbbe/research/learning_tree/05G_H3_EXECUTION_MECHANISM_REVIEW.md)

## S08 · 在共同分母中保留遗漏区域贡献

**作用位置与前提。** attention；保留跨模态 logits 仍会因删除 VV 改变跨模态概率份额；输出为 sum(U_m)/sum(Z_m)。

**具体后果。** 把每个模态各自归一化再求和，会把来源质量错误地变成近似等权；删视频也会改变音频权重。

**恢复过程。** 所有精确块和近似尾块都返回未归一化 Z、U 以及统一的 log-scale，执行一次 sum(U)/sum(Z)。局部展开中的 exp(xᵀb) 必须随块传出；用在线 log-sum-exp 归并。

**数学结构。** 可加的分母/分子统计与结合归约；输出比值不具有同一可加性。

**实际成本。** 当前代表 query 或尾部 K/V 统计必须计入；与 kernel online softmax 融合。

**证据范围。** 已有多个直接文献近邻，单独提出分母恢复不足以构成新机制。

**来源。** [1](https://arxiv.org/html/2612.16349v1)

## S09 · 保持跨层音画通信的响应

**作用位置与前提。** attention；音频可直接改变视频，也可先改变条件行，再由后一层传给视频；局部边权无法完整描述这些路径。

**具体后果。** 匹配未扰动输出仍可能改变声音扰动对画面的作用，或漏掉经条件状态传递的路径。

**恢复过程。** 为视频、音频、条件 query 各选原生锚点；在正权求积特征中同时加入 Z/U、选定 query 方向导数及可获得的模态扰动导数。先匹配局部通信响应，完整后缀的校准与读出单独验证。

**数学结构。** 有限观测的矩匹配与 Hermite 型响应插值；导数特征必须来自实际干预，不能用未来输出当在线输入。

**实际成本。** 局部probe需packed-query执行；后缀作用另由离线低秩响应基预测，计入存储/应用/刷新。其低秩性与有效性仍是未决环节。

**证据范围。** 结构支持的主研究假说；创新性和效果均待验证。

**来源。** [1](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py)

## S10 · 按原媒体时间约束细粒度支持

**作用位置与前提。** attention；H3 音频 40 Hz latent、视频压缩时间及左右声道位置各有原定义；相同 64 行块覆盖的媒体跨度不同。

**具体后果。** 按展平相邻分组可能跨声道接缝或切开瞬态事件，导致跨块查询的时间响应突变。

**恢复过程。** 按源定义的媒体时间给 query 锚点和代表 token 建索引。位置相位导数沿原位置生成器计算，音画事件响应另由实际内容的受控扰动测量。在公共锚点匹配这些明确的响应；支持切换时，在同一原 query 上用连续、非负、和为一的系数混合各近似的 Z/U，并在导数中计入混合系数的导数。

**数学结构。** 分片单位与带导数的连续插值；分别保存相位变化、内容变化与支持切换三种作用，连续性之外另测幅值和同步。

**实际成本。** halo、重叠块和强制配对增加执行域；去重后按真实 tile 数计费。

**证据范围。** 原时间映射为源码事实；最优连续性约束为假说。

**来源。** [1](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py)

## S11 · 在输出投影后的空间衡量注意力误差

**作用位置与前提。** write；H3 7168 维多头输出经 W_O 写回 5376 维；ker(W_O) 至少有 1792 维。

**具体后果。** 原 attention 输出范数会把投影核方向算成损伤，也可能低估被写回放大的方向。

**恢复过程。** 把实际块恢复误差 δU−oδZ 经当前 gate 与 W_O 投影后计分；对候选删块集合做固定预算交换，并以同一 joint normalizer 重新估计。ReSS 作为直接基线。

**数学结构。** 观测诱导半范数与商空间；保持的是实际写回，删块能否达到核方向要另测。

**实际成本。** 行空间投影本身不会消除每头 softmax；必须给出可执行廉价近似，且不物化巨大响应矩阵。

**证据范围。** 核维数为严格线性代数；ReSS已有W_O Gram与删块集合恢复，跨头抵消也有公开讨论。H3因果响应构造仍待验证。

**来源。** [1](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py)

## S12 · 把 FFN 增量接到后续通信

**作用位置与前提。** write；FFN 当层逐行写回，经下一层 K/V 可改变其他位置；H3 还可由此影响另一模态。H3 14336→5376 下投影具有非平凡核。

**具体后果。** FFN 的局部点误差与下一层注意力路由误差可能排序不同。

**恢复过程。** 沿真实邻层传播 δr：先通过下一层 norm 与 Q/K/V 的 JVP，再计算 δo=Σaδv+Σa(v−o)δlogit。用少量实际后缀探针校正读出；Wan 与 H3 分别记录跨位置和跨模态通路。

**数学结构。** 切线传播与混合 key–value 协方差；一阶模型的有效半径通过有限干预核验。

**实际成本。** 探针、恢复、缓存读写、W2 写回与 norm/gate 全部计入；沿已有可复现资产比较。

**证据范围。** Wan 已有历史成片基线；本轮 H3/通信目标尚未运行。

**来源。** [1](https://github.com/Qesire/FFNDS/blob/76edab7ed88e6a39c06799851443acd8c1e5dbbe/research/agent_protocol/CURRENT_CONTEXT_PACKET.md)

## S13 · 联合检查量化与稀疏的误差方向

**作用位置与前提。** write；量化可改变 Q/K 排名、门控及写回误差，稀疏也改变激活分布；两种误差一般相关。

**具体后果。** 量化后仍使用浮点评分，可能选错块；稀疏和量化误差还包含交叉项。

**恢复过程。** 路由读取实际量化/解码后的 Q/K/V，保留 δqᵀδk 项作联合对照；对同一块集合比较先量化、先筛块与联合评分，误差统一落在 δU−oδZ 和写回上。

**数学结构。** 双线性扰动展开及联合校准；误差交叉项保留为可观测对象。

**实际成本。** 保高精模块、低秩旁路、scale 读写、packing 和目标 GPU 算力均计入。

**证据范围。** 已有相关量化方法；H3 联合构造是候选。

**来源。** [1](https://arxiv.org/abs/2411.05007)

## S14 · 区分残差表示差异与可观察差异

**作用位置与前提。** write；Wan 标准 LN 残差栈对每行常量平移有精确不变结构；H3 的 RMSNorm 不具备同一个平移不变性。

**具体后果。** 只按激活能量选基，可能保留大而不可读的方向，删掉小但影响输出的方向。

**恢复过程。** 在明确的读出 H 下做加权低秩拟合或 Petrov–Galerkin 投影；用真实 JVP/VJP 近似可达、可观测子空间，记录基的存储和在线应用成本。

**数学结构。** 输入—输出平衡与观测度量；有限窗口的近似不直接给出整网稳定性。

**实际成本。** 显式完整 Jacobian 只用于小型理论例；真实模型用有限方向或 VJP/JVP。

**证据范围。** 已有合成数学例；真实方向谱与稳定范围待观测。

**来源。** [1](https://github.com/Qesire/FFNDS/blob/76edab7ed88e6a39c06799851443acd8c1e5dbbe/research/learning_tree/06C_FFN_INTERVENTIONS.md)

## S15 · 按输出目标剪去末层无读者计算

**作用位置与前提。** loop；固定transformer返回目标与参考速度，pipeline的scheduler只消费生成目标。末层条件输出无后续读者，但其K/V仍供目标读取。

**具体后果。** 省去末层条件 K/V 会改变目标读出；只省无读者 Query 则有精确边界。

**恢复过程。** 最后 joint block 保留全部原 K/V，仅算 pipeline 消费的目标 Q；后续逐行 FFN/head 只算目标。仅视频任务在最终去噪调用再跳过音频输出与解码。

**数学结构。** 行独立归一化与反向活跃性分析。

**实际成本。** 单末层覆盖有限，但可作为理解依赖边界的精确对照；目标行较少时更有价值。

**证据范围。** 依赖图直接推出；尚未做真实 H3 kernel/速度验证。

**来源。** [1](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py)

## S16 · 在联合采样状态中传播误差

**作用位置与前提。** loop；每次预测通过 scheduler 改变下一次 latent；多步 solver 还保留历史。H3 音画由同一旧成对状态预测，再各自更新。

**具体后果。** 恢复相同 latent 却丢失多步 solver history，会产生不同的下一状态。

**恢复过程。** 把音画 latent、实际 solver 历史及近似缓存合成状态 s；在共同初态上重放，再用真实 transition 的方向导数传播误差。快照同时恢复这些状态。

**数学结构。** 状态增广与变分方程；只有充分状态上的转移才可重放。

**实际成本。** 后缀复算只作校准和解释；在线预算使用可用代理，不能读取未来真值。

**证据范围。** 状态方程为机制重建；最终误差估计及预算效果待测。

**来源。** [1](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/schedulers/scheduling_minimax_h3.py)

## S17 · 按专家与 CFG 的真实分叉复用

**作用位置与前提。** loop；同一步 Wan 两个 CFG 分支在第 0 层首次 CA 前有相同视频路径；跨专家则参数改变。

**具体后果。** 把条件分叉后的激活或不同专家的结果复用，会混用不同函数。

**恢复过程。** Wan CFG 在第一次文字 CA 前共享入口与首层 SA，然后分别执行 CA/FFN；缓存键带专家、层和分支。H3 从首个 joint attention 按其自身依赖处理。

**数学结构。** 分叉前公共子图与函数身份。

**实际成本。** 首层 CA/FFN 与后续39层仍分别执行；只共享前缀的收益不能按半个模型计算。

**证据范围。** 源码结构等价；部署现有优化需 profile 去重。

**来源。** [1](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/image2video.py)

## S18 · 让缓存保存后续实际需要的状态

**作用位置与前提。** loop；跨步 latent 延续，隐藏状态按前向重建；完整大激活缓存常受带宽和容量限制。

**具体后果。** 只保存归一化输出会丢掉跨块合并所需质量；缓存失效可能使摘要对应旧 K/V。

**恢复过程。** 按消费者保存可加的 Z/U 特征或联合矩；固定特征映射下，token 改变可用减旧加新更新。参数、原位置、K/V 或锚点改变时刷新相应摘要；不把动态权重摘要当纯几何常量。

**数学结构。** 充分统计、增量维护与带版本的状态。

**实际成本。** 历史张量容量、读写流量、解码和重算成本共同决定收益。

**证据范围。** FFNDS 已有缓存基线；新状态表示为候选。

**来源。** [1](https://github.com/Qesire/FFNDS/blob/76edab7ed88e6a39c06799851443acd8c1e5dbbe/research/agent_protocol/CURRENT_CONTEXT_PACKET.md)

## S19 · 联合比较调用次数与每次计算预算

**作用位置与前提。** loop；减少 NFE、降低每步算量和改变 token 域影响不同误差；固定四步中每个调用代价占比高。

**具体后果。** 更少采样调用可能要求更精确的单次预测，独立最大化两种压缩会累积不同误差。

**恢复过程。** 把实际 solver、NFE、每层块预算及摘要刷新策略作为联合动作，固定终局任务评价建立成本—功能曲线；用成对执行区分减少调用与减少单次工作。

**数学结构。** 受成本约束的离散决策与闭环误差分配。

**实际成本。** 校准、冷启动、求解器、编码解码和写出边界统一。

**证据范围。** 已有强邻近方法；本研究需要 H3 双时间与通信约束才能形成具体差异。

**来源。** [1](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/schedulers/scheduling_minimax_h3.py)

## S20 · 把视频解码器纳入压缩与误差目标

**作用位置与前提。** decode；H3 终局还有 36 层 ViT decoder；Wan 为 causal CNN/空间注意力 VAE。最终 latent 误差经不同算子传播。

**具体后果。** 同样的 latent 误差经 decoder 后可能产生不同纹理或运动损伤；主干省算后解码占比会上升。

**恢复过程。** 用 decoder 的 JVP/VJP 构造局部读出权重，再为 latent/decoder 候选做加权逼近；独立按输出活跃性检查末层 register/辅助 token。可训练表示更换单列路线。

**数学结构。** 复合映射的拉回度量与终端依赖裁剪。

**实际成本。** 按真实 tile 调用次数累计36层工作；主干加速而 decoder 耗时不变时，解码占比升高。

**证据范围。** decoder 结构已核；具体压缩方式与质量待测。

**来源。** [1](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py)；[2](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/vae2_1.py)

## S21 · 沿左右声道解码检查同步损失

**作用位置与前提。** decode；H3 两声道在主干中联合交互，音频 VAE 用同一 mono decoder 分别解码；视频末端也独立解码。

**具体后果。** 合并左右声道或仅匹配音频能量，可能改变解码后的声像与音画时序。

**恢复过程。** 为原 L/R 及其对应媒体时间分别建摘要，联合保留声道差异响应；经实际音频 decoder 检查两声道、延迟和事件同步。latent 的和差方向只作为探针，关系由解码核验。

**数学结构。** 成对观测与原声道标记；读出定义来自实际 decoder。

**实际成本。** 音频解码与同步评估单列；按同一请求输出规格比较。

**证据范围。** 结构为源码事实；跨模态损伤应通过原生配对验证。

**来源。** [1](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3_audio.py)

## S22 · 训练模型适应受限通信图

**作用位置与前提。** loop；训练可改变 Q/K、V、W_O、FFN 和门控对信息的分工；仅训练 router 的自由度较小。

**具体后果。** 冻结模型只能在既有通信中近似；只优化局部重建损失可能改变任务响应。

**恢复过程。** 先冻结骨干拟合正权代表点/补偿；需要适配时用真实扰动对加入输出与响应蒸馏，训练 Q/K、V、W_O 或 FFN 使信息进入保留路径。仍保留原位置接口。

**数学结构。** 函数与方向响应的联合蒸馏、非负参数化；统计拟合、router 训练和骨干适配分别报告。

**实际成本。** 训练数据、教师调用、额外参数与推理修正成本分别报告。

**证据范围。** Frame Attention/FastH3 等已有训练先例；响应约束的额外价值待测。

**来源。** [1](https://arxiv.org/html/2612.16349v1)

## S23 · 用因果干预决定观测预算

**作用位置与前提。** decode；显著注意力图、低秩统计和大激活均未直接给出因果作用；下游补偿可能改变排序。

**具体后果。** 只比较随机输入的平均误差，可能看不到丢相位、错分母和响应消失的具体区别。

**恢复过程。** 先用均值相同而相位—内容相关不同的成对样本，再用相同输出而导数不同的对照。对候选记录 Z、U、输出和指定方向响应，优先测试会导致预测分离的样本。

**数学结构。** 可辨识性与构造性反例。

**实际成本。** 保持分层采样的最小充分记录，及时释放大激活；昂贵完整后缀只用于决定性样本。

**证据范围。** 解释性迁移的实验方法；H3 语义层功能仍待真实观察。

**来源。** [1](https://arxiv.org/abs/2606.15796)；[2](https://arxiv.org/abs/2609.23658)

## S24 · 按整片临界路径核算收益

**作用位置与前提。** decode；每个候选只覆盖部分计算，预计算、路由、重排、恢复和传输会消耗节省。

**具体后果。** 摘要、解码、packing 或回退可能吞掉稀疏计算节省。

**恢复过程。** 分别计量构建、每次查询、复用次数、精确 tile、尾恢复与搬运。先用 C_build/H+C_query<C_dense 写出盈亏条件，再以匹配硬件与质量的整片计时核验。

**数学结构。** 摊销分析、IO 模型与临界路径。

**实际成本。** T_total = 编码 + 各次主干/路由/重排/恢复 + sampler + 解码 + 搬运/写出。

**证据范围。** 性能方法论与已有系统工作；本轮没有新的 GPU 测速。

**来源。** [1](https://arxiv.org/html/2509.25401v1)

