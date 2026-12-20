# H3：从数据寿命与实际读出推导研究机会

> 更新：[Ref2VA生命周期与后缀](12_H3_REF2VA_STRUCTURE_EVIDENCE.md)。固定外部条件、时变调制、层内状态与跨调用复用分别处理；末层终端性不推出提前冻结。

日期：2026-12-15（北京时间）。对象为 MiniMax-H3-Base FL2VA；权重配置固定于 `199b7d0e1fd95e7b3eafa8c15eca692534142427`，Diffusers 执行路径固定于 `7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9`，Qwen3-VL 内部结构固定于 Transformers `v4.57.1`。本文提供源码复核、代数推导和小型独立数学例子的证据；未加载 H3 权重，未执行 H3 生成或 GPU 性能测试。

## 1. 先补正“固定条件”的含义

令请求编号为 $r$，采样调用编号为 $n$，DiT block 编号为 $l\in\{0,\ldots,49\}$；媒体时间记为 $\tau$，与噪声时间 $t$ 分开。$C_0$ 表示上下文投影与两层 refiner 后的固定入口，$R_0$ 表示固定参考潜变量的入口投影，$V_n,A_n$ 表示这一轮更新前的视频、音频目标潜变量。

一轮主干输入可以写成

$$
X_{n,0}=\operatorname{scatter}\bigl(C_0,R_0,P_V(V_n),P_A(A_n)\bigr).
$$

这里固定的是部分**内容**。主干另读每行的时间、模态和位置。`build_row_timesteps` 先令所有上下文行继承视频时间，再覆盖关键帧行与音频行。因此：

| 行的角色 | 入口内容在采样步间 | 主干用的时间 |
|---|---|---|
| 上下文（包括其中带 video tag 的图像行） | 固定 | 当前视频时间 $t^V_n$ |
| 关键帧/参考视觉 | 固定的轻微加噪潜变量 | $\max(t^V_n,0.999)$ |
| 生成视频 | 由视频 scheduler 更新 | $t^V_n$ |
| 生成音频 | 由音频 scheduler 更新 | $t^A_n$ |
| 参考音频，Ref2VA 扩展 | 固定 | 1.0 |

H3 的时间约定为 $t=1-\sigma$，$t=1$ 表示 clean。源码中参考音频输入说明有一处写成 `t=0`，真正交给主干的时间为 `1.0`；本文以调度构造与 scheduler 计算为准。默认关键帧时间通常恒为 0.999，但缓存键仍应按实际公式构造，不能把这个常见情况当作所有自定义 schedule 的规则。[S4][S5]

`num_inference_steps` 在该 scheduler 中表示包括末端零的 sigma 网格点数；模型调用通常为 $N-1$，浮点碰撞去重还可能减少数量。视频与音频分别采用 shift 12 和 3。该差别改变调用预算、误差传播权重，以及跨步缓存的有效间距。[S5]

## 2. 整条请求的生命周期

| 对象 | 何时产生 | 谁读取 | 有效区间与失效条件 | 可用的操作 |
|---|---|---|---|---|
| 图像预处理、Qwen 视觉特征 | 请求入口 | Qwen 语言栈及前三层 DeepStack 注入 | 同一照片、画幅、预处理、权重与位置定义 | 复用同条件请求的已验证编码；权重可在最后一次使用后卸载 |
| Qwen `hidden_states[50]` | 语言 block 49 后 | `context_embedder` | 提示词/图像/顺序/预处理/编码权重固定 | 在原来的 pre-final-norm 边界停止执行；只保留选定隐藏态 |
| 关键帧后验样本 | VAE encoder 后，独立 seed 42 | FP16 往返与潜变量归一化 | 同一输入与编码配置 | 复用干净条件编码，保持已有舍入定义 |
| 加噪关键帧 rows | 请求噪声初始化 | 每轮 DiT 视频入口 | 当前请求的噪声样本和布局固定 | 请求内复用；跨请求复用须保持噪声及 RNG 消费顺序 |
| $C_0$ | context projection + 2 refiner | 每一轮 block 0 | 条件、refiner 权重、LoRA scale、dtype/backend 固定 | 循环外计算一次；需要保存 $N_C\times5376$ 个数 |
| $R_0$ | 固定参考的入口投影 | 每轮 block 0 | 参考 latent、入口权重、dtype 固定 | 循环外投影，或用算力换缓存容量 |
| position IDs、RoPE cos/sin | 布局完成 | 所有主干 block、所有调用 | 提示词长度、画幅、片长、参考排列、原坐标固定 | 请求级缓存；物理重排仅改变地址，所有身份字段同行移动 |
| 完整时间计划 | `set_timesteps` | 每轮时间嵌入和逐行调制 | schedule、step count、shift 固定 | 预知全部合法 $(t,m)$；支持调制预计算 |
| 每层 AdaLN 六组参数 | 时间嵌入经该层独立投影 | 本层 norm1/norm2 和两个写回门 | 给定层、实际时间、模态、权重与精度 | 按真实使用的配对预计算/缓存；不展开成逐 token 的永久副本 |
| $X_{n,l}$、$Y_{n,l}$ | 每层残差写回 | 本层 FFN、下一层 Q/K/V | 当前请求、调用、层与干预状态 | 正常推理可滚动释放；因果重放只保存选定切口及其外部状态 |
| Q/K/V | 本层 norm + AdaLN + 投影；Q/K 再 head RMSNorm、RoPE | 同层联合 attention | 层入口、调制、坐标、权重均匹配 | 可按块流式消费；第 0 层部分参考可有较长寿命，后续条件 KV 依赖目标状态 |
| softmax 的局部 $(Z,U)$ | key 分区扫描 | 跨模态联合归约 | 同一个 query、同一层状态、同一 logits 约定 | 分区并行可精确组合；独立归一化再相加改变函数 |
| SwiGLU 中间通道 | FFN 上投影与激活 | 下投影 | 仅本行、本层 | 流式/融合/量化；误差应经过门控下投影后衡量 |
| 两路速度预测 | block 49 与最终 norm/heads | 各自 scheduler | 同一对旧状态 $(V_n,A_n)$ | 只计算会被 scheduler 消费的目标行；参考/上下文速度无后续读者 |
| $V_{n+1},A_{n+1}$ | 两路 scheduler 写回 | 下一轮联合前向，或最终 decoder | 修改任一分量会改变后续联合计算 | 同步状态是下轮充分输入；训练之外不可假定另一模态已经失去作用 |
| 最终视频 latent | 最后一次视频写回 | unpatchify、反归一化、36 层 ViT decoder | 固定解码配置与 tile/chunk 划分 | 单独评估 DiT latent 误差与 decoder 放大；最终视频任务可删末次音频更新和 audio decoder |
| decoder register/zero tokens | 每个视频 decoder 子问题入口 | 36 层 attention | 每个 tile/chunk 内随层演化 | 末层仅需其 K/V，末层 query/FFN/readout 可依赖裁剪；前面层仍是有效中间状态 |
| 音频左右潜序列 | 音频 unpatchify | 两个 batch 样本的共享 mono decoder | 声道身份、时间顺序和输入值固定 | 左右 codec 可独立调度；主干内的两声道仍耦合 |

这张表把三种复用分开：源数据不变，经过时间调制后的值不一定不变；当前层内容不变，后面的条件行仍会读取变化的目标；没有最终输出的行，仍可能是后续层的重要 K/V 来源。[S1–S7]

## 3. 可严格推导的五个执行改写

### 3.1 在选定的 Qwen 隐藏态处停止

Qwen 的后 14 个语言 block 与最后 norm 都不在 `hidden_states[50]` 的前向依赖内。执行器应保留模型原始 64 层定义，在 block 49 的原输出边界返回所选隐藏态；仅将配置改为 50 层会把 final norm 提前，得到不同条件。当前读取 `output_hidden_states=True` 还可能保留许多不被使用的状态；只收集目标状态可同时减少存储。14/64=21.875% 只是语言 block 次数的比例，并非整条生成请求加速比例。[S2][S3]

### 3.2 把 refiner 与固定几何移出采样循环

若 $C_0=\operatorname{Refiner}(P_C(E))$ 的全部父节点在请求内固定，它可在循环外计算一次。RoPE 表也只依赖原 position IDs。固定参考入口投影具有相同性质。这些操作没有假定后续条件状态 $C_{n,l}$ 固定。[S1]

缓存存在容量成本。例如 BF16 的 $C_0$ 每行需要 10,752 字节；将 96 维 FP32 参考 latent 替换为缓存的 5,376 维 BF16 hidden row，会把该缓存的每行字节数扩大 28 倍。缓存是否有收益应计入复用次数、设备带宽和 offload 压力。

### 3.3 预计算 H3 的调制控制路径

每个 block 的 AdaLN linear 为 $2688\rightarrow96768$，权重数为 260,112,384；50 层合计 13,005,619,200 个权重。它们读取的只是少量不同时间。整个时间计划在循环前已知，因此可按实际使用的 $(t,m)$ 批处理这条控制路径，或分阶段保存结果。每层每个有效 $(t,m)$ 的六组 BF16 向量需 $6\times5376\times2=64,512$ 字节；50 层合计 3,225,600 字节。若每步新增视频/文本/音频三个配对，缓存量约为每步 9.68 MB（十进制），另加固定参考配对。[S1][S4]

这个结构给出两条有区别的方向：完整缓存属于执行调度改写；对已知时间曲线建立低秩基底属于近似。设 $T$ 为所有合法时间嵌入经 FP32 SiLU 后的矩阵，调制表为 $G_l=T W_l^\top+b_l$。用 $T\approx BC$ 可得到 $G_l\approx B(CW_l^\top)+b_l$；是否存在远小于时间点数的秩，需计算实际表或受控样本，不能从“时间只有一维”直接推出。

FP32 SiLU 后再转 BF16 的位置属于当前数值定义。跨层共享一次错误舍入，会使 50 层收到相关偏差。批量 GEMM 与逐时刻计算的实数代数相同，有限精度结果需要独立验收。

### 3.4 最后一层只更新会被读取的 query 行

设 $I$ 为当前调用最终需要的目标行，$X$ 为第 49 层的完整入口。保留全体来源的 $K,V$，只计算 $I$ 的 $Q$：

$$
O_I=\operatorname{softmax}(Q_IK^\top/\sqrt{d})V.
$$

随后只在 $I$ 上做注意力写回、norm2、FFN、最终 norm 与对应输出头。联合 attention 的 softmax 是逐 query 归一化，省去其他 query 不会改变 $O_I$ 的分母。行内 norm、AdaLN、FFN 和 heads 都不把被删 query 的输出传回 $I$，所以这一变换在实数算子层面严格等价。[S1][S6]

若音画都要生成，$I=V_g\cup A_g$，不能删目标音频 query。上下文与参考行的最后一层 K/V 仍保留。更早一层的条件输出还会生成这些 K/V，不能把相同裁剪往前机械延伸。最后输出头也有

$$
P_I(HW+b)=(P_IH)W+b_I,
$$

因此可先 gather，再投影。与之配套的时间索引、模态输出顺序必须一致。当前公开 transformer API 返回参考速度，固定 pipeline 随后丢弃；优化应明确目标为该 pipeline 的最终结果，或增加内部目标行接口，而非悄悄改变通用 API 返回语义。

视频 decoder 的五个追加 token 在最终层也有同样的边界：该层 K/V 供真实潜体素读取，query、FFN 和最终像素投影没有输出读者。[S7]

### 3.5 按所请求输出裁剪最后一次回路

若任务明确只要求视频，最后一次联合前向仍需旧音频状态的 K/V；视频速度得到后，末次音频 scheduler、音频输出头及 audio decoder 不再能影响视频。可在末次前向把目标集合缩为 $V_g$，并省去该调用之后的音频写回与解码。若音画均被请求，这条裁剪不适用。提前一轮停止音频更新，则会改变下一次视频查询读到的音频，不属于该等价式。[S1][S6][S8]

## 4. 从 H3 的宽度构造更合适的误差对象

H3 的多头 attention 拼接结果 $o_i\in\mathbb R^{7168}$ 经 $W_O\in\mathbb R^{5376\times7168}$ 写回残差。固定门控 $g_i$ 时，真正写入的是

$$
w_i=\operatorname{Diag}(g_i)W_Oo_i.
$$

由秩-零度定理，$\dim\ker W_O\ge7168-5376=1792$。因此 $\delta o_i\in\ker W_O$ 时，这个层边界上的写回误差严格为零。SwiGLU 的 14,336 维乘积经下投影回 5,376 维，至少有 8,960 维线性核。门控中的零值还可增加有效核；接近零只产生近似抑制。[S1]

这给压缩目标一个具体改变：先优化 $\|\operatorname{Diag}(g_i)W_O\delta o_i\|$，再沿后续因果读出度量，而非把全部头的 attention 输出距离当作最终目标。允许不同头出现补偿误差，也允许某些中间通道变化很大而写回不变。若把后续目标读出的 Jacobian 写成 $J_i$，局部二次误差为

$$
\delta o_i^\top W_O^\top\operatorname{Diag}(g_i)J_i^\top M J_i\operatorname{Diag}(g_i)W_O\delta o_i.
$$

这里只是一个可利用的自由度。先完整计算 $o_i$ 再投到行空间，不会节省原 attention 成本；各头有不同 softmax，不能把头的 value 任意合并成一个较小 attention。需要构造确实便宜的近似、稀疏残差恢复或可训练表示，并与同成本的现有输出感知方法比较。对 FFNDS，这一边界也能把 FFN 通道误差与后续联合 Q/K/V 的变化接起来。

RMSNorm 本身还提供近似径向抑制。写 $N(x)=\Gamma x/s$，$s=\sqrt{\|x\|^2/D+\epsilon}$，则

$$
DN(x)=\frac{\Gamma}{s}\left(I-\frac{xx^\top}{Ds^2}\right),\qquad DN(x)x=\frac{\epsilon\Gamma x}{s^3}.
$$

当 $\epsilon$ 很小时，径向方向局部较弱；残差旁路仍会传递原来的变化。H3 的 RMSNorm 不具有 Wan LayerNorm 对逐行常数平移的同一不变性。写回核、近似归一化核和后续功能核应分别测量。

## 5. 动态条件行是一条跨层状态通道

在每轮第 0 层，条件入口可以复用；进入联合主干后，条件行与视频、音频一起更新。将目标状态合成 $u_l$，条件/参考中间状态记为 $c_l$，沿同一真实轨迹线性化：

$$
\begin{bmatrix}\delta u_{l+1}\\\delta c_{l+1}\end{bmatrix}
=
\begin{bmatrix}A_l&B_l\\C_l&D_l\end{bmatrix}
\begin{bmatrix}\delta u_l\\\delta c_l\end{bmatrix}.
$$

消去 $\delta c_l$ 后，目标更新含有过去多个层的作用：

$$
\delta u_{l+1}=A_l\delta u_l+B_l\Phi_D(l,0)\delta c_0
+\sum_{j<l} B_l\Phi_D(l,j+1)C_j\delta u_j,
\quad
\Phi_D(l,j)=D_{l-1}\cdots D_j.
$$

这是一条沿**深度**的记忆核，和媒体时间、去噪步记忆不同。它解释了为什么删去某一层 VV 边后，受保护的条件行可能在后一层把变化继续传给别的模态；也给出不同于单层 Top-p 的候选：用少量能保持输入激励与未来可观测作用的动态状态，替代一部分昂贵跨层中转或高频刷新。

候选成立需要低维响应结构。应先比较相同维数的普通状态 PCA、当前层输出拟合、有限深度输入—输出响应保留，观察它们在不同条件扰动下的未来作用。若高频短事件需要的独立响应方向随层快速增长，低阶状态近似就会失效。这里没有把低秩当作已观察到的 H3 性质，也没有把新建中转器当作原单层 attention 的等价实现。

## 6. 两个噪声时钟要求保留配对状态

当前实现用同一个旧配对状态 $(V_n,A_n)$ 得到两份速度，再分别更新。理想实数 Euler 形式为

$$
V_{n+1}=V_n+\Delta t^V_n f_V(V_n,A_n),\qquad
A_{n+1}=A_n+\Delta t^A_n f_A(V_n,A_n).
$$

源码为保持参考数值，分别从 timestep 和 sigma grid 取系数，计算 FP32 的 $x_0$ blend；实现改写应按源码验收，不能直接把两者的浮点往返当作绝对相同。[S5][S6]

若先更新音频，再用新音频算本轮视频，便改变了读取的时间切片。若缓存声音若干步，则视频误差的局部驱动含 $\Delta t^V_n\,\partial f_V/\partial A\,\delta A$。这说明“音频 token 较少”不足以决定刷新频率。可探索不同步长的多速率求解，但需同步点、旧状态读取规则与跨模态误差控制；终点误差需要包含之后所有联合调用。

## 7. decoder 决定哪些 latent 误差最终可见

视频 decoder 对每个 tile/chunk 中的潜体素运行 36 层非因果 ViT，之后再拼接、混合与裁尾。一行 latent 的扰动可以影响所在解码子问题的其他行。附近位置在不同 tile 中还可能拥有不同的归一化坐标和不同邻居，所以“重叠 latent 相同”不足以保证深层 decoder 状态可以复用。[S7]

可沿实际 decoder 构造读出误差：$\|J_{D_V}\delta z_V\|$、短事件/运动读出，以及音频的起音、左右差分。这样能区分 DiT 误差小但被 decoder 放大的方向，与 latent 距离较大而成片变化较小的方向。局部 Jacobian 只描述其测量邻域；完整成片和人审继续作为验收。

音频 decoder 把左右声道作为共享单声道网络的两个 batch 项，解码期间不跨声道读取。这允许独立调度或批处理的等价改写，也让左右误差差分成为有价值的指标。其卷积、转置卷积及抗混叠滤波具有有限支撑，但准确的分块 halo 需把所有层的支撑逆推，不能把一个 40 Hz latent 行当作只影响独立的 800 个波形点。[S8][S9]

## 8. 研究机会与最有区分力的下一步

| ID | 作用点与机会 | 已知依据 | 首个能改变判断的检验 |
|---|---|---|---|
| H3-C01 | Qwen 选定隐藏态处终止，减少无用状态驻留 | 明确的前向依赖 | 原 64 层读取与 pre-final-norm 截断端口逐值比较；分别计条件编码和整请求耗时 |
| H3-C02 | 缓存 context refiner、原 RoPE 表与固定参考投影 | 请求内父节点不变 | 同请求每步值一致；把 expanded hidden 缓存字节与重复投影耗时同时计入 |
| H3-C03 | 分清第 0 层参考 KV 的真静态部分与时间相关部分 | 条件内容固定，主干调制仍读时间 | 原始时间计划下逐对象 hash；上下文旧 KV 作为明确负例 |
| H3-C04 | 已知 schedule 的调制投影批处理、有效配对裁剪及低秩时间表 | 每层 260M 控制权重，输入时刻可提前确定 | 分别比较精确缓存、低秩近似、现有重算；记录缓存/权重流量与整步时间 |
| H3-C05 | 最后主干 block 按最终读出做 query/FFN/head 裁剪 | 逐 query softmax 与行内后处理 | 保留全部 K/V 的实现应一致；删除条件 K/V 应产生可检测偏差 |
| H3-C06 | 按请求输出裁剪最后回路，decoder 追加行的末层裁剪 | 输出读者和剩余调用明确 | 两模态任务与仅视频任务分开验证；提前一轮停止声音作为负例 |
| H3-C07 | 在 attention/FFN 写回商空间分配近似误差 | $W_O$ 与 FFN 下投影具有确定的非平凡核 | 同预算比较 raw-output 与 gated-writeback 目标；测跨头补偿是否可由便宜方法实现 |
| H3-C08 | 保留动态条件的跨层输入—输出响应，探索低阶状态 | 因果块 Jacobian 的消元式 | 比较普通 PCA 与响应基底；测短事件扰动下响应秩和有限深度误差 |
| H3-C09 | 以真实双时钟耦合指导跨步刷新或多速率采样 | 旧配对状态、不同时间步长 | 固定总成本比较同步缓存与受控异步；记录 $\partial f_V/\partial A$、反向响应及最终同步 |
| H3-C10 | 以剩余层数与因果到达时刻选择通信预算 | 同层新状态不能立刻被另一 query 再读取 | 在层 20 的音频 FFN 干预，核对视频 QKV21、输出21、QKV22 的首次变化 |
| H3-C11 | decoder 感知的误差分配及有限分块复用 | 非因果 ViT 与 tile/chunk 混合 | 同一个最终 latent 上分离 DiT 误差与 decoder 误差；测试相邻 tile 深层状态差异 |
| H3-C12 | 音频 codec 分声道与有限 halo 的执行调度 | mono decoder 共享权重、有限核支撑 | 完整解码对照准确 halo 的分块解码；关注声道差分与边界波形 |
| H3-C13 | 对混合精度、控制分支与短寿命激活分别制定压缩策略 | FP32 输入/时间路径、BF16 主干与 FP32 heads 的真实 cast 边界 | 只改变一个 cast/scale 边界并追踪成对后续误差；量化相关偏差不能当作独立噪声 |
| H3-C14 | 以充分切口状态构造因果重放，减少观测本身开销 | 明确的确定性状态与生命周期 | 从 $(V_n,A_n,X_{n,l},\text{schedule/layout})$ 切口重放当前后缀及以后调用，比较完整基线 |

C01–C06 是可先建立的执行与测量基线。C07–C10 是更接近机制研究的方向，当前属于待验证候选。C11–C14 把质量读出、实现成本与实验资产接到全结构上。文献清查应分别寻找其实际作用位点和最邻近机制；常见缓存、编译裁剪、低秩、输出感知误差或多速率求解本身不构成新颖性。H3 特定依赖、可执行构造和真实质量—成本证据决定后续贡献范围。

## 9. 原始来源与读取定位

- **S1**：[H3 Transformer](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py)：100–152 调制、167–210 QKV 与读出、260–374 refiner 与 block、535–704 配置/入口/输出。
- **S2**：[H3 条件编码端口](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/encoders.py)：30–99 Qwen 读出与截断限制，102–139 视觉条件数值流程。
- **S3**：[Qwen3-VL 模型](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py)：817–874 语言层顺序、DeepStack 注入与最终 norm。
- **S4**：[H3 循环前准备](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py)：959–986 固定加噪条件，1200–1273 实际逐行时间计划。
- **S5**：[H3 scheduler](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/schedulers/scheduling_minimax_h3.py)：全文；重点为时间方向、网格末端/NFE、`scale_noise`、从 timestep 与 sigma grid 分别构造的 Euler blend。
- **S6**：[H3 denoise](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/denoise.py)：111–133 共同旧状态预测，223–241 仅生成行的两路写回。
- **S7**：[H3 视频 VAE](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py)：369–502 ViT decoder 与追加 token，804–853 时间解码与混合。
- **S8**：[H3 decoder 管线](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/decoders.py)：104–126 潜变量还原与左右声道 batch 语义。
- **S9**：[H3 音频 VAE](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3_audio.py)：389–486 BigVGAN 的七级上采样与并行 AMP。
- **S10**：[H3 模块常数](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/modular_pipeline.py)：260–300 条件层索引、seed 42、关键帧 0.999。
- **S11**：[官方 H3 FL2VA 主干配置](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/transformer/config.json)。

结构化字段见[完整条目](assets/research_spectrum/h3-causal-opportunities.json)；小型 Float64 验证只覆盖本文注明的代数关系，不代表真实 H3 张量或端到端质量。

## 10. 本轮执行的独立数学核验

`assets/research_spectrum/h3_causal_oracle.py` 使用 7 个 token、6 维残差、2 个 4 维 head 的独立 NumPy Float64 算式；完整计算用张量收缩，选择性末层计算用逐 query、逐 head 的显式归约。结果写入 `assets/research_spectrum/causal-oracle-results.json`。

| 检验 | 本轮结果 |
|---|---|
| 末层只计算目标 query，保留全部 K/V | 最大绝对误差 $3.55\times10^{-15}$ |
| 先选择行再做对应输出头 | 最大绝对误差 $1.78\times10^{-15}$ |
| 范数为 1 的 attention 输出核方向 | 门控写回误差范数 $1.62\times10^{-16}$ |
| 范数为 1 的 FFN 下投影核方向 | 写回误差范数 $2.27\times10^{-16}$ |
| 跨层动态条件消元式 | 最大绝对误差 $2.22\times10^{-16}$ |
| 只计算所需时间—模态输出组 | 最大绝对误差 $4.44\times10^{-16}$ |
| 只改音频入口后，当前层视频 Q/K/V | 误差为 0；同层视频写回与下一层视频 Q 确实改变 |
| 删除条件 K/V 的负例 | 最大绝对误差 14.567，证明 query 裁剪不能代替来源裁剪 |
| 固定内容但改变调制的负例 | K 的最大变化 0.866，验证静态内容不充分 |
| 先更新音频再评估视频的负例 | 视频更新差异 0.0344，验证旧配对读取的作用 |

这些数值用于检查推导及负例的区分力。张量尺度、参数与样本均为合成构造，不能解读为 H3 的真实误差大小、近似质量或加速收益。
