# 04 · 改一个视频位置，其他位置为什么也会变？

[上一讲 · 归一化与时间调制](03_INFORMATION_DEPENDENCY.md) · [复算脚本](check_self_attention.py) · [SeetheTruth 交互讲义](https://github.com/Qesire/SeetheTruth/blob/feat/research-portal-paper-detail/portal/src/notes/wan-self-attention.mdx)

取一次去噪调用，固定专家、层、时间调制、网格和权重。只修改一个位置 $j$ 的首层残差，观察另一个位置 $i$。在进入自注意力之前，LayerNorm、AdaLN 和线性投影都逐行执行。$i$ 的输入一直保持原值。等到自注意力读出，$i$ 却可能变化。下面定位变化从哪一对位置开始，如何沿通道写回。

## G13 → G14 · 第一次跨位置读取发生在哪里？

采用列向量。视频位置 $i=(f_i,h_i,w_i)$ 展平为 $(f_iH+h_i)W+w_i$。$f$ 是潜视频时间，去噪步 $k$ 固定。忽略批次与填充，当前 A14B 示例有 $N=21\times29\times52=31668$ 行，[宽度 $C=5120$，40 个头](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/configs/wan_i2v_A14B.py#L21-L29)，每头 $D=128$。

令 $u_i=(1+s)\odot\mathrm{LN}_1(r_i)+b_t$。分别做带偏置的投影 $z_i^L=W_Lu_i+b_L$，其中 $L\in\{Q,K,V\}$。对 Q、K 各自使用独立的可学习通道权重，做全宽 RMSNorm。记 $P_a$ 取出头 $a$ 的 128 个通道。

$$
q_{ia}=P_a\frac{\gamma_Q\odot z_i^Q}
{\sqrt{\|z_i^Q\|_2^2/C+\varepsilon}},\qquad
k_{ia}=P_a\frac{\gamma_K\odot z_i^K}
{\sqrt{\|z_i^K\|_2^2/C+\varepsilon}},\qquad
v_{ia}=P_a z_i^V.
$$

这里 $\varepsilon=10^{-6}$。Q 的分母读同一位置全部头的 Q 通道，K 也有自己的分母。改变别的头的一个 Q 通道可能改变当前头的尺度。V 直接拆头。与上一讲的 LayerNorm 比较，此处保留均值，权重乘在归一化结果上。[官方投影与拆头顺序](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/model.py#L119-L155) · [固定 LightX2V 执行顺序](https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/networks/wan/infer/transformer_infer.py#L217-L306)

## 三维旋转把相对位移送进分数

每个头分为 64 对相邻实通道。源码分别为时间、高度、宽度建立频率表，三段各占 22、21、21 对。设某轴有 $m$ 对，该轴内的编号 $b=0,\dots,m-1$，坐标为 $p$，则旋转角为 $p\,10000^{-b/m}$。拼接后的全局对号 0、22、43 均是各轴的第一对，移动一格时都转 1 弧度。[建表](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/model.py#L399-L405) · [网格索引与旋转](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/model.py#L27-L66) · [LightX2V 对应表](https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/networks/wan/infer/pre_infer.py#L33-L69)

以下固定一个头。每个位置的旋转矩阵由这些二维旋转沿对角线拼成。取 $\tilde q_i=R_iq_i,\ \tilde k_j=R_jk_j$。V 保留原坐标。于是

$$
s_{ij}=\frac{\tilde q_i^\top\tilde k_j}{\sqrt D}
=\frac{q_i^\top R_i^\top R_j k_j}{\sqrt D}.
$$

每对的 $R_i^\top R_j$ 仅由相应轴坐标差决定。固定 Q 和 K 的内容，同时等量平移两点，点积保持不变。真实视频平移还可能改变内容和边界。首次跨位置收缩发生在这个点积，输出再沿可见键集合归约。这里采用双向全注意力。

$$
p_{ij}=\frac{\exp s_{ij}}{\sum_l\exp s_{il}},\qquad
o_i=\sum_j p_{ij}v_j .
$$

每个头的 $p$ 在概念上有 $N^2=1,002,862,224$ 项。在线分块归约可以只维护运行最大值、指数和与加权分子。图中的完整小矩阵用于核对读写关系，实际 GPU 融合内核可以在片上分块消费这些分数。[RoFormer](https://arxiv.org/abs/2104.09864) · [FlashAttention](https://arxiv.org/abs/2205.14135)

## 单点干预 · 为什么七个分数不动，八个权重却都可能变化？

用撇号记干预后。对 $i\ne j$，查询 $\tilde q_i$ 保持原值，行 $i$ 的分数只有第 $j$ 项能变。设 $\delta=s'_{ij}-s_{ij}$，将新分母除以旧分母得到

$$
Z=1+p_{ij}(\exp\delta-1),\qquad
p'_{ij}=p_{ij}\exp(\delta)/Z,\qquad
p'_{il}=p_{il}/Z\quad(l\ne j).
$$

所以其他位置的权重都按同一比例缩放，彼此之比保留。观察被改位置自身时，查询也发生变化，此时要逐项重算分数。另一个对照是对 $r_j$ 的所有通道加同一常数，首层 LayerNorm 在实数下消去这个偏移，自注意力分支保持原输出，残差旁路仍把偏移带到 $j$。

对任意两次同网格调用，精确差分为

$$
\Delta o_i=
\underbrace{\sum_l(p'_{il}-p_{il})v_l}_{\text{旧内容按新权重重分配}}
+\underbrace{\sum_l p'_{il}(v'_l-v_l)}_{\text{按新权重读内容变化}}.
$$

这个分解先换权重再换值，交互项归入第二项。两项可同向也可抵消。对于上面的单点干预，第二项只剩 $p'_{ij}\Delta v_j$。若其他位置的值全部相同且与 $v_j$ 相同，第一项严格为零，权重变化很大也可以没有读出变化。跨步同时改变 Q 与 K 时，还应保留 $\Delta\tilde q_i^\top\Delta\tilde k_j/\sqrt D$。

## G15 · 读出怎样写回视频残差？

拼接各头 $o_i$，令 $y_i=W_O\,\mathrm{concat}_a(o_{ia})+b_O$，写回 $r_i^+=r_i+g\odot y_i$。固定门控和权重时

$$
\Delta r_i^+=\Delta r_i+g\odot W_O\,\mathrm{concat}_a(\Delta o_{ia}).
$$

投影会混合各头与通道。某个头的读出变化要到投影和门控之后才能判断其对残差的实际作用。跨时间步还要纳入 $\Delta g\odot y_i$，此时另一项用新门控 $g'$。[官方 Block](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/model.py#L237-L255) · [LightX2V 在交叉注意力开头完成写回](https://github.com/ModelTC/LightX2V/blob/ed146db64d0b6130c669285fc1aa0b280a6a4823/lightx2v/models/networks/wan/infer/transformer_infer.py#L307-L328)

## 从这里能推导哪些研究机会？

### R10 → R04 · 紧凑坐标可以穿过 Q/K 归一化

接[第三讲](03_INFORMATION_DEPENDENCY.md)的 $r_i=B\xi_i$。固定专家与同一时间类，令 $d_i=\sqrt{\xi_i^\top G\xi_i+\varepsilon}$，$\eta_i=[\xi_i/d_i;1]$。把投影常数列并入矩阵，得 $z_i^L=M_L\eta_i$。定义 $G_L=M_L^\top M_L/C$。全宽 Q/K 分母可用 $\sqrt{\eta_i^\top G_L\eta_i+\varepsilon}$ 求出，通道权重并入分子。单首帧下 $\eta$ 最多用 131 个坐标。这个结论依赖真实投影偏置和固定调制类。

到每头时 $D=128<131$，逐头直接换用 131 维点积甚至会增加宽度。位置相关旋转也使共享输出子空间的假设需要重新验证。即便分数矩阵秩低，逐行 Softmax 也能产生满秩权重。例如 $S_{ij}=ij$，$i,j\in\{0,1,2\}$ 时 $S$ 秩一，逐元取指数后成为三列不同底数的 Vandermonde 矩阵，行归一化保留秩三。下一项判据是能否减少实际执行的交互或共享多个头的计算。

### R05 / R06 · 合并位置时应该保留什么？

一组键对行 $i$ 的贡献可写成指数质量 $Z_{iG}=\sum_{j\in G}\exp s_{ij}$ 与带权分子 $U_{iG}=\sum_{j\in G}\exp(s_{ij})v_j$。若所有成员对该查询的分数相同，使用一个代表分数加 $\log|G|$ 和组内平均 V 可以精确合并。只要分数分化，组内权重就会随查询变化。即使合并前内容相同，位置旋转也可能破坏等分条件。

例如三项的 V 为 0、2、4，初始分数全为零，读出为 2。合并前两项，若直接取均值 1 和剩余项 4 做等权平均，会读出 2.5。加上 $\log 2$ 修正即回到 2。再把前三项的指数权重改为 1.5、0.5、1，第一组质量仍是 2，实际读出却变为 $5/3$。此时组内分子已改变。

可先固定位置预算，对比仅用内容相似度合并、加入组大小修正、再约束相位与值差的合并。分别核查 $Z$、$U$、门控后的邻边变化及包含恢复的时间。利用完整分数做离线诊断时，另行说明线上如何在算分前选组。[Chipmunk](https://arxiv.org/abs/2506.03275) 的增量执行与[已有注意力文献矩阵](MECHANISM_LITERATURE_MATRIX.md)是比较起点。这里登记待证问题，保留[现有研究顺序](RESEARCH_PRIORITY_QUEUE.md)。

## 复核与下一站

在仓库根目录执行下方命令。例子使用 8 个位置、2 头、每头 12 通道，检查紧凑分母、分数差分、单点对照和整条残差差分。

~~~sh
python research/learning_tree/check_self_attention.py
~~~

合成 FP64 复算中，读出与写回差分的最大绝对误差分别为 $8.88\times10^{-16}$、$2.16\times10^{-15}$。[SeetheTruth 的独立 PyTorch 核对](https://github.com/Qesire/SeetheTruth/blob/51e3c65339eac55316260e299ed31d5ed4e14eea/tests/wan_self_attention_oracle.py)另用单头六通道合成图核查前向与 128 维频率表。真实权重下的 BF16 误差、GPU 时间及成片效果仍待实测。

下一站为 G16/G17。以 $r^+$ 为输入，沿带仿射的 LN3 建立视频查询，查明固定文本 K/V 怎样改变动态残差。
