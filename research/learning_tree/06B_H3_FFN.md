# MiniMax H3 · 车头这一行刚得到的更新，声音什么时候能读到？

[Wan 第六讲 · 车头和灯杆的不同反应](06_FFN.md) · [H3 上一讲 · 一声喇叭怎样与画面对上](05B_H3_SINGLE_STREAM.md)

镜头跟着红车往右走。车头大致留在画面中央，灯杆从右边靠过来。等车头与灯杆齐平，喇叭应该短促地响一声。

现在让车开慢一点。放映时，我们希望看到灯杆晚一些经过车头，听到喇叭也晚一些响。回到模型里，却有个先后问题。假如车头所在的行刚从别处读到一份新内容，接下来处理声音的前馈网络，能用上这份新内容吗？

沿用[同一张首帧和同一句要求](02B_H3_INPUT_AND_LOOP.md)，把 MiniMax H3-Base-FL2VA 的一次去噪停在主干中间。这里的一层指一个完整的 Transformer 块。沿着 Diffusers 里[单个请求的全注意力路径](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py#L161-L212)，先把两次运行送到完全相同的层入口，再决定从哪里开始改。

## 1. 声音已经读过画面，为什么还要再等一层？

选一行目标视频，位置落在车头附近。再选一行目标音频，片中时刻接近预计的鸣笛起点。两行各自发出查询。视频可以读声音，声音也可以读视频。它们都从进入这一层时的状态取键和值。

先把改动放在读取**之前**。只换掉车头那一行的输入，音频查询本身保持原样，能读到的视频键和值却可能变了。声音在本层取回的内容就可能不同。随后，声音这一行的前馈网络 FFN 会接着加工这份差异。

再从原来的层入口出发，把改动放到读取**之后**。这一回，只改视频查询取回的内容。车头这一行接下来会用到它。声音那一行读到的内容却已经确定了。就算把声音的 FFN 留到最后才算，它拿到的输入也和原来相同。

**声音能在本层读到车头进来时的状态。车头在本层新读到的内容，最早要到下一层联合注意力，才有机会传给声音。** 反过来，声音刚从“短促地响一声”里读到的内容，也要等下一层才有机会传给画面。

## 2. 车头和声音共用一套 FFN，为什么还能各自变化？

沿着车头这一行往下看。各头读到的内容拼起来，经过输出投影，再乘一组逐通道的系数，加到车头原有的状态上。这组系数就是注意力的写回门。把更新后的状态记作 $g_i$。喇叭所在的音频行也这样做，留下自己的 $g_j$。

[Wan 第六讲](06_FFN.md)做过一次复制实验。把交给 FFN 前的整行状态从车头复制给灯杆，两处使用相同的时间调制，接下来的结果就相同。在 H3 里，先把 $g_i$ 复制给同一去噪进度下的另一行目标视频，结果仍然如此。再复制给声音，事情就变了。

H3 先对这一行做 RMSNorm，再为各通道选取缩放和平移。选哪一组，既看这一行的去噪时间，也看它的模态标签。车头和声音即使处在相同的去噪进度，也可以拿到不同的调制。**两份相同的状态，经过这一步，送入同一套 FFN 时就可能已经不同。**

再往里看。[Wan 的 GELU](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/model.py#L211-L214)对展开后的每个数单独做非线性变换。H3 用的是 [SwiGLU](https://arxiv.org/abs/2002.05202)。从同一行里取出两组线性投影，一组提供值，另一组经过 SiLU 形成一道门，再与前一组逐项相乘。选中一个隐藏通道，假如配对的门值为零，把这个通道的值放大多少倍，乘积都还是零。两组投影都读本行，车头的值不会在这里乘上声音的门。

把乘积投影回原来的宽度，才轮到 FFN 的**写回门**。它按模态和去噪时间选取，逐通道调节这份更新，再加回 $g_i$。这就给了我们第三次复制实验。把调制后的 FFN 输入也复制成一样，同层的 SwiGLU 和输出投影就给出相同结果。保留视频和音频各自的写回门，两边实际加回去的量仍可能不同。

[MiniMax 的技术说明](https://www.minimax.io/news/minimax-h3-open-source)指出，主干每层的注意力和 FFN 由各模态共用。换到下一层，投影权重和调制参数都另有一套。只要模型和采样时间表已定，就可以提前准备好每层用的调制表。至于 SwiGLU 里面那一对数，得等这一行读完画面、声音和文字，才知道此刻是多少。

<details>
<summary>展开两次写回和 SwiGLU 的计算，核对两条实现里的通道顺序</summary>

固定一层。第 $i$ 行的时间与模态共同选出注意力和 FFN 各自的平移、缩放、写回门。令 $x_i$ 为层输入。它先经 RMSNorm 和注意力分支的调制，再投影成查询、键和值。把联合注意力各头拼接后的读出记作 $a_i$，注意力输出投影记作 $W_O$。把 FFN 的平移、缩放记作 $b_i,s_i$，两次写回门记作 $d_i,e_i$。按列向量写，

$$
\begin{aligned}
g_i &= x_i+d_i\odot W_O a_i,\\
u_i &= (1+s_i)\odot\mathrm{RMSNorm}_2(g_i)+b_i,\\
h_i &= (W_v u_i)\odot\mathrm{SiLU}(W_c u_i),\\
x_i^{\mathrm{out}} &= g_i+e_i\odot W_2 h_i.
\end{aligned}
$$

这里 $W_v$ 是 FFN 内的值投影。注意力的值投影在计算 $a_i$ 时已经用过了。$d_i$ 和 $e_i$ 分别乘在各自分支的输出上，代码没有把它们压到零和一之间。[每层的调制表](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py#L104-L132) · [按行取用和两次写回](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py#L339-L376) · [行时间的来源](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py#L1238-L1273)

在 [FL2VA 原始配置](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/transformer/config.json#L4-L11)里，主干状态宽 5376。第一层线性投影一次给出两份各宽 14336 的特征，相乘后仍宽 14336，第二层投回 5376。两次线性映射都不加偏置。[逐层权重索引](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/transformer/model.safetensors.index.json#L8-L27) · [FFN 的投影和激活](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/attention.py#L1726-L1737)

[Diffusers 的 SwiGLU](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/activations.py#L126-L146)把值放在前半、门放在后半。[SGLang 的原生实现](https://github.com/sgl-project/sglang/blob/becf4828b38fcccb307a2a71155218c7bf2b05b2/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py#L1967-L1988)先放门、再放值，[载入 Diffusers 权重时会对换两半](https://github.com/sgl-project/sglang/blob/becf4828b38fcccb307a2a71155218c7bf2b05b2/python/sglang/multimodal_gen/runtime/models/dits/minimax_h3.py#L196-L203)。对照时先找到哪一半经过 SiLU。

</details>

## 3. 同样叫单流，为什么混元的前馈分支要等一等？

回到第一节的第二次实验。固定层输入和所有调制，只改车头这一行各头拼起来的注意力读出。先观察车头自己的前馈分支。

在 H3 里，这份读出先写进 $g_i$。只要改动穿过投影和门控，就到了本行第二次归一化的入口。本层 FFN 可以马上对它作出反应。

换到[原版 HunyuanVideo 文生视频主干](https://arxiv.org/html/2412.03603v1#S4.SS2)的单流段。这里比较文字和画面，把声音暂时放在一边。每行先做 LayerNorm，去噪时间和全局文本特征一起决定调制，使用引导蒸馏版时还要加上引导强度的嵌入。文字和视频共用这一层的投影。一次投影同时给出两路输入，一路拆成查询、键和值去做联合注意力，另一路交给前馈分支做 GELU。

等两路都算完，把注意力读出和 GELU 的结果拼起来，一起投影，乘同一组写回系数，加回原来的状态。因此，车头这一行的注意力读出变了，**混元单流段的本层输出可以变，合并前的前馈分支却保持原样。** 到下一层，前馈分支才有机会接触这次改动。

<!-- h3-order -->

这里的并行说的是两条分支各自需要什么输入。即使程序先算完注意力再调用 GELU，递给 GELU 的仍然是分支刚分开时的那份特征。若改看下一层的文字，两种主干的文字查询都能读到车头更新后的状态。[混元的双流段](https://github.com/Tencent-Hunyuan/HunyuanVideo/blob/4eda9cb44c3be82a6b9c4261897cb6bd3cfb084e/hyvideo/modules/models.py#L194-L252)则先把联合注意力的结果写回，再由文字和视频各自的前馈网络加工，先后关系又和 H3 接近了。

<details>
<summary>展开一个能区分两种顺序的预测</summary>

在混元单流段，记 $m_i$ 为本行经过 GELU 的前馈特征，$a_i$ 为注意力读出。将拼接后的输出矩阵按列分成 $B_A,B_M$，把全局条件给出的写回门记作 $q$，则

$$
x_i^{\mathrm{out}}=x_i+q\odot(B_A a_i+B_M m_i+b).
$$

固定层输入和全局条件，在车头或灯杆的 $a_i$ 上加同一个向量 $\delta$。两处层输出相对各自原值的增量都等于 $q\odot B_A\delta$。即便原来的车头和灯杆截然不同，这个增量也相同。H3 中相同的注意力写回增量还会遇到各自的 $g_i$，再经过 RMSNorm 和 SwiGLU，两处层输出的增量就可能分开。这个预测只比较各自模型内部的两个位置，按实数计算，复算时要留意舍入。

[混元单流块的两路输入和合并](https://github.com/Tencent-Hunyuan/HunyuanVideo/blob/4eda9cb44c3be82a6b9c4261897cb6bd3cfb084e/hyvideo/modules/models.py#L282-L393) · [默认使用双曲正切近似的 GELU](https://github.com/Tencent-Hunyuan/HunyuanVideo/blob/4eda9cb44c3be82a6b9c4261897cb6bd3cfb084e/hyvideo/modules/activation_layers.py#L13-L17) · [调制与门控](https://github.com/Tencent-Hunyuan/HunyuanVideo/blob/4eda9cb44c3be82a6b9c4261897cb6bd3cfb084e/hyvideo/modules/modulate_layers.py#L31-L68) · [全局文本、时间和可选引导](https://github.com/Tencent-Hunyuan/HunyuanVideo/blob/4eda9cb44c3be82a6b9c4261897cb6bd3cfb084e/hyvideo/modules/models.py#L617-L631)

</details>

## 4. 暂时拿掉车头这一次 FFN 写回，声音还读得到它吗？

把 H3 停在倒数第二层。让它照常读完整张表，只在层末拿掉车头这一行刚要加回去的 FFN 更新。车头留下的是 $g_i$。它还保有原来的状态，也保有刚从别处读回的内容。音频和文字行在这一层都没有再读一次车头的机会，所以两边的结果保持原值。

到了下一层，声音照样可以读车头。现在要比较的是，车头带着那份 FFN 更新和没带着它，给声音提供的键和值是否不同。键的差异可以改变声音分给各处的权重，值的差异可以改变取回的内容。声音这一行接下来的 FFN 又能加工它刚读到的差异。

把实验换到声音上，画面也要等到下一层才有机会收到变化。再换到提示词中“齐平”所在的一行，下一层的车头和声音都能直接读取变化后的文字。此时即使画面和声音一起变了，也可能有一个共同的来源。

<!-- h3-relay -->

注意实验中只改了一行的一次写回。若直接改了这层共享的 FFN 权重，车头和声音的计算规则就一起变了。两行在本层同时出现差异，不能据此判定声音已经接收了车头的新状态。

## 5. 到了最后一层，谁还能接着读？

先改最后一层车头的 FFN 写回。已经没有下一层联合注意力了。视频输出头能从这行得到不同的速度预测，音频目标的预测却保持原值。若还有下一步去噪，采样器先把更新后的视频交回主干，声音又有机会通过联合注意力读到它。若这也是最后一步，声音就没有这次机会了。车头经过灯杆的时刻仍可能改变，所以听起来依然可能早了或晚了。

再把改动移到最后一层的纯文字行。它也交出了一份新状态。这一回，两个目标都没有机会使用它。下一步重新送进主干的是开始时准备的图文编码，这份新文字不会跟过去。

这里很容易把“算了哪些行”和“保留了哪些行”混在一起。沿着这份 Diffusers 实现往外走，最后一个块交出**整条序列**。最后的归一化按行进行，调制按去噪时间取值。视频头和音频头各自在所有行上做投影，再从结果中挑出各自的行。视频头挑出的结果中还包括首帧条件。直到采样器写回，才跳过条件行，只更新要生成的画面和声音。

[H3 的末块和两路输出](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py#L685-L708) · [哪些行计入视频索引](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py#L360-L373) · [采样器实际取用的行](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/denoise.py#L222-L241)

对照[混元文生视频的末块](https://github.com/Tencent-Hunyuan/HunyuanVideo/blob/4eda9cb44c3be82a6b9c4261897cb6bd3cfb084e/hyvideo/modules/models.py#L669-L695)，它先从整条序列里取出视频行，再送进最终输出层。两种实现选择行的位置不同。固定全局调制，只看主干里的文字行，它们最后一次影响目标的机会都在末块的联合注意力里。

## 从这里已经能够推导哪些研究机会？

**同一段画面里，声音会更依赖车头的变化，还是灯杆的变化？** 固定相机时，车头在动。镜头跟着车走时，灯杆在动。切换拍法，把“哪一处属于车”和“哪一处在画面里移动”分开，就能得到两种不同的预测。

每种拍法先完整生成一次作参照。沿着片中轨迹，在相遇前选一小段车头和灯杆还落在不同网格的画面。回到同一步、同一中间层，一次减弱车头附近的 FFN 写回，另一次减弱灯杆附近的。选取同样多的视频行，让改动的总幅度相近。再拿一片远离二者的路面做对照。先看下一层同一段音频的读出，随后继续生成，分别记录车头过灯和喇叭起音的时刻。

若更强的声音响应始终跟着车头走，值得继续查车辆本身提供的线索。若它随拍法从车头转到灯杆，就值得追问声音是否更依赖相对画框移动的部分。若只有车头过灯的时刻变了，喇叭仍按原来的时刻响，这次干预显示的是画面的变化。这里的两种预测都还需要用真实生成检验。

## 自测

同一张照片在 H3 里留下了一组首帧条件行。只改其中一行在最后一层的 FFN 写回，发现主干返回的视频预测有了差异。下一步生成的画面就一定会变吗？

<details>
<summary>先找出变化落在哪一行</summary>

在这里的实现中，差异可以只落在返回的视频预测里对应首帧条件的那一行。采样器跳过了它。其余输入固定，目标视频、目标音频和下一步重新使用的首帧条件都保持原值。若把同样的干预提前一层，最后一次联合注意力还能从这行读取，两个目标就都有机会受到影响。

</details>

接着看[三种结构的 FFN 干预实验](06C_FFN_INTERVENTIONS.md)，把同一次改动分别放在分支里和写回之后，核对最终能留下什么。
