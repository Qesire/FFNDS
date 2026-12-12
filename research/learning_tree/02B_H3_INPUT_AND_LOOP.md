# MiniMax H3 · 给一张首帧，画面和声音怎样一起生成？

[Wan 第一讲 · 输入与条件](01_INPUT_BRANCHES.md) · [Wan 第二讲 · 模型与采样器](02_FLOW_MATCHING_AND_SAMPLING.md)

把镜头停在红车驶过路灯之前。此时车头还在灯杆左边。交给模型这张照片，再加一句话。

> 红车向右行驶，车头与路灯齐平时，短促地响一声喇叭。

照片给了相遇前的位置，文字给了鸣笛的条件。至于车开得多快，几时到达灯杆，喇叭听起来有多远，都还留有余地。假如我们把车开慢些，那一声喇叭也应该跟着往后移。**画面与声音各有自己的内容，又要指向同一件事。模型在什么时候有机会协调它们？**

沿用 Wan 前两讲的顺序，先看输入，再跟完一轮生成。这里采用 [MiniMax H3-Base-FL2VA 的单首帧模式](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/README.md#L80-L85)。这个检查点可以只给首帧和文字，输出视频与音频。如果另外提供一段录好的喇叭声作参考，任务就要切到[另一套 Ref2VA 权重](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/README.md#L184-L191)。以下沿固定版本的 Diffusers 实现讲解。

## 1. 同一张照片为什么要读两次？

回到 Wan 的图生视频入口。首帧经视觉 VAE 编码，和掩码一起沿通道接到当前潜视频上。分块投影之后，每一行里已经混入了当地的条件信息。文字沿另一条路抵达交叉注意力。

H3 把首帧送往两个地方。第一路进入多模态编码器。图像与文字放进同一段输入，前面有照片，后面有关于这辆车的指令。编码器交出一组上下文特征。读代码时会看到这一组行叫作 ``prompt_embeds``，其中有些行带着视觉标签。假如只换照片，指令一字未动，这一路的输出也可能改变。[查看图文如何一起编码](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/encoders.py#L279-L314)

第二路进入视觉 VAE。首帧被压到与视频潜变量相容的空间里，保留车头和灯杆各自所在的网格位置。实现给这份条件加一次很轻的噪声，随后把它单独排成一组视觉行。每一轮去噪都能再次读取它。[首帧编码](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/encoders.py#L364-L380) · [初次加噪与分块](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py#L962-L974)

红车在首帧上的位置已经给定，生成视频的开头仍属于需要求解的画面。两者甚至可以有相同的时空坐标，却占据不同的行。判断哪一份会被改写，要看采样器最后把结果放回哪里。

## 2. 喇叭声还没出现，它在哪里？

先想象把提示词里的“喇叭”改成“铃声”。改变的是模型接到的指令。真正承载声音的，是另外准备的一段音频潜变量。它起初只有噪声，和待生成的视频潜变量一样，都覆盖成片的整个时长。

于是，在第一次预测前，已经可以把输入分成四组。按[这条路径的排列顺序](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py#L310-L373)，依次是图文上下文 $C$、首帧视觉条件 $R$、待生成的音频 $A_k$ 和视频 $V_k$。下标 $k$ 表示当前去噪轮次。各组先投影到相同宽度，再放入[同一条序列](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py#L668-L697)。

如果暂停在一次调用的入口，$C$ 和 $R$ 来自这次请求给定的条件，$A_k$ 和 $V_k$ 来自生成进度。进入主干以后，即使是条件所在的行也能随层改变。下一轮开始时，模型会重新读入原来的条件以及更新过的两份潜变量。这就是区分层内状态与跨步状态的理由。

## 3. “车头齐平时”和“去噪到一半时”分别指什么？

设想我们在播放器上把进度条拖到车头经过灯杆的那一刻。画面上是某一帧，声音里则是一小段波形。视频经 VAE 压缩后，相邻潜帧代表的原始帧跨度还可能不同。把两边的行号直接对齐，就会错过同一个事件。

H3 给画面和声音安排了一条共同的媒体时间轴。视频按各段覆盖的帧数累计位置，音频沿时间等距排开，左右声道在相同时刻使用同一时间坐标。这样，主干在比较不同来源的行时有了相对时间的依据。车头究竟何时齐平，仍要由生成内容决定。[视频时间间隔](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py#L89-L99) · [音画位置坐标](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py#L345-L359)

现在把播放器放在一边，沿生成过程看。同一次模型调用会处理整段潜视频和整段潜音频。此处的时间回答的是每一组目标还处在什么噪声水平。用第二讲的噪声系数 $\sigma$ 来看，H3 把 $t=1-\sigma$ 送进模型，$t$ 越接近一，越靠近数据端。

视频和音频各走一张时间表。在公开基础配置的中间轮次，音频按自己的时间表已经更靠近数据端，视频仍处于相对较高的噪声水平。两条时间表改变的是每一轮模型面对的声画状态。喇叭在成片中响得早还是晚，要回到媒体时间轴上判断。

<details>
<summary>展开两张时间表的具体写法</summary>

这里沿用 Diffusers 固定版本 `7e46c94c` 中公开 H3 基础权重的默认时间表。没有另给噪声表时，两路从同一组由一递减到零的等距点 $u$ 出发，用 $\sigma_s(u)=su/[1+(s-1)u]$ 改变点的间距。视频取 $s=12$，音频取 $s=3$。在中间任一点，视频的 $\sigma$ 都更大。换用专门的少步适配器时，需要重新读取它的时间表和采样规则。[两套采样日程](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/schedulers/scheduling_minimax_h3.py#L17-L42) · [每行采用哪个时间](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py#L1234-L1273)

</details>

## 4. 一次前向，怎样推进两条轨迹？

第二讲把生成分成了两件事。模型根据当前状态预测变化方向，采样器决定沿这个方向走多远。H3 现在要同时预测两份变化方向。

$$
(v^V_k,v^A_k)=F_\theta(V_k,A_k,C,R,t^V_k,t^A_k).
$$

公式只写生成目标上的两份速度。固定布局和条件处理后，视频速度可以读到这一轮的声音状态，音频速度也可以读到这一轮的画面状态。两份预测都取自更新前的同一对输入。公开基础权重已做引导蒸馏，每个实际去噪步只做一次联合前向，省去了额外的无条件预测。[引导与模型选择](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/modular_pipeline.py#L150-L167) · [模型接收的一对状态](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/denoise.py#L111-L133)

随后，各自的采样器取出自己的步长。用 $m$ 表示视频或音频，$X^m$ 表示对应潜变量，默认确定性 Euler 更新在实数下可以写成

$$
X^m_{k+1}=X^m_k+(t^m_{k+1}-t^m_k)v^m_k.
$$

这里用加号，因为 H3 预测朝向数据的速度。Wan 第二讲沿噪声系数写速度，积分时朝着更小的噪声系数走。把两边的时间方向一并换过来，两种写法就接上了。到达最后的数据端时，这一步已经写出了结果，终点本身不再调用模型。[调度器的时间网格](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/schedulers/scheduling_minimax_h3.py#L168-L201) · [速度方向与确定性更新](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/schedulers/scheduling_minimax_h3.py#L313-L330)

代码先写视频，再写音频。假如在这两行代码之间暂停，视频已经走到下一轮，音频还在原处。此刻即使替换掉刚写好的视频，已经算出的音频速度也不会跟着变。要让新画面影响新的音频预测，必须等下一次联合前向。这是区分程序执行先后和信息传递先后的一个直接办法。[两次写回](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/denoise.py#L222-L241)

## 5. 最后交给解码器的是哪一份首帧？

每次写回都跳过前面那组首帧条件。循环结束，程序把它取下，将生成的视频行还原成时空网格，交给视觉 VAE 解码。音频行按声道还原，经音频 VAE 分别解码后组合成立体声。[剥离条件与还原布局](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/decoders.py#L105-L126) · [画面解码](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/decoders.py#L178-L197) · [声音解码](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/decoders.py#L242-L254)

所以，“准备好的视觉条件在整个采样期间保持原样”和“解码出来的第一帧与照片逐像素相同”是两个分别可检验的命题。前者可以查条件行的写入范围。后者要比较生成开头与送入模型、完成画幅处理后的首帧。

## 从这里已经能够推导哪些研究机会？

**如果只交付画面，最晚能在哪一步停止更新声音？** 先假定目标是复现同一条确定性轨迹的最终视频。末次前向仍要读入音频，因为视频速度可能依赖它。两份速度已经算出后，最后的音频写回和声音解码都位于视频依赖路径之外。再往前省一轮，末次模型调用读到的声音就可能变旧。这给出了一条清楚的对照边界。先核对最终视频潜变量，再分别测量真正省掉的工作。想进一步省去音频输出头，还要检查执行时是否确实跳过了那次投影。[两个输出头的实际计算](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py#L699-L708)

**画面与声音同时发生，能说明是谁影响了谁吗？** 提示词已经同时约束了车头和鸣笛。可以固定首帧、图文特征、时间和当前视频，只替换当前音频状态，先比较视频速度，再跟完后续生成。反向实验则只换视频，观察音频速度。若要判断模型是否维持了事件关系，还应在成片上分别标出车头齐平和喇叭起音的时刻。局部响应与最终同步各自回答一个问题。

## 自测

一条生成轨迹里，某一步的音频速度预测出了偏差，视频速度仍与对照完全一致。假设进入这一步时两份状态也相同，视频最早在哪一步可能受到影响？

<details>
<summary>沿着两次写回核对</summary>

本步视频写回仍会一致。音频偏差先进入新的音频潜变量，下一次前向才可能通过它改动视频速度。如果这已经是最后一步，画面就保留了原来的结果，声音仍可能不同。

</details>

音频和视频各有自己的时间表和采样器，模型究竟在哪里让一处车头的画面读到一段声音？[进入 H3 的单流主干](05B_H3_SINGLE_STREAM.md)。
