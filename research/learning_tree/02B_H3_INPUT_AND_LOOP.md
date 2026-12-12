# MiniMax H3 · 给一张首帧，画面和声音怎样一起生成？

[Wan 第一讲 · 输入与条件](01_INPUT_BRANCHES.md) · [Wan 第二讲 · 模型与采样器](02_FLOW_MATCHING_AND_SAMPLING.md)

路边的相机拍下一张照片。红车刚刚入画，车头还在灯杆左边。我们想把这一刻接成一段有声短片，给出一句要求。

> 红车向右行驶，车头与路灯齐平时，短促地响一声喇叭。

照片给了车和灯杆的起始位置，文字约定了鸣笛的时机。至于喇叭究竟在第几秒响，现在谁也说不准。让车开慢些，照同一句话拍，鸣笛反而应该往后推。**画面与声音各有自己的内容，又要指向同一件事。模型在什么时候有机会协调它们？**

沿用 Wan 前两讲的顺序，先看输入，再跟完一轮生成。这里采用 [MiniMax H3-Base-FL2VA 的单首帧模式](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/README.md#L80-L85)。FL2VA 是检查点的名字。[作者的提示词指南](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/skills/h3-prompt-writing/references/base-en.txt#L3-L20)把其中只给首帧和文字的任务称为 I2VA。如果还想让模型参考一段录好的喇叭声，就要切到[另一套 Ref2VA 权重](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/README.md#L184-L191)。这次我们让模型自己生成喇叭声，沿 FL2VA 的 Diffusers 推理路径往下看。

## 1. 同一张照片为什么要读两次？

回到 Wan 的图生视频入口。首帧经视觉 VAE 编码，和掩码一起沿通道接到当前潜视频上。分块投影之后，每一行里已经混入了对应位置的条件信息。文字沿另一条路抵达交叉注意力。

先看那句指令。写成“红车向右开，街上有喇叭声”，一辆画外的车提前鸣笛也说得通。加上“车头与路灯齐平时”，就明确了声音要与哪个动作同步。[MiniMax 的技术博客](https://www.minimax.io/blog/minimax-h3)解释了为什么训练描述要交代声画之间的关系。按[作者的推理指南](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/skills/h3-prompt-writing/references/base-en.txt#L36-L56)来写，可以把这声喇叭和车头经过灯杆写在同一句镜头描述里，再把持续的街道底噪放进全片的环境声描述。

[官方完整工作流](https://www.minimax.io/news/minimax-h3-open-source)可以先用托管的 H3-Context-IR 整理这份要求。这里直接从交给 H3-Base 的图文出发。讲义中的一句话概括事件关系，实际比较两次生成时应保留最终送入编码器的文本。

H3 把首帧送往两个地方。第一路进入多模态编码器。图像与文字放进同一段输入，前面有照片，后面有关于这辆车的指令。编码器交出一组上下文特征。读代码时会看到这一组行叫作 `prompt_embeds`，其中有些行带着视觉标签。假如只换照片，指令一字未动，这一路的输出也可能改变。[查看图文如何一起编码](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/encoders.py#L279-L314)

第二路进入视觉 VAE。首帧被压到与视频潜变量相容的空间里，保留车头和灯杆各自所在的网格位置。实现给这份条件加一次很轻的噪声，随后把它单独排成一组视觉行。每一轮去噪都能再次读取它。[首帧编码](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/encoders.py#L364-L380) · [初次加噪与分块](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py#L962-L974)

现在指着照片上的车头，在模型里能找到两组对应的格子。一组来自给定照片，一组属于待生成视频的开头。它们用[同一个起始时刻和空间网格](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py#L320-L359)，却占据不同的行。前者带着接近干净图像的条件，后者从噪声起步。把两组格子放在相同坐标上，给了模型比较两份内容的依据。哪一份会被改写，还要看采样器。

## 2. 喇叭声还没出现，它在哪里？

把提示词里的“喇叭”换成“铃声”，图文编码随之改变。只要保持相同的输入布局和随机抽样，起初用来生成声音的那份噪声仍可完全相同。接下来是哪一步让两条声轨分开？

模型怎么知道该给声音留多少地方？它先把目标帧数调整到视觉 VAE 能解码的长度，再用这段[实际时长确定音频的长度](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py#L399-L426)。左右声道各有覆盖全片的潜变量。开头的静默、短促的鸣笛、车驶远后的街声，一开始都只是[带有位置的噪声](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py#L861-L895)。

于是，在第一次预测前，已经可以把输入分成四组。按[这条路径的排列顺序](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py#L310-L373)，依次是图文上下文 $C$、首帧视觉条件 $R$、待生成的音频 $A_k$ 和视频 $V_k$。下标 $k$ 表示当前去噪轮次。各组先投影到相同宽度，再放入[同一条序列](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py#L668-L697)。

第一次联合注意力时，声音所在的行就可以从改过的指令里读到不同的内容。若这份差异一路保留到音频输出头，第一次采样写回就能让两条声轨分开。画面中红车所在的行也能读到同一条指令，因此即使两份初始视频噪声相同，画面也有机会从这一步开始分化。

条件所在的行也会在主干里随层改变。等下一轮开始，模型重新读入最初准备的 $C$ 和 $R$。上轮对声音和画面的判断，能通过更新后的 $A_{k+1}$ 和 $V_{k+1}$ 留下来。

## 3. “车头齐平时”和“去噪到一半时”分别指什么？

设想我们在播放器上把进度条拖到车头经过灯杆的那一刻。画面上是某一帧，声音里则是一小段波形。视频经 VAE 压缩后，相邻潜帧代表的原始帧跨度还可能不同。把两边的行号直接对齐，就会错过同一个事件。

H3 按各段覆盖的原始帧数累计视频时间，把间距换算成和音频一致的单位。音频沿时间等距排开。两边共用一个时间原点。左、右声道虽然分两段存放，同一时刻却共用相同的时间坐标，以宽度轴的两端区分声道。[视频时间间隔](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py#L89-L99) · [音画位置坐标](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py#L345-L359)

这样做为什么有用？单看车头与一小段喇叭声之间的匹配。保持查询和键的内容不变，把这两行的时间坐标一起往后挪同样的距离。经过[多模态旋转位置编码](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py#L173-L205)，两边共同增加的时间相位会在点积中抵消。若只把鸣笛往后挪，相对时间就变了。模型因此有条件区分“整件事发生得更晚”和“声音落在画面后面”。这是位置编码提供的判别线索。具体哪一段声音会被车头所在的行读到，还取决于内容和模型权重。

现在把播放器放在一边，沿生成过程看。同一次模型调用会处理整段潜视频和整段潜音频。此处的时间回答的是每一组目标还处在什么噪声水平。用第二讲的噪声系数 $\sigma$ 来看，H3 把 $t=1-\sigma$ 送进模型，$t$ 越接近一，越靠近数据端。

视频和音频各走一张时间表。在公开基础配置的中间轮次，音频按自己的时间表已经更靠近数据端，视频仍处于相对较高的噪声水平。

再看首帧。采样开始前加过一次轻噪声，此后每轮读到的都是这份条件。在去噪初期，即使两行都指向开头的同一处车头，首帧条件的时间标记已接近数据端，待生成的视频行却还接近纯噪声。图文上下文的输入也保持原样，但它在主干里沿用当前视频的去噪时间。因此，主干可以在画面还很模糊时和轮廓逐渐清晰时，以不同方式读同一句指令。

一次去噪可以同时修改喇叭起音前后的许多声段。音频更靠近数据端，只说明当前的噪声水平。要判断喇叭有没有提前响，仍要比较它与车头经过灯杆的时刻。

<details>
<summary>展开两张时间表的具体写法</summary>

这里沿用 Diffusers 固定版本 `7e46c94c` 中公开 H3 基础权重的默认时间表。没有另给噪声表时，两路从同一组由一递减到零的等距点 $u$ 出发，用 $\sigma_s(u)=su/[1+(s-1)u]$ 改变点的间距。[作者在 FL2VA 配置中](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/model_index.json#L29-L40)给视频取 $s=12$，音频取 $s=3$。在中间任一点，视频的 $\sigma$ 都更大。首帧条件行取视频当前时间与首帧加噪时刻中更靠近数据端的一个。换用专门的少步适配器时，需要重新读取它的时间表和采样规则。[两套采样日程](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/schedulers/scheduling_minimax_h3.py#L17-L42) · [每行采用哪个时间](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py#L1234-L1273)

</details>

## 4. 一次前向，怎样推进两条轨迹？

第二讲把生成分成了两件事。模型根据当前状态预测变化方向，采样器决定沿这个方向走多远。H3 现在要同时预测两份变化方向。

$$
(v^V_k,v^A_k)=F_\theta(V_k,A_k,C,R,t^V_k,t^A_k).
$$

公式只写生成目标上的两份速度。固定布局和条件处理后，视频速度可以读到这一轮的声音状态，音频速度也可以读到这一轮的画面状态。两份预测都取自更新前的同一对输入。公开基础权重已把引导效果蒸馏进模型。每走一步，只需一次联合前向，省去了额外的无条件预测。[引导与模型选择](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/modular_pipeline.py#L150-L167) · [模型接收的一对状态](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/denoise.py#L111-L133)

随后，各自的采样器取出自己的步长。用 $m$ 表示视频或音频，$X^m$ 表示对应潜变量，默认的确定性 Euler 更新可以写成

$$
X^m_{k+1}=X^m_k+(t^m_{k+1}-t^m_k)v^m_k.
$$

这里用加号，因为 H3 预测朝向数据的速度。Wan 第二讲沿噪声系数写速度，积分时朝着更小的噪声系数走。把两边的时间方向一并换过来，两种写法就接上了。到达最后的数据端时，这一步已经写出了结果，终点本身不再调用模型。[调度器的时间网格](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/schedulers/scheduling_minimax_h3.py#L168-L201) · [速度方向与确定性更新](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/schedulers/scheduling_minimax_h3.py#L313-L330)

回到那辆红车。假设这一步画面更新让红车晚些到达灯杆，声音能立刻根据这份新画面往后移吗？

代码先写视频，再写音频。假如在两次写回之间暂停，只替换掉刚写好的视频，已经算出的音频速度会保持原样。要让这份新画面影响声音，必须等下一次联合前向。反过来，本轮新写入的声音也能成为下一轮画面预测的依据。越接近终点，留给两边重新协调的轮次就越少。[两次写回](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/denoise.py#L222-L241)

## 5. 最后交给解码器的是哪一份首帧？

每次写回都跳过前面那组首帧条件。循环结束，程序把它取下，将生成的视频行还原成时空网格，交给视觉 VAE 解码。音频行按声道还原，经音频 VAE 分别解码后组合成立体声。[剥离条件与还原布局](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/decoders.py#L105-L126) · [画面解码](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/decoders.py#L178-L197) · [声音解码](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/decoders.py#L242-L254)

所以，“准备好的视觉条件在整个采样期间保持原样”和“解码出来的第一帧与照片逐像素相同”是两个分别可检验的命题。前者可以查条件行的写入范围。后者要比较生成开头与送入模型、完成画幅处理后的首帧。

## 从这里已经能够推导哪些研究机会？

**如果只交付画面，能提前多久停止更新声音？** 先假定目标是复现同一条确定性轨迹的最终视频。末次前向仍要读入音频，因为视频速度可能依赖它。两份速度已经算出后，最后的音频写回和声音解码都位于视频依赖路径之外。再往前省一轮，末次模型调用读到的声音就可能变旧。这给出了一条清楚的对照边界。先核对最终视频潜变量，再分别测量真正省掉的工作。想进一步省去音频输出头，还要检查执行时是否确实跳过了那次投影。[两个输出头的实际计算](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py#L699-L708)

**画面与声音同时发生，能说明是谁影响了谁吗？** 提示词已经同时约束了车头和鸣笛。可以固定首帧、图文特征、时间和当前视频，只替换当前音频状态，先比较视频速度，再跟完后续生成。反向实验则只换视频，观察音频速度。成片上分别标出车头齐平和喇叭起音的时刻，取后者减前者。若相遇推迟，鸣笛也推迟了近似相同的时间，两件事的时间差就会保持稳定。若鸣笛仍停在原时刻，时间差会向负方向移动。漏掉鸣笛、出现多次鸣笛或车始终没有经过灯杆的样本另记。这样就能区分事件缺失、整体推迟和真正的声画错位。

## 自测

一条生成轨迹里，某一步的音频速度预测出了偏差，视频速度仍与对照完全一致。假设进入这一步时两份状态也相同，视频最早在哪一步可能受到影响？

<details>
<summary>沿着两次写回核对</summary>

本步视频写回仍会一致。音频偏差先进入新的音频潜变量，下一次前向才可能通过它改动视频速度。如果这已经是最后一步，画面就保留了原来的结果，声音仍可能不同。

</details>

音频和视频各有自己的时间表和采样器，模型究竟在哪里让一处车头的画面读到一段声音？[进入 H3 的单流主干](05B_H3_SINGLE_STREAM.md)。
