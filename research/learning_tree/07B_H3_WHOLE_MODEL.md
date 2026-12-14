# H3 的整座楼：红车怎样经过五十层，最后带着喇叭声离开？

把第一讲的照片接着用下去。红车在路灯左边，指令要求它向右开，车头与灯杆齐平时鸣笛。我们已经知道画面与声音会在联合注意力里互相读取。现在把模型展开，跟着车头所在的一行走完一次完整前向，再看采样器如何让它重新进入这座楼。

这里固定 H3-Base 的 FL2VA 权重与 Diffusers `7e46c94c` 路径。公开配置给主干安排了 **50 个独立参数的 Transformer block**，源码编号 `0–49`。这栋主楼旁边还有图文条件编码器，楼前有两个 context refiner，最后的视频解码器又是一栋 36 层的 ViT。沿依赖连线看，才能知道一次请求实际经过了哪些楼层。[主干配置](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/transformer/config.json) · [视觉 VAE 配置](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/video_vae/source/config.json)

## 先看条件楼：照片怎样和“齐平时鸣笛”接上？

照片被送往两条支路。图文支路把图像变成视觉特征，再与文字排在一起。另一条 VAE 支路保留可与目标视频对照的潜空间网格。同一处车头从这里有了两份表示，各自服务于后面的读取。

图文编码器采用 Qwen3-VL。照片先经过 `2×16×16` 的 patch embedding，形成宽 1,152 的视觉行；视觉 Transformer 有 27 个 block，编号 `0–26`。每层先归一化并读取其他视觉行，再经过这一行自己的 MLP。相邻 `2×2` 视觉 patch 随后合并，投影到 5,120 维，放入图文序列中预留的图像位置。

这条视觉支路还在 block `8、16、24` 之后各取一份中间特征。对应的 merger 将它们送到语言主干的前三个 block 之后，在图像行的位置相加。于是照片进入图文编码器时，既有入口处的视觉特征，也有跨过几层后补进来的视觉特征。给这些连线标上实际端口，比给“早层”“中层”各安排一个语义任务更准确。[Qwen3-VL 配置](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/text_encoder/config.json) · [视觉层与中间读出](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L737-L753) · [前三层的视觉补入](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L849-L869)

接下来才是宽 5,120 的图文语言主干。它有 64 个 decoder block，每层包含带因果约束的 GQA 注意力和 SwiGLU。照片在提示词之前，因此后面的“车头”“齐平”能沿因果路径读取前面的照片特征。这里没有逐字生成一份回答；H3 取出中间隐藏态作为条件。

取出的具体位置是 `hidden_states[50]`，即第 50 个 block 之后、源码 block `49` 的输出。**这与 H3 生成主干恰好也有 50 层，是两个不同的编号系统。** 固定 Diffusers 端口仍执行完整条件模型，再读取该隐藏态，并跳过词表输出头。后面 14 个语言 block 不属于这份中间条件的前向依赖。若打算省去它们，必须保持被取出的张量仍处于原来的归一化位置；简单把模型配置改成 50 层，会让栈末的 final norm 落到这份特征上。[条件读出端口与截断说明](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/encoders.py#L31-L97)

在同一个请求中，这份 5,120 维的图文特征准备一次。模型以后每次预测都会重新读取它。这里可以固定照片，只把“喇叭”换成“铃声”：变化首先出现于图文条件支路，目标音频的初始噪声仍可保持相同。

## 照片的另一条路，怎样得到能够对照的网格？

视觉 VAE 先把 RGB 像素按 ImageNet 均值和标准差归一化，再经过一个 3D 卷积和六级编码。六级输出通道依次为 `128、256、256、512、512、1024`。每一级有两个残差单元，每个单元执行 GroupNorm、SiLU、因果 3D 卷积，再重复一次并加上旁路。

前四级各把空间缩小两倍，合起来缩小 16 倍。第 1、2 级还各把内部时间轴缩小两倍。这里的编号从零起。输出卷积与 `quant_conv` 交出 48 个通道，分成 24 维均值和 24 维对数方差，再按固定条件种子抽取潜变量。实现还先转为 FP16 再转回 FP32，最后做每通道的潜变量归一化。这一顺序构成首帧条件的实际数值定义。[六级编码与残差单元](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py#L83-L276) · [条件采样与归一化](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/encoders.py#L100-L139)

只有一张首帧时，VAE 走单帧编码路径，得到一帧潜网格。完整视频的时间切块另有规则：按 17 个像素帧编码，拼接全部编码结果后，在总尾部移除 3 个潜帧。对应的合法长度是 `17n+5` 像素帧映射到 `5n+2` 潜帧。因此，内部时间压缩倍率 4 不能直接替换整个序列的时间对应关系。[实际切块与尾部处理](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py#L777-L802)

现在才把潜网格按 `1×2×2` 分块。一行包含 `24×1×2×2=96` 个数。车头所在的一行具有原来的潜时间、潜高度、潜宽度坐标；展平成一维序列只改变地址。后续路由器选择 `4×4×4` 块，属于怎样安排注意力计算的决定。它不会回头改变这条编码路径已经定义的 96 维 token。

## 进入生成楼之前，哪些行已经准备好了？

首帧条件只覆盖给定画面，待生成视频则为全片分配潜网格。音频按片长分配左、右声道的时间序列，一开始同样是噪声。音频一行有 32 个潜通道，40 行覆盖一秒；左右两段各有自己的时间序列，不能因为它们在内存里前后相接，就把声道接缝解释为时间相邻。

一次联合前向先分别完成三种投影：视频 `96→5376`，音频 `32→5376`，图文上下文 `5120→5376`。上下文还要经过两个 refiner block。每个 refiner 先以 RMSNorm 后的上下文做自注意力，再做 RMSNorm 后的 SwiGLU，并分别加回残差；这两层没有主干的 AdaLN 和 RoPE。两个 block 结束后再做一次 RMSNorm。[投影与两层 refiner](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py#L260-L324)

于是模型有了一张宽 5,376 的表。FL2VA 的主顺序为：图文上下文、关键帧视觉条件、生成音频、生成视频。每一行除了内容，还随身携带原坐标、模态标签和当前噪声时间的索引。图文上下文里的图像行可以带视觉标签；“来自上下文支路”和“按哪一种模态调制”是两个需要同时保留的字段。[实际行写入](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py#L668-L689)

这张表就是第 0 层的输入 $X_0$。它的行数会随图文长度、画幅、片长改变，残差宽度始终是 5,376。

## 第 0 层怎样让车头读到喇叭声？

先看这层拿到的时间。它指当前噪声水平，与电影里鸣笛发生的时刻分开。每个不同噪声时间先编码成 256 维，再经 `256→5376→2688` 的时间 MLP。50 层都读取这些时间嵌入，但每层都有独立的调制投影。

一层的调制投影把 2,688 维映到 `6×3×5376=96768` 维。六组参数分别负责注意力与 FFN 的位移、缩放、写回门控；三组对应视频、文本、音频。每行用 `3×时间索引+模态标签` 选择自己的参数。首帧条件、当前视频、当前音频因此可以在同一次前向中采用不同时间。[本层调制表](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py#L100-L123) · [每行时间选择](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py#L1234-L1272)

车头行先做 RMSNorm，再按本行的时间与模态缩放、平移。Q、K、V 都从这份调制后的内容产生。每种投影把 5,376 维变成 `56×128=7168` 维，再拆为 56 个头。Q 和 K 各自在 128 维的头内做 RMSNorm，之后应用原始位置对应的三轴 RoPE；其中 96 维旋转，余下 32 维通过。

同一层会并行准备喇叭声各行的 Q、K、V。车头的查询与所有有效行的键比较，文字、首帧、左右声道和其他视频行一起参与 softmax 分母。选出来的 value 加权结果拼回 7,168 维，再投影到 5,376 维。最后乘本层的注意力门控，加回车头原来的残差。[QKV、头内归一化与联合读取](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py#L167-L205)

用 $U_l$ 表示注意力读到的调制后状态，一层前半段可以写成：

$$
U_l=(1+s_l^A)\odot\operatorname{RMSNorm}_l^A(X_l)+b_l^A,
\qquad
Y_l=X_l+g_l^A\odot W_l^O\operatorname{Attn}_l(U_l).
$$

右边的所有行都来自这一层开始时的 $X_l$。假如音频行刚在这次注意力中读到了车头位置，它写回后的新内容要到下一层才有机会被车头行再次读取。这里已经能看到跨模态协调为什么需要沿深度继续追踪。

## 读完之后，这一层怎样改写自己的内容？

车头行已经合入来自各处的信息。接下来的 FFN 先对新残差 $Y_l$ 做 RMSNorm 和另一组时间调制，再做 SwiGLU。入口投影得到两份各 14,336 维的特征，一份经过 SiLU 后与另一份逐通道相乘，下投影回 5,376 维，再经 FFN 门控加回残差。

$$
Z_l=(1+s_l^F)\odot\operatorname{RMSNorm}_l^F(Y_l)+b_l^F,
\qquad
X_{l+1}=Y_l+g_l^F\odot W_l^D\left[\operatorname{SiLU}(W_l^GZ_l)\odot W_l^UZ_l\right].
$$

这一步在每行内部混合通道。它可以处理刚从声音读来的信息，随后形成下一层 Q/K/V 的一部分。因而，观察“哪一条跨模态注意力边重要”，还要观察这条边写入后经过了什么变换。只记录本层 attention 概率，会跳过这次 FFN 改写。[完整 block 顺序](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py#L325-L374)

## 从第 1 层走到第 49 层，什么确实在变化？

进入源码 block `1` 时，每一行仍对应同一个 token，原坐标、模态和时间索引继续随行传递。改变的是它携带的内容，以及当前层采用的参数。block `1` 重新产生自己的 Q/K/V、联合注意力和 FFN 输出；后面每个 block 继续执行这一顺序，直到 block `49` 交出 $X_{50}$。

所以逐层展开时，每个楼层都应该显示它自己的 `transformer_blocks.l.*` 参数路径和输入状态 $X_l$，并允许展开注意力前后、FFN 前后的残差位置。两层使用相同的算子结构，不意味着两层实现同一个函数。当前源码也没有规定某个编号专门负责车的轮廓或喇叭起音。要得到那种功能分工，需要把这里的楼层位置与真实激活、替换实验和最终视频变化连起来。

我们现在可以提出一个有明确位置的实验：在 block `20` 的音频 FFN 写回后，只替换一行音频状态，其余行保持原样。block `21` 的归一化与 Q/K/V 投影逐行执行，因此视频行自己的 Q/K/V 此时仍与对照相同，改变的是被替换音频行的 Q/K/V。视频查询接着读取新的音频 K/V，视频 attention 输出才有机会变化。经过本层的残差与 FFN，变化进一步传到 block `22` 的视频 Q/K/V。这条路径把“键值发生变化”“读出发生变化”和“下一层查询发生变化”放在了各自正确的位置。结构给出最早可能到达的位置，幅度仍由实际权重与输入决定。

## 顶层怎样交出两份速度？

第 50 个 block 结束后，一次共享 RMSNorm 和时间调制把状态送到输出头。这里的调制表只按时间索引选择 shift、scale；每层内部按“时间加模态”查表的规则不能直接照搬到这个位置。

视频头把 5,376 维变成 96 维，音频头变成 32 维。固定 Diffusers 实现先让两个头都对整张表计算，再分别选出对应模态的行，因此上下文行并没有成为第三种生成输出。视觉条件行的速度也会被算出来，采样器随后按行范围跳过它们，只写生成目标。[最终归一化](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py#L126-L152) · [两个头的计算与选择](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py#L699-L704)

此时车头行交出的是潜视频的变化方向，声音行交出的是潜音频的变化方向。两份预测来自更新前的同一对状态。视频、音频采样器各取自己的时间间隔写回目标潜变量，首帧条件保留原值。下一轮重新投影当前目标，重新读取原来的图文条件，并再经过两层 refiner 和 50 层生成主干。[一次预测](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/denoise.py#L111-L133) · [两路写回](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/denoise.py#L222-L241)

上一轮主干中的图文行曾经随层变化，但那些中间隐藏态并没有被当作下一轮条件保存。跨去噪步留下来的，是采样器更新后的音频和视频潜变量。这条回路连接的是塔顶的速度输出与下一轮塔底的状态输入。

## 视频怎样经过最后一栋 36 层的楼？

采样结束后，程序先移除独立的关键帧条件行，再严格逆转 `1×2×2` 的 patchify，恢复 24 通道的潜视频。每通道反归一化后进入视频 VAE decoder。这里每个潜体素各成一行，投影为 2,048 维，再追加四个可学习 register token 和一个全零 token。

decoder 有 36 个独立的 ViT block，源码编号 `0–35`。每层做 RMSNorm、带 QK 归一化和自身三轴 RoPE 的非因果注意力，以可学习的通道缩放写回，再做 RMSNorm、SwiGLU 和另一次缩放残差。它读取的序列、坐标规则、头宽与生成 DiT 不同：此处是 `32×64=2048`，不能把生成主干上的稀疏块布局原样套过来。

36 层之后，LayerNorm 和投影把每行变成 `4×16×16×3=3072` 个像素数。剥掉追加 token，按原来的体素地址把像素块拼起来。完整视频会分时间段和空间 tile 解码，随后处理前部时间 padding、重叠区混合和尾部裁剪。默认启用的空间 tiling 也是公开输出路径的一部分。[36 层解码与像素拼装](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py#L369-L502) · [时间拼接](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py#L804-L853)

这一步解释了为什么看到成片中的局部损坏，还要保留解码前的潜变量。某一行的误差会先经过 decoder 的注意力和重叠区处理，之后才成为像素上的变化。将损坏直接归因于 DiT 中同一地址的某一个通道，会越过这些依赖。

## 左右声道怎样成为可以播放的声音？

音频行先还原为 `[左右声道,32,潜时间]`，再反归一化。两个声道被当作 batch 中的两个样本，使用同一套单声道 decoder 权重。入口 `1×1` 卷积将 32 通道映到 2,048 通道，BigVGAN 的前置卷积再映到 1,024。

后面有七级上采样，倍率依次为 `5、5、2、2、2、2、2`。每级先做转置卷积，再并行经过核大小 `3、7、11` 的三组 AMP 残差块，取其平均。每组中又按 dilation `1、3、5` 顺序做带抗混叠 SnakeBeta 激活的残差更新。七级输出通道依次为 `512、256、128、64、32、16、8`。最后的激活和卷积交出单通道波形，两份结果重新组合为立体声。

倍率之积为 800，所以 40 Hz 潜序列被展开成 32 kHz 波形。左右声道之间的关系已经由生成主干联合建模；这一解码路径本身逐声道使用同一函数。[官方音频配置](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/audio_vae/metadata.json) · [七级 BigVGAN](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3_audio.py#L389-L486) · [声道还原](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/decoders.py#L123-L126)

如果给的是参考录音，Ref2VA 还会执行音频 encoder：先从一个声道到 64 通道，再依次按 `2、4、4、5、5` 下采样，每级含 dilation `1、3、9` 的三个残差单元。尾部的因果注意力投影和 GeGLU 将 2,048 维改写到 32 维，参考路径取潜变量后验均值。当前的首帧生成任务直接为声音初始化噪声，因此这条参考编码支路在本次请求里不执行。[音频编码级与投影](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3_audio.py#L222-L386)

## 带着这张楼层图，重新定位稀疏化问题

现在选择一条音频到视频的边，就能同时说清楚它处于哪个去噪步、主干哪个 block、哪个注意力头、哪一对原生 token。剪掉它之后，本层的 softmax 分母与 value 读出都会变化；FFN 会处理改变后的残差，后面的 49 层或更少层继续重建 Q/K/V，采样器再把预测变化写入下一轮状态。

因此，保护跨模态边需要沿着实际传播路径观察。可先在同一固定输入上比对注意力读出和门控写回，接着查看下一层是否改变关键跨模态读取，最后跟到两个采样器和解码器。这里的楼层图提供可定位的干预位置；哪一层可以删除多少边，要由这些干预的结果决定。

一个适合自测的问题是：假如只需要最终视频，最后一次联合前向结束后，是否还必须执行音频采样器和音频解码器？从楼顶往回找依赖，视频速度已经计算完成，末次音频写回之后又没有下一轮联合前向。省去这两步可以保持所选视频路径。若提前一轮停止音频更新，下一次视频预测读取的音频就变旧了，必须重新验证效果。


逐模块字段与来源见 [H3 完整索引](assets/model_towers/h3_source_facts.json)。
