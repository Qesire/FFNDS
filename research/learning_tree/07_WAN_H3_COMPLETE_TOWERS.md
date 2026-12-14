# Wan 与 H3 全模型逐层讲义

更新：2026-12-14。证据范围：固定源码结构、张量形状与依赖推导。

红车还在路灯左边。第一张照片、提示词和初始噪声已经准备好。现在暂停采样器，只追踪其中一次前向：车头所在的那一行怎样从入口走到预测速度？H3 还多了一段声音——车头经过灯杆时，喇叭应该恰好响起。

前两讲解释了照片怎样进来，以及为什么生成需要多次修订。此前各讲又拆开了自注意力、文本读取和 FFN。这里把这些房间放回整座楼：进入主干前有哪些附楼，每层读取哪个版本的状态，最后的输出又怎样回到下一轮入口。

## 先确定这座楼究竟有多少层

Wan2.2 I2V A14B 有高噪声和低噪声两套专家，每套各 40 个 block。本次前向选定一套后，从 block 0 走到 block 39。H3 FL2VA 的主干有 50 个 block，从 block 0 走到 block 49，入口另有两层条件精炼。[Wan 官方配置](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/configs/wan_i2v_A14B.py) · [Wan 专家选择](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/image2video.py) · [H3 官方配置](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/transformer/config.json)

图中一层对应一个完整 Transformer block。打开一层，才能继续看到归一化、投影、读取和写回。层号从零计，显示的楼层从一计。各层形状通常相同，参数各自独立。源代码能确定计算顺序；“这一层专门认车头”需要真实模型的观察与干预才能成立。

互动楼层图位于 SeetheTruth 的 [wan-h3-tower 讲义](https://github.com/Qesire/SeetheTruth/blob/feat/research-portal-paper-detail/portal/src/notes/wan-h3-tower.mdx)。离线讲义以相同数据展开。

先在 H3 选择 block 0，打开“在同一分母中读取各模态”。保持模型不变，跳到 block 49，观察它的离塔路径。再换成 Wan：第 40 层后接输出头和采样器，下一轮按噪声选择专家，重新从入口进来。切换专家时，图中的参数路径会随之改变。

## 每走高一层，究竟发生了什么变化？

给车头行写上三个坐标：去噪步 $k$、层号 $\ell$、原 token 身份 $i$。在固定本步状态与几何的条件下，记进入第 $\ell$ 层的整份隐藏状态为 $r_k^{(\ell)}$，则

$$
r_k^{(\ell+1)}=F_{\theta_{e,\ell}}\!\left(r_k^{(\ell)};c,t_k,p\right).
$$

Wan 的 $e$ 指这次选中的专家；H3 这里使用单套主干。$c$ 是条件，$p$ 保留原位置及角色索引。走高一层时，当前状态已经变了，执行函数也换成下一层自己的参数。换一个去噪步时，通常再次使用同一批层参数，但输入 latent 和时间改变；Wan 跨噪声边界时还会换专家。

输出头把顶层状态读成速度，采样器再更新目标：

$$
v_k=H_{\theta_e}(r_k^{(L)},t_k),\qquad
x_{k+1}=\operatorname{Step}(x_k,v_k,t_k,t_{k+1}).
$$

下一轮入口为 $r_{k+1}^{(0)}=E_{\theta_{e'}}(x_{k+1},c,t_{k+1},p)$。**跨去噪步接力的是目标 latent；上一轮顶层的隐藏矩阵完成读出后，并不直接接到下一轮 block 0。** H3 的视频与音频各有目标状态，使用联合前向给出的预测分别更新。[Wan 采样循环](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/image2video.py) · [H3 写回](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/denoise.py)

## 车头在哪一层第一次读到文字或声音？

固定当前 latent、输入网格和 token 布局，只比较当前条件内容。Wan 的首层自注意力 Q/K/V 来自视频入口，还没经本次文本 cross-attention。等自注意力写回之后，这一层才用新的视频查询去读文字。文字随后进入 FFN，也进入下一层的视频 Q/K/V。若从相同噪声开始整条重跑，早先采样步写进 latent 的文字影响还会从入口回来；这与固定当前 latent 的比较采用不同条件。

H3 把条件、视频和声音放在同一次联合 attention 中。首层视频 Query 的内容仍由它自己的入口行产生，但它从这一层起就能读取声音与条件的 Key/Value。因此，模态第一次相遇的位置提前了。[Wan block 顺序](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/model.py) · [H3 block 顺序](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/transformers/transformer_minimax_h3.py)

这个判断固定了 token 布局。若提示词长度改变，原位置生成规则也可能改变媒体段的坐标偏移，比较时还要追踪 position_ids 这条路径。

现在只改 H3 某一层喇叭行的 FFN 输出。车头行要等到下一层联合 attention，才有机会读到这次改动。一个 attention 内的所有 Query 同时读取旧 K/V，不能先让喇叭行写完，再让车头行在同一个 attention 里读新声音。最后一层的音频 FFN 写回，则先经过音频头和采样器，下一轮才可能再次影响视频。这条路径决定了跨模态稀疏应该在哪一层、哪一个边界观察效果。

## 主塔之外，还有哪些真正参与计算的楼？



| 层栈 | 完整范围 | 它读取什么 | 何时执行 |
| --- | --- | --- | --- |
| Wan 文本编码 | UMT5 encoder 0—23 | 提示词 token | 请求准备时；原版正负提示分别编码 |
| Wan 视频 VAE 编码 | 4 个分辨率 stage 与中间块 | 首帧加零帧的条件视频 | 请求准备时 |
| Wan 去噪主干 | 高噪声 0—39；低噪声 0—39 | 当前目标、固定条件、时间 | 每次前向进入所选专家；CFG 分支另计 |
| Wan 视频 VAE 解码 | 中间块与 4 个上采样 stage | 最终 16 通道 latent | 结束去噪后，按时间 cache 分段 |
| H3 条件视觉栈 | Qwen3-VL vision 0—26 | 关键帧图像 patch | 存在关键帧时，请求准备阶段 |
| H3 条件语言栈 | Qwen3-VL language 0—63 | 图文条件序列 | 此实现执行全栈，取 block 49 后的隐藏态 |
| H3 条件精炼 | refiner 0、1 | 5120→5376 维条件行 | 当前实现每次主干前向重做 |
| H3 去噪主干 | joint block 0—49 | 条件、视频、音频的共享序列 | 每次去噪前向 |
| H3 视频 VAE 编码 | 6 个 causal CNN stage | 条件关键帧或视频 | 请求需要视觉条件时 |
| H3 视频 VAE 解码 | ViT block 0—35 | 最终 24 通道 latent | 每个时空解码分块运行一遍 |
| H3 音频 VAE | 5 级编码、7 级解码 | mono waveform / 32 维 latent | 参考音频用编码支路；生成结束后分别解码左右声道 |



[Wan UMT5](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/t5.py) · [Wan VAE](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/modules/vae2_1.py) · [H3 条件编码配置](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/text_encoder/config.json) · [H3 条件取层逻辑](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/encoders.py) · [H3 视频解码配置](https://github.com/MiniMax-AI/MiniMax-H3/blob/199b7d0e1fd95e7b3eafa8c15eca692534142427/FL2VA/video_vae/source/config.json) · [H3 音频 VAE](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3_audio.py)

这些层栈有分支，也有循环。把它们的层数直接相加，会掩盖条件旁路、取层位置与反复执行的边界。下面两章沿实际数据传递依次进入各座附楼，并把内部每个 stage 和重复 block 展开。

## 沿一条完整路线继续读

去噪步数还决定这座楼要走几遍。官方 Wan I2V 的默认 40 步、每步正负条件各一次前向，对应 80 次主塔调用，共执行 3200 个 block。前两讲固定的四步蒸馏实例关闭显式 CFG，对应 4 次主塔调用、160 个 block。两者各自选择高低噪声专家，不能只用同一个“40”比较工作量。[官方推理默认值](https://github.com/Wan-Video/Wan2.2/blob/1ea34ff48f87168174e12956e200b1d908b1c5ff/wan/configs/wan_i2v_A14B.py) · [四步实例与输入依赖](01_INPUT_BRANCHES.md)

H3 这里的 FL2VA 检查点经过 guidance distillation，固定端口没有额外无条件分支。若使用 $K$ 次去噪前向，生成主干执行 $50K$ 个 block，两层 refiner 执行 $2K$ 个 block；最终 36 层解码器的调用次数则由解码分块决定。这些是算子调用计数，实际耗时还受每层行数、数据类型和执行内核影响。[H3 条件入口对 guidance 的说明](https://github.com/huggingface/diffusers/blob/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9/src/diffusers/modular_pipelines/minimax_h3/encoders.py)

先读 [Wan：从照片走完 40 层，再返回采样器](07A_WAN_WHOLE_MODEL.md)。这里保留前两讲的红车场景，同时把官方 40 步配置与已有四步蒸馏实例分开。

再读 [H3：声音与画面怎样走完 50 层](07B_H3_WHOLE_MODEL.md)。它继续追踪图文编码、两个 refiner、全部 joint blocks、分模态输出和解码器。各附楼带有可逐层展开的参数索引。

若要接着研究稀疏，回到 [执行机制与原生几何](05G_H3_EXECUTION_MECHANISM_REVIEW.md)。在高楼图上选定“采样步、层、算子、原 token”之后，再讨论删除哪条边、摘要替代哪次读取，以及误差会通过哪些层到达最终音画。

## 本轮资料与完成边界

- [Wan 完整续讲](07A_WAN_WHOLE_MODEL.md)：第七至十一讲，逐层主干、原几何、head、采样、UMT5 和 VAE。
- [H3 完整续讲](07B_H3_WHOLE_MODEL.md)：图文条件、两个 refiner、50 层主干、双模态写回及全部解码支路。
- [Wan 逐层来源数据](assets/model_towers/wan_source_facts.json)：两专家共 80 个参数实例、24 个文本层、46 个 VAE 执行条目。
- [H3 逐层来源数据](assets/model_towers/h3_source_facts.json)：27/64 层条件栈、50 层主干、2 层精炼及 36 层视频解码栈。

当前完成源码结构与执行闭环。每层的真实语义作用、稀疏容忍度和音画质量仍应绑定具体输入、权重与干预结果。本轮没有提交新 GPU 作业。
