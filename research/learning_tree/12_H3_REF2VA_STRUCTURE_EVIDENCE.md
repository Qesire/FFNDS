# 第十二讲 · H3 Ref2VA：从执行图到真实行为的证据坐标

2026-12-20。接续 [05G 执行图](05G_H3_EXECUTION_MECHANISM_REVIEW.md)、[07B 整座模型](07B_H3_WHOLE_MODEL.md)、[08A 生命周期](08A_H3_CAUSAL_LIFECYCLE.md)、[10](10_H3_CAUSAL_RECEIVER_SPARSITY.md) 与 [11](11_H3_METHOD_CORE_AND_MODAL_GEOMETRY.md)。原讲义固定 Base FL2VA 单首帧；本篇独立展开 Ref2VA 多参考计算图及本团队公开的真实后缀证据。协作方非公开源码、实验数字、图谱及媒体保留于授权私有研究笔记，不复制至公共仓库。不提出新路由方法。

## 1. 原生身份与时钟：Ref2VA 不等于 FL2VA

固定 Diffusers [7e46c94](https://github.com/huggingface/diffusers/tree/7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9)（原讲义）与 [f53d552](https://github.com/huggingface/diffusers/tree/f53d552036a0d1bd5570782a39cd40cfabf112bc)（Ref2VA 对照）。核对两版本 before_denoise、transformer、denoise 的角色、位置、调制、层内写回和目标切片；结构相同不代表两份运行时逐位等价。

- FL2VA 首尾帧锚点与 Ref2VA 任意顺序参考是不同输入语义。同一参考图可有 VLM 上下文和 VAE 潜变量两份表示。
- 主干50层，56 heads，head_dim128，hidden5376，FFN inner14336；层间参数独立，层内共享算子。三种模型调制标签（visual/text/audio）、实际来源与 C/T 角色是三种分类。
- 每行同时记录 origin row、source、segment、modality tag、role、channel、原(τ,h,w)、timestep index。视频原 patch (1,2,2) 与后加路由 cube、物理 GPU tile 不同。
- 124 像素帧=17×7+5，视频 latent 帧数=5×7+2=37，不是简单除4。384×672 画布、空间压缩16、patch空间2，则37×12×21=9324目标视频行；24fps、40Hz音频每声道207行，立体声414。ragged块使用真实长度。
- Ref2VA 上下文 rotary 时间是原序列下标；参考图占一槽，独立参考音频按latent数推进，视频及其声音共享原点后按较长跨度推进，目标音画共用最终原点。视频时轴为5/3×(1,4,4,4,4)的周期累计，立体声用独立宽度极值。VLM视觉tag的上下文行不应当作VAE图像空间行。
- 模型时间t为clean-weight，x_t=t*x_clean+(1−t)*noise，sigma=1−t。video/audio schedule shift=12/3；视觉参考调制取max(t_video,noise_aug)，参考音频t=1，上下文跟视频t。因此固定参考latent不意味着全部条件调制固定。官方scheduler一阶、eta=0；只写目标latent，不跨调用携带整条主干hidden。

[布局](https://github.com/huggingface/diffusers/blob/f53d552036a0d1bd5570782a39cd40cfabf112bc/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py) · [帧数公式](https://github.com/huggingface/diffusers/blob/f53d552036a0d1bd5570782a39cd40cfabf112bc/src/diffusers/modular_pipelines/minimax_h3/modular_pipeline.py) · [scheduler](https://github.com/huggingface/diffusers/blob/f53d552036a0d1bd5570782a39cd40cfabf112bc/src/diffusers/schedulers/scheduling_minimax_h3.py) · [主干](https://github.com/huggingface/diffusers/blob/f53d552036a0d1bd5570782a39cd40cfabf112bc/src/diffusers/models/transformers/transformer_minimax_h3.py) · [目标写回](https://github.com/huggingface/diffusers/blob/f53d552036a0d1bd5570782a39cd40cfabf112bc/src/diffusers/modular_pipelines/minimax_h3/denoise.py)。

## 2. 沿执行图建立行为坐标

统一证据键=(checkpoint/config, request/seed, call/sigma, layer, head, source/query-role/key-role, original position, backend/precision)。沿原十二节点挂接，不增设模型算子。

| 计算位点 | 真实张量及依赖 | 行为证据对象 |
|---|---|---|
| inputs | 图文/参考媒体→conditioner/VAE，目标噪声 | 两份视觉表示；请求级资产 |
| patch | latent→原token | 非均匀时间、独立声道、ragged |
| positions | 行→位置/标签/调制 | C/T、来源与原坐标；物理地址独立 |
| project | 入口投影与refiner | 外部固定与层内条件动态 |
| modulate | RMS/Ada与逐行状态 | gate、模态、双噪声时钟 |
| qkv/qknorm | 每head Q/K/V | 幅度方向、head分工、跨步漂移 |
| rope | 原位置旋转 | 相对位置及位置-内容耦合 |
| scores | logits→路由→支持 | 真mass、池化、共享query、预算 |
| joint_softmax | 共同Z/U→head output | 组竞争、组内value、有限误差、谱 |
| residual_ffn | 多头→gated WO→FFN | 投影核、跨头作用、非线性 |
| layer relay | 当前出口→后继入口 | 自身残差、C↔T、真实多跳 |
| writeback | velocity→双scheduler→解码 | 末端活跃行、原始音画同步、全程成本 |

行为图须附source-pair、层/步、head、版本与分母，不能给每层先验赋单一语义。原生几何上的对角、音画共同时间、声道关联、全局锚列是独立观测对象；热图斜率需映回原坐标，不等于可直接裁掉非条带边。

## 3. C/T 计算容量与几何

attention 箭头 X→Y 表示 X-query 读 Y-key，信息写入反向。条件比例c=N_C/N，目标t=1−c。dense四象限对数份额c²、ct、tc、t²。豁免全部涉C边时可省上限t²；只编辑C query的范围是c。实际有效对必须按各head/层/call的mask乘实际query/key长度统计。

共同排列P时，Attn(PQ,PK,PV,PMPᵀ)=P Attn(Q,K,V,M)（实数）；位置、标签、调制及mask都随身份搬运。改变块共享的支持、池化value或修改位置才改变算子。不同精度归约需独立核验。post-RoPE mean只保证固定q下logit线性均值，不能代替指数均值；Jensen gap=log E exp s−E s≥0。不同来源在共同softmax后偏差可正可负。旋转前平均再使用质心位置通常丢失位置-内容联合关系；96旋转维/32直通维不等于语义切分。

## 4. 概率质量、值方向、实际写入与谱

p_j=exp(s_j)/Z，o=Σp_jv_j。源g质量α_g、组内均值μ_g，o=Σ_gα_gμ_g。删除质量e且保留非空时

$$
\Delta o=-\frac{\sum_{j\in D}p_j(v_j-o)}{1-e}.
$$

删除整来源g的幅度=α_g/(1−α_g)×||μ_g−o||，后者取决于模与夹角。质量、方向与实际写回是不同量。有符号变化允许相消；独立标量范数不保证最优组合。源内质量恢复也不补回value信息。

W_O∈R^{5376×7168}整体核维≥1792；单头5376×128可满列秩。实际 attention 写回变化为diag(g_A,i)W_OΔw_i，度量W_Oᵀdiag(g_A,i²)W_O含跨头项。静态逐头Gram不决定真实删块方向或时变gate。若W_OΔw_i=0，共同入口下整个后续状态保持（实数）；Jacobian核则只是一阶局部关系。给定仿射族z0+Uc，RMS归一化落于span(z0,U)，SwiGLU输出跨度未必保持。真实权重谱与动作可达性仍待实测。

QK logits、行归一化attention、C/T子矩阵、PV、WO写入与动作矩阵是不同谱对象。稳定秩||A||_F²/||A||_2²与95%能量秩不同；低稳定秩、低输出维或条带不能证明低秩替代有效。

## 5. 三种时间轴及动态中继

媒体时间、层深、去噪call分开。旧支持S在新状态的保留质量有精确界：

$$
|p_i^t(S)-p_i^0(S)|\le \tfrac12\|p_i^t-p_i^0\|_1 .
$$

它只约束质量，不保证value或hidden。support overlap、K/V跨步漂移、C层内更新、最终latent轨迹分别观察。

以J的行=输出角色、列=输入角色记块，两层目标响应含J_TT^(l+1)J_TT^l与J_TC^(l+1)J_CT^l。真实J含identity residual、门控、RMS、FFN及Q/K/V变化。粗attention转移矩阵不是完整残差图adjoint。在共同入口下改actor A而保留不相交reader R的全部行计算，逐行尾部保证Y_R及next-Q_R不变；固定读者下真实Z/U分区可加，归一化输出通常不可加，同一行的多head非线性尾部不可独立组合。旧窗口证书不跨入口自动继承。

官方最后一层C写出不再被目标scheduler消费，末层C的Q、Attention写回、WO/FFN可为死计算；入口C的K/V仍供T读取。终端性不是提前多层冻结的证明。跨步缓存、层内冻结、删除某象限边及物理移除token是不同干预。

## 6. 将已有真实证据挂回作用位点

旧10/11的actor是视频query，reader可为音频与条件；后来Ref2VA的条件actor/保护目标是另一作用域。保留合成定理，不以某一动作族的负结果否定所有变体，也不以单跳精确性证明质量或部署收益。

- [部署局部求值](https://github.com/Qesire/FFNDS/blob/3fa454b8dec01f628f507e0400d768832f9bb3e6/evidence/H3_DEPLOYED_SEARCH.md)：归约顺序与FFN row shape可翻转排序；修复后9216评分复现，4/4命中小菜单部署最优，局部搜索1.93–2.84×。共享投影比同批量原生尾部慢30%–31%。局部结果非生成加速。
- [真实后缀](https://github.com/Qesire/FFNDS/blob/376a56f4b18d45fabd17a01b12880b3354fe26cd/evidence/H3_OBSERVABILITY.md)：教师变化使451/1020非零动作收益符号反转；全部目标下一层最优也不能保证终端。教师残差e、动作位移δ满足损失差2eᵀWδ+δᵀWδ。保持与修复分开。
- [条件中继](https://github.com/Qesire/FFNDS/blob/376a56f4b18d45fabd17a01b12880b3354fe26cd/evidence/H3_CHAIN.md)：八窗、两来源、两seed、两层、16等成本动作、真实冻结M5后缀；相对mass的pooled audio/video平方velocity误差下降，write为13.96/6.37%，joint为12.62/2.57%，联合和独立组相加8/8同选。保留非目标变化仍可影响真实后缀，路径范数不是贡献百分比。低剂量有限菜单未显示重联合的新增价值，不证伪整个动作域。
- [后续在线执行合同](https://github.com/Qesire/FFNDS/blob/376a56f4b18d45fabd17a01b12880b3354fe26cd/tools/h3_author_compare/STRUCTURAL_RUNTIME_V1_1.md)：滞后构造、定价、探针等属于另一个实施选择，不是固定query定理要求。旧方法转为历史实验；结果细节按授权记录留存。

## 7. 计算容量与当前拆解审查

D=5376,A=7168,F=14336；每token层内主要线性FLOPs=8DA+6DF≈0.7707GFLOPs。若某行只提供K/V、不需要写出，则可消去4DA+6DF≈0.6166GFLOPs，描述作用域，不证明提前冻结合法。QK/PV每head有效token-pair约4d FLOPs，均匀密度ρ时总4AρN²。实际物理填充、路由、编译、搬运、Norm、卸载、编码/解码另计。masked dense算力、实际稀疏kernel、活动Attention、完整DiT和请求速度必须分别报告。

| 拆解维度 | 已有 | 仍缺真实知识 |
|---|---|---|
| 执行身份 | 12节点、全模型与生命周期；补Ref2VA | 真实请求逐行布局与运行收据 |
| 几何 | 原坐标、重排、三轴与双声道 | source-pair/head/depth行为与原坐标共定位 |
| 功能 | 有理响应、WO核、RMS与状态干预 | 真实权重谱、gate、值方向与有限动作关联 |
| 跨层/步 | 单跳严格条件、真实后缀 | 不同状态中间C/T动力学的实测覆盖 |
| 系统 | 可算FLOPs、局部核时间 | 同环境全程profile和质量—成本前沿 |
| 证据 | 静态、合成及公开真实后缀 | 以模型、任务、时间与指标限定授权外部实证 |

原结构骨架较完整，但从源码到真实行为的连接不充分；补充证据坐标而非堆叠新的候选算法。协作方的私有方法、统计、失败记录与原始图谱按同一节点组织于授权笔记；不在公开文本复制其内容。未进行新GPU实验、权重谱或生成测量。
