# Wan 机制学习 · 阶段回顾（2026-12-11）

> 本文保留 G13/G14 入口时的判断。后续进度见[第四讲 · 自注意力与门控写回](04_SELF_ATTENTION.md)。

**认知主线由真实计算流程决定；信息依赖是每个节点的分析视角；研究机会和文献是挂接分枝。** 本轮收口在第一层 LN/AdaLN 与 QKV 入口。下一次学习按原顺序从这里继续，Attention 内部、FFN 内部、跨层/跨步及历史实验全量归纳仍待后续。独立 [研究队列](RESEARCH_PRIORITY_QUEUE.md) 不改变该顺序。[机制位点—文献—效果矩阵](MECHANISM_LITERATURE_MATRIX.md) 提供当前引用证据和口径，按实际执行节点连接文献，不替代学习主线；原[文献清查](LITERATURE_AUDIT_20261211.md)保留。

## 0. 两条计算轴

模型的一次前向：输入条件准备 → patch/text/time embedding → 40×Block → head/unpatchify → flow；生成外循环：选择专家与时间 → DiT → scheduler 更新 latent → 重复 → VAE decode。视频时间 tau、生成噪声坐标 sigma、层 ell、专家 e 分别建模。先读输入，再理解外循环为何反复调用 DiT，随后沿一次前向进入内部。三次归一化与残差旁路按实际源码定位，而不是抽象成串行 FFN。
原生图 [G0–G6 固定提交](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/docs/98_端到端计算图与证据注解_20261025.md)。

## 1. 输入构造（已学习，G00/G03）

详见 [第一讲](01_INPUT_BRANCHES.md)。RGB 3×81×464×832 = 93,809,664 标量（更正早期数字），Wan VAE 压缩后为16×21×58×104 = 2,026,752 标量（约46.3倍标量数压缩）。因果 VAE 首帧单独编码，F=4n+1 时 f=(F-1)/4+1。VAE 特征不是视频缩放。
T2V 初始化噪声 x~N(0,I) 在目标 latent 形状。文本 tokenizer+UMT5 生成 L×4096（通常 L≤512），不是一个词句向量。I2V 独立噪声与 y=[M,z_I] concat：首帧+其余零像素帧经 VAE 得16通道，Mask 重排4通道。I2V 36通道输入、16输出；T2V 16输入、16输出。Wan2.2 A14B 此路径不使用 Wan2.1 独立 CLIP image attention；版本 TI2V-5B 等另有路径。
信息：图像/文本/Mask/网格固定；噪声/latent 在线演化；专家与调度提前已知。已编码条件通常在循环前准备。
从此节点派生 R01（静态条件/Mask）、R05（VAE/token计算域）、R02a（文本投影与KV生命周期），见[机会索引](RESEARCH_OPPORTUNITIES.md)。

## 2. 生成动力学（已学习，G01/G02/G07–G10）

详见 [第二讲](02_FLOW_MATCHING_AND_SAMPLING.md)。线性 flow convention x_sigma=(1-sigma)z+sigma eps，监督 v=eps-z；平方损失最优边缘速度 E[eps-z|x,sigma,c]。学习的是条件速度场，训练配对直线不等于实际积分轨迹直线。Euler 更新 x_{k+1}=x_k-h_k v_k，h_k=sigma_k-sigma_next。干净端点估计 x-sigma*v，噪声端点估计 x+(1-sigma)*v；固定源的 LightX2V 先减 sigma*v、再加 sigma_next*v、最后 cast，代数等价不等于位一致。
原模型 O：通常多步，有显式CFG时 v=v_null+w(v_cond-v_null)，一时刻两次前向。D：FFNDS 的冻结四步蒸馏 D4，HHLL，40层/专家，禁显式CFG；权重/训练与 O 不同。S：在 D 上近似算子，比较需固定同源、seed、调度、精度。40步只是已研究 O 示例，不是所有 Wan 的固定配置。
四步配置索引1000/750/500/250、shift5：实际sigma1/.9375/.833333313/.625→0；h=.0625/.104166687/.208333313/.625。固定输入 flow 偏差的末步直接更新系数为首步10倍、第二步约6倍。真实终端误差还包括后缀传播。
P/N 精确实数差分：d_k=x_k^S-x_k^D，P_k=d_k-h_k[v_D(x_k^S)-v_D(x_k^D)]，N_k=-h_k[v_S(x_k^S)-v_D(x_k^S)]。d_next=P+N，交叉项2<P,N> 可抵消或增强。后缀线性化 A_k=I-h_k J_xv_D，d_K≈-sum A_{K-1}…A_{k+1}h_k e_k。带缓存候选还需跟踪其历史状态。
研究枝 R07（预算）、R08（闭环）、R09（CFG）。[AutoTarget](https://arxiv.org/abs/2610.03577) 新清查直接覆盖 solver-aware 缓存目标及端点等价；不要把这部分视作尚无人研究的创新。

## 3. DiT 入口（已学习，G03）

A14B 每个专家40块，d=5120、40头×128、FFN宽13824；I2V patch=(1,2,2)，N=21×29×52=31668。动态 patch宽64、条件patch宽64、mask原宽16。单首帧 mask 为每行一个指示值重复16次。I2V token 在实数中可写 r=B xi，xi=[x;z_I;m;1] 130维，任意mask用145维，T2V 65维。特征坐标缩减不改变N。
固定专家、固定条件：R_t=X_t W_x^T+S_I，delta_R=delta_X W_x^T。跨步差分秩≤64，列式每token变化位于动态投影的像空间。连接外循环：delta_X=-h_k patch(v_k)，同专家 delta_R=-h_k patch(v_k) W_x^T。跨专家权重切换额外产生参数变化项；后续非线性/位置相关旋转不能继承入口秩界。
文本通过text MLP，再进入每层 cross K/V；时间256正弦+MLP+6×d调制；位置grid和 RoPE 频率可缓存。固定 LightX2V pre_infer 已缓存 cos_sin、标量时间直接处理；text embedding 和 cross K/V 在固定上游源码内重复计算，实际 wrapper 仍待 profile。
研究枝 R01、R02a、R03、R04、R10。

## 4. 第一个 Block 的基本结构（已定位，停在 G13/G14 入口）

详见[信息依赖方法及推导](03_INFORMATION_DEPENDENCY.md)。每层共享时间投影与层专属调制相加为 SA/FFN 的 shift/scale/gate。执行：
n1=LN1(r), u1=(1+s_sa)⊙n1+b_sa;
r1=r+g_sa⊙SA(u1;P);
r2=r1+CA(LN3(r1),K(C),V(C));
n2=LN2(r2), u2=(1+s_ffn)⊙n2+b_ffn;
r3=r2+g_ffn⊙FFN(u2)。
norm1/norm2 无可学习仿射，norm3 在配置启用时有仿射。Cross-attn 无独立时间 gate，其 residual 加法在 FFN norm2 之前。FFN 时间影响由u2与外部gate传入，W1/W2/GELU 在固定层和专家构成固定非线性函数。精确量化/smooth/cast 边界由后续 FFN 学习展开。

### LN 的来源交互
r=Ax+c，H=I-11^T/d。LN(r)=(HAx+Hc)/sqrt((||HAx||²+2<HAx,Hc>+||Hc||²)/d+eps)。静态条件虽固定，归一化交叉项随x变动。r=Bxi时 G=B^THB/d，LN=HBxi/sqrt(xi^TGxi+eps)。实数下逐位置标量保持特征子空间，非线性下游再检查。

### AdaLN 的精确有限差分
u=(1+s)⊙n+b。delta_u=(1+s0)⊙delta_n+delta_s⊙n0+delta_b+delta_s⊙delta_n；时间项提前已知/历史可见，状态与交互项依赖在线信息。gate写入 delta(g⊙y)=g1⊙delta_y+delta_g⊙y0。
这是 R03c 与 R04 的共同机制。TeaCache 已用调制输入变化代理；必须比较显式来源分解的增量价值。

### R10 已推导但暂不展开
Wtilde_L=W_L diag(1+s)HB，btilde_L=W_L b_shift+b_L，L=Q/K/V。l_p=Wtilde_L xi_p/sqrt(xi_p^TGxi_p+eps)+btilde_L。原生 residual、Q/K RMSNorm、RoPE、注意力与后续层仍执行。
本轮独立用 NumPy FP64 重算：N=37,d=96,r=13,default_rng(42)，B/std sqrt(r),W/std sqrt(d)，eps1e-6，三投影最大绝对误差4.4408920985e-15，relative L2 4.1185682954e-16。复核代码见下方。此前数字来自旧记录，现以本轮可复现脚本为准。未测试 BF16 及真实权重。
```python
import numpy as np
rng = np.random.default_rng(42)
n,d,r = 37,96,13
B = rng.standard_normal((d,r))/np.sqrt(r)
xi = rng.standard_normal((n,r))
W = rng.standard_normal((3,d,d))/np.sqrt(d)
s,b,bq = rng.standard_normal(d),rng.standard_normal(d),rng.standard_normal((3,d))
x = xi@B.T
xc = x-x.mean(axis=-1,keepdims=True)
u = xc/np.sqrt((xc**2).mean(axis=-1,keepdims=True)+1e-6)*(1+s)+b
y = np.einsum("nd,hkd->hnk",u,W)+bq[:,None,:]
HB = B-B.mean(axis=0,keepdims=True)
G = HB.T@HB/d
den = np.sqrt(np.einsum("ni,ij,nj->n",xi,G,xi)+1e-6)
z = np.einsum("nr,hkr->hnk",xi,W@((1+s)[:,None]*HB))/den[None,:,None]+(W@b+bq)[:,None,:]
print(np.max(np.abs(y-z)),np.linalg.norm(y-z)/np.linalg.norm(y))
```

## 5. 统一计算口径，避免局部指标主导

以 N=31668,d=5120,m=13824,L=512，full self-attn，单前向40层、一个专家。只统计主矩阵乘法，不含 bias、norm、softmax、GELU、VAE、cache/通信/调度：
每层 FFN=2Ndm，SA=4Nd²+2N²d，CA=2Nd²+2Ld²+2NLd；总计约797.039T MAC/前向。FFN179.314T，约22.5%该分母。真实 kernel/墙钟可能因内存和融合完全不同。
- R01b 单次命中静态投影12.971G MAC，四步两个命中约25.94G；相对全四步FFN0.0036%，相对全四步上述主MAC0.00081%；缓存309.26MiB/专家。
- R02a L512 时每命中全层K/V约1.074T MAC，两个命中占四步上述主MAC约0.0674%，缓存400MiB/专家（分时）；实际文本长度/缓存已有情况需核对。text MLP省量另计。
- R10 block0 QKV 2.490T→0.0632T（39.38×局部主投影），原覆盖仅约0.3125%单前向总主MAC；计折叠/Gram/在线二次型后静态估算约0.303%减量。权重折叠可按时间类提前准备，保留旁路。实际墙钟待测；理论价值在于可扩展到更深层而非单层速度。
- R05 token 比例rho时，逐行模块MAC∝rho，full self-attn QK/AV∝rho²；恢复、额外处理和训练成本计入。计算覆盖大，风险及工程规模也大。
- R03a 标量 time 处理、R03b RoPE 已见固定上游优化，不能再次算入部署增益。

## 6. 既有研究证据归位（当前只作索引）

[当前接手说明](../agent_protocol/CURRENT_CONTEXT_PACKET.md)：wide8192 两专家各先dense锚点后64点联合读出，三来源六配对 A100 41.532→39.440s（-5.04%），开发来源而非独立泛化。INT8缓存变体十片同卡37.900→37.935s，单独运行峰值47.57→32.77GiB（不同运行但同方法比较口径见原报告）。这些记录归 R04/R08 表示、响应与成本。
[发现图谱](../EXPERIMENT_FINDINGS_ATLAS.md)：去逐位置锚点三片模糊（两版本有多处差异）；64→96→128 局部误差改善，成片运动/纹理有得有失；轮换布局未保证小动作恢复。归 R06/R08，强调当前层、位置和方向而非单纯增加覆盖。
[严格复现报告](../../reports/20261117/ffnds_strict_reproduction/README.md)、[逐源质量](../../reports/20261117/ffnds_strict_reproduction/QUALITY_AND_COST.md)：DEV11，seed42，ICC/CD及 Chipmunk/Q1r2/Global-P64/Dense 五臂；运动幅度、主体、纹理与计算不同，不能将局部低误差当成成片成功。归 R04/R06/R08。
[历史 UB1](https://github.com/Qesire/FFNDS/blob/22d60b645e070ed528b3b435ec0cbe4b26467108/docs/28_固定步间计算预算对照.md)：25/50/50/75%静态步宽，原20开发基准1.546×完整FFN，来源分离补充 imaging下降3.166%。归R07，固定预算有先例但非普遍质量保证。
旧完整发现谱系及 G19/G20/量化等留到主线对应算子之后细读，避免把尚未学习的历史方法硬塞进当前总结。

## 7. 学习恢复点与约束

已建立从原始输入、外循环到第一层 QKV 入口的数学对象。恢复学习时从 LN/AdaLN 的信息保留/变换开始，接 QKV、Q/K RMSNorm 与3D RoPE，再到 attention内部，按原 G1/G2 逐层推进。每个节点用「对象与轴→实际执行→依赖及交互→可利用性质→研究机会/文献」收束，不因候选优先级跳过机制。当前停止，不启动 GPU，不推进新方法；[队列](RESEARCH_PRIORITY_QUEUE.md) 为待研究顺序，不是任务授权。
