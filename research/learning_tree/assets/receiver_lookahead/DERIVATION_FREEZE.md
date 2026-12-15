# 从 H3 原计算图得到的接收者前视推导

日期：2026-12-15。此记录在本轮针对性文献查新前写成。

来源：Diffusers 7e46c94ca85d119eb3a05764df4a0d5cf12bbbf9 的 transformer_minimax_h3.py。固定层入口 X_l、原 norm/AdaLN、原 RoPE、各参数和模态索引。将全部query分成受保护S行与近似V行，只近似VV子块。

1. S行读取全部旧K/V，WO、gate、RMSNorm和FFN都逐行执行；故S_{l+1}可独立于V_{l+1}先完成，且对当前共同入口精确。可随后计算真实Q_S^{l+1}与K/V_S^{l+1}。这不是完整dense轨迹保证。
2. V的每个当前query行输出只依赖旧K/V；任意一个query块可以独立补齐其缺失VV读取，经原FFN得到其局部dense真值。不会改变尚未补齐的其他V行或S_{l+1}。
3. 在下一层固定实际Q_S下，各V行对Z/U的贡献是可加的。补齐当前V行j得到下一层原K/V的(k_j*,v_j*)，产生可精确计算的Δz_aj=exp(q_a k_j*/sqrt(d))−exp(q_a k_j0/sqrt(d))、Δu_aj=exp(l*)v_j*−exp(l0)v_j0。
4. 任意已补齐行集合T都满足Z_T=Z_0+Σ_TΔz、U_T=U_0+Σ_TΔu，故o_T−o_0=(Σ_TΔu−o_0Σ_TΔz)/(Z_0+Σ_TΔz)。在归一化前相加，包含key与value的有限变化，无JVP近似。
5. 全部V行补齐后的下一层S读取因此有按行查询的局部dense参照：Z*=Z0+Σ_VΔz，U*=U0+Σ_VΔu。采样行或query块的已知概率可估计整个缺陷和，但Z/U无偏不意味着输出比值无偏，差分估计还需处理负分母。确定性局部补全与统计通信恢复是两种不同算法。
6. 接收者误差按原WO列块、gate及模态观测分配预算；当前attention质量或当前行误差不必等于下一层通信误差。实际收益要包含S先算、旧KV驻留、重复FFN/nextKV和统计修补。原模态几何仅用于分组/搬运，原row_id与position_ids始终不变。

待解决的问题：廉价且可靠的query块选择、未观察尾部的统计误差、两个任务输出的长期共同质量、峰值显存与GPUkernel拆分开销。无低秩假设、无相位均值、无未来dense激活作在线输入。
