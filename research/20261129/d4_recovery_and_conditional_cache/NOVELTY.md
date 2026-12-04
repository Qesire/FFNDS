# 新候选与已有机制的关系

核查日期：2026-11-29。范围是本轮两个具体构造，不宣称穷尽全部文献或完成首创性证明。

| 对象 | 已有操作 | 与本轮构造的关系 |
|---|---|---|
| SparsePR v2 | 当步 sparse output、原生 probes、affine residual fitting；原论文 v2 §4.2/A.3 与本项目 11-27 公式审计 | 共享探针恢复组件。候选 A 另分离历史压缩缺陷与原底座残差；候选 B 编码跨步 C 并复用历史 A，不把 affine fit 本身登记为新原理 |
| ERQ / Aqer | 把 activation quantization error reduction 写为 ridge 问题，并更新全精度权重；随后处理权重量化 | 共享误差最小化与 ridge 工具。本轮保持模型权重，在当前 low hit 调整缓存恢复系数与历史表示 |
| ResCom | 从 activation rounding residual 预测 layer-output error，用输出相关 reduced-rank regression 拟合附加分支 | 显式缺陷包含丢失信息是共享认识。本轮 A 使用少量历史 C_P 与当前 native probes，两个残差分开正则、联合 PRESS、同一 X 读出；不保存全 token 舍入残差或新增独立全行补偿分支 |
| 经典条件投影与低秩逼近 | 对已知特征残差化，Schur 补/POD/SVD；条件编码 | 候选 B 的数学组件。具体结构在于复用现有 A31、拟合实际 BF16 码字缺陷并保留原恢复与 cast 边界 |

## 原始来源与实际阅读范围

- [SparsePR 官方项目页](https://pardistaghavi.github.io/SparsePR-website/)：本轮读取 Method 与作者说明；[v2 论文](https://arxiv.org/abs/2608.18484v2) §4.2/A.3 的细节沿用本项目已固定的 [11-27 原始审计](https://github.com/Qesire/FFNDS/blob/d415e5ac091d982a891c116f004be64c597f72ad/research/20261124/attention_wide8192/results/joint39/analysis_20261127/sparsepr_overlap/primary/SPARSEPR_PRIMARY_AUDIT.md)。本轮 arXiv HTML/PDF 直接读取失败，未声称重读到新的未访问内容。
- [ERQ 原始会议页面](https://proceedings.mlr.press/v235/zhong24a.html)：本轮读取作者摘要与 Aqer/Wqer 操作定义。未把细粒度实现或额外消融作为本轮已读证据。
- [ResCom 原始预印本记录](https://arxiv.org/abs/2610.35955)、[作者仓库](https://github.com/Logistic0825/ResCom)：本轮读取索引摘要与 README 的输入 d=x−Q(x)、低秩输出分支、冻结原权重和成本定义。未对其全部代码或实验作独立复现。

## 可以提出的贡献命题

候选 A：在短步视频模型的历史缓存中，已知存储缺陷和原有恢复残差具有不同的信息条件，独立正则加联合风险可利用这一差别，同时保持一次全行读出。该命题需要相同码字、相同当前输入、相同教师、不同估计器的 H/尾部和闭环对照。

候选 B：已有历史特征包含可用于解码的条件信息；把码字预算分配给条件创新，可以减少额外状态。该命题需要真实条件谱、同预算独立表示、相同部署舍入与完整构建/命中成本对照。

现阶段结论为“本框架中新构造、数学和 CPU 参考已建立”；真实效果与领域级新颖性继续由上述有区分力证据约束。

## 本轮续推：闭式强度与等价码字

新恢复器固定原 alpha，只沿 `Gamma_r+eta*Gamma_q` 选择 eta。其数学实质可视为相同原底座下两个端点预测的受约束组合，权重由联合留一预测误差闭式获得。[Breiman, Stacked Regressions (1996), 原文](https://statistics.berkeley.edu/sites/default/files/tech-reports/367.pdf) 第 1 节已经建立用交叉验证预测和约束最小二乘组合预测器的思想；本轮实际读取了作者原文第 1 节。交叉验证混合本身按已有工具归属。

本轮具体结构在于：原误差和追加存储误差来自两种在线可见信息，码字和精确历史 P 可以同时保留；只缩放后者的恢复系数，保持既有 P 原生查询和一次全行读出，并由固定 decoded 底座推出正确联合留一目标。它把已有两个部署接口连成可计算候选，不能由此声称一般 stacking 的新原理或已取得视频收益。[完整推导](CONTINUATION.md)

条件解码的 `(Z,M)->(Z-AT,M+TU^T)` 是直接的矩阵分配律恒等式。新研究问题是选择哪种等价实数表示去量化，以及是否值得相应的两阶段锚点构建；不是将这个恒等式本身登记为新定理。[等价表示证书](conditional_gauge/GAUGE.md)

本轮重新读取 [SparsePR 作者项目页](https://pardistaghavi.github.io/SparsePR-website/) 的 Method，确认其当前调用的精确 probe 和残差重构；重新读取 [ERQ 的 PMLR 原始页面](https://proceedings.mlr.press/v235/zhong24a.html)，确认 Aqer 的 ridge/权重更新机制。以上来源支持组件归属，本轮未重新完整审查 SparsePR v2 全代码或以其性能作为本项目实测。
