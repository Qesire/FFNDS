# 四步恢复器的最小接入：分开读取解码值与精确探针历史

审查对象为 `research/attention-wide8192-plan-20261124` 的固定提交 `541ce42a51202d532dd960348d8339cda8d45819`。本目录补充源码审查与 NumPy CPU 接口证书；归档 `runtime/source/` 字节保持原样。这里没有执行 PyTorch/CUDA、Wan forward 或学校作业。

## 1. 已有接口在新恢复器中会丢失什么

实际接口分为三处：

| 源码 | 实际行为 | 新恢复器需要的区别 |
|---|---|---|
| `runtime/source/d4_codec.py::encode` | `sidecar=True` 保存原 BF16 `C.index_select(1,P)` | 这 25 MiB/40 层的精确历史可以继续保存 |
| `runtime/source/d4_codec.py::EncodedHistory.decode` | 解码所有行后，只要 `probe_history` 非空，就向 P 行写回精确 C_P | 写回会消去要测量的解码缺陷；新恢复必须先取得未经此写回的解码 C_P |
| `runtime/source/attention_mass_centered_low.py::approximate` | 从底座 P 构造当前 ridge target；最后向输出 P 写回当前 native teacher | 最终 native 覆写仍然保留；它与缓存解码时的精确历史覆写发生在不同位置 |

因此直接以 `encode(..., sidecar=True)` 包装现有 decoded 运行，并沿用 `history.decode(P)`，不能实现双源恢复。它会得到

\[
q_P=(C_P-\widehat C_P)D/\mathrm{scale}_r=0,
\]

因为此时变量 `decoded_C_P` 已经被改成精确 C_P。该行为符合原 sidecar 方法的定义，问题出在将这个旧接口用于新的估计目标。

所需状态是 **一码字、一个精确 sidecar、两种独立读值**：`decoded_C_P` 始终来自码字，`exact_C_P` 始终来自锚点 sidecar。保留 sidecar 和是否用它替换解码器 P，是两个不同的操作。

## 2. 最小明确接口

给旧 decoder 增加一个显式开关即可保留原调用兼容性：

```diff
-    def decode(self, probes):
+    def decode(self, probes, *, restore_probes=True):
         # 原 INT8 或 C64 解码，保持原有 dtype/cast 次序
-        if self.probe_history is not None:
+        if restore_probes and self.probe_history is not None:
             result.index_copy_(1, probes, self.probe_history)
         return result
```

新恢复器的固定调用为：

```python
history = encode(c, online.probes, sidecar=True, basis=basis)
decoded_c = history.decode(online.probes, restore_probes=False)
decoded_c_p = decoded_c.index_select(1, online.probes)
exact_c_p = history.probe_history
```

另一个清晰 API 是 `decode_raw()` 与 `read_exact_probes()`；二者不进行彼此覆盖。首版只需完成一种接口。上述 diff 是接入建议，未应用到冻结源码，也未宣称已接入 GPU。

P 的次序来自 `online.probes`，不能排序后忘记恢复生产顺序。当前缓存轴为 **head×token×channel**，P gather 使用轴 1；输出在 transpose 后为 **token×head×channel**，最终 native 覆写使用轴 0。

## 3. 固定 alpha、闭式强度 eta 的恢复位置

先沿原函数得到 `selected`、`X=[1,BF16(phi_current)-A31]`、当前全 V 的 `mean/sigma`，以及当前 P 的全 key native teacher。该 teacher 使用本次 q_P、全部 k/v，不从其他候选轨迹借用。

令当前可见的两个 P 底座为

\[
B_P^{\rm exact}=Q_P+C_PD,\quad
B_P^{\rm dec}=Q_P+\widehat C_PD,
\quad Q=(1-\rho)S+\rho\mu.
\]

分别计算

\[
r_P=(Y_P-B_P^{\rm exact})/s_r,\qquad
q_P=(C_P-\widehat C_P)D/s_r.
\]

`r` 包含原方法的全部底座残差，不能解释为仅由跨步变化产生的误差。`q` 是此时可观测的缓存缺陷，当前 D 在 hit 才取得，因此锚点不能提前保存已经乘上当前 D 的 q。

使用同一个 Gram 和固定原 alpha=6.4：

\[
G=X_P^\top X_P+6.4I_{32},\qquad
G[\Gamma_r,\Gamma_q]=X_P^\top[r_P,q_P].
\]

一次小矩阵分解处理两个右端，选择 eta 后合并 `Gamma=Gamma_r+eta*Gamma_q`。全 token 仍只执行一次 `X @ Gamma`，随后按原顺序做输出 cast 与 native P 覆写。截距也按原方法受 6.4 惩罚。

固定 decoded 底座后，留出 P 行 i 的评分必须为

\[
e_i(\eta)=r_i+q_i-f_{-i}(r)_i-\eta f_{-i}(q)_i.
\]

这里移除的是第 i 行对拟合的贡献，held-out 行不执行最终 native 覆写；decoded 底座始终固定。若记留一残差 `a=r-f_(-i)(r)`、`v=q-f_(-i)(q)`，以及留一预测 `u=f_(-i)(q)=q-v`，则 `e(eta)=a+q-eta*u`，可由一个二次函数得到 eta∈[0,1] 的最优点。不能用 `LOO_residual(r)+eta*LOO_residual(q)` 代替，否则 eta 同时改变了本应固定的底座误差。闭式数学与 CPU 证书由对应恢复方法文件提供。

eta=0 和 eta=1 在实数共同输入分析中分别回到 sidecar 和 decoded 的非 P 输出；最终 P 同样回到 native teacher。新 RHS 拆分、分解算法和加法次序会改变 FP32 舍入，端点的 GPU 逐位等价需要单独核对。当前 CPU 公式证书并不代替这个有限精度检查。

原 `run_d4.py` 仅通过 `decode_base` wrapper 注入新 C；恢复拟合仍在 `MassCenteredLow.approximate` 内。要使用 eta，必须为 **OUT-D** 接入新的恢复步骤，或把该步骤提取成读出函数。仅修改 `decode_base` 不能传入 r/q 两个 target。OUT-ABS 的 high 路径按原调用处理。

## 4. 状态生命周期与精度边界

| 时点 | 输入与操作 | 持久状态 / 释放时点 |
|---|---|---|
| low step 2，层 l 原生 attention 后 | 原路径生成 BF16 C、BF16 A31、FP32 rho；从 C 保存精确 C_P，同时按原规则编码 | 保存 code、scales 或 basis 引用、A31、rho、exact C_P；完整 C 在原 anchor 结束后可释放 |
| low step 3，同层入口 | 当前 selected、BF16 current phi、X32、当前 mean/sigma、P teacher | 当次临时量；不跨后续层共享当前 X 或 teacher |
| 当前恢复 | raw decoder 输出 BF16 C；分别读取 decoded C_P 与 exact C_P，形成 r/q；共享 Gram 求解与 eta | 小 Gamma_r/Gamma_q、必要 LOO 量；选完后合并系数 |
| 全行读出 | BF16 C→FP32 mass base；FP32 X@Gamma；输出转 q.dtype；P 最终覆写 | 该层历史由原 `slots.pop(layer)` 消费，不继续驻留到请求末尾 |

必须保留的边界包括：

- **INT8**：按原连续 token 的 128 行分组，每 head/channel 保存 FP32 scale；完整组后还有 52 行尾组。零组 scale=1；RNE、[-127,127]、FP32 乘 scale 后舍入 BF16。
- **C64 或条件码**：FP32 GEMM、TF32 关闭，code 自身 BF16；读取时先恢复 BF16 C，再进入 mass-base。直接把低秩乘法或 A·M 折入输出，跨越了 C 的 BF16 cast。
- **A31**：锚点 A 和当前 phi 均来自原两次 FP32 投影及 BF16 cast。不能把 `BF16(phi)-BF16(A)` 改成先相减再 cast；也不能未经验证合并两次投影的矩乘结合次序。
- **联合恢复**：alpha 和截距惩罚、scale_r 的单位、最后 BF16 输出和 P native 覆写全部明确。新增 fp64 CPU solver 不等于部署 FP32 solver。

原审计 `fingerprint()` 会将整码字回搬 CPU；正式计时应在验证身份后采用没有这项搬运的单独执行模式，并继续绑定相同代码/配置。当前新接口没有提供这样的计时。

## 5. 下一阶段可以复用的两项具体简化

**先解码 P，再按 tile 读全行。** INT8 P 解码可直接按 `group_id=original_token_id//128` gather scale，再作原 FP32 乘法和 BF16 cast。P 的生产顺序和原组号必须保存；把被 gather 的 P 当作一个新 128 行组会产生错误。这样能够先完成小恢复器，再将完整 C 的 309.26 MiB/层临时量改为 tile。该操作是后续实现候选，首版保留完整 C oracle 以核对数值。

**机制面板无需保留全 C。** 在锚点仅保存 P64+H448 的精确 C，以及对应候选 raw decoded C，在同一当前输入上即可计算缺陷、校正和 H 误差。精确 512 行 C 在全部 40 low 层共 200 MiB；只在既有审计层 0/13/26/39 保留时为 20 MiB。额外 H teacher 调用应明确计数，面板用于机制分析，不混入正式成片计时。固定码字 hash 相同并不意味着闭环后续各层的 X、D 和 teacher 也相同。

## 6. 条件缓存首版需再增加的实际操作

现有运行器的 `family` 枚举、`gpu_bases(rank==64)` 和 codec basis shape 都固定为 rank64；条件 Z32 需要单独 family/SPEC 和兼容的 rank32 loader。它不能借用 C64 名称而改变语义。

条件解码读取 `[Z32,A31] @ [U_b.T;M]`，结果按约定一次 cast 到 BF16 C。若组合 eta 恢复，仍额外保留精确 C_P，raw decoder 不覆写 P。M 为每锚点、每层、每 head 的动态 FP32 矩阵，U 为冻结离线 basis；二者的共享范围分别记录。

既有 CᵀC 可复用；初始条件基最小新增 CAL 统计为每 source/layer/head 的 AᵀA、AᵀC，三源共 180.505 MiB（FP64）。若在线拟合实际 BF16 code 的缺陷 `C-ZU_b.T`，还要在活跃锚点累积 AᵀZ；不能只凭 AA/AC 和理想实数投影声称已拟合舍入后的 code。31×32 的 AZ 对三源、40 层、40 头为额外 36.328 MiB，但线上可即时消费而不必跨请求持久化。

统计足以构造条件基与 M；BF16 最终误差、当前恢复后的误差和块尾作用仍由真实输入面板/成片取得。当前目录的 CPU 证书只验证接口与已知确定性错误。

## 7. 已运行的 CPU 证书

运行 `python runtime_extension/verify_codec_probe_contract.py`。环境未安装 PyTorch，故用 NumPy 实现有限 FP32→BF16 RNE 和冻结 INT8 分组语义。输入为明示的合成 BF16 数据，形状 3×180×128；P=[177,127,128,3] 跨越组界与尾组且保留非单调次序。

- 保留/不保留精确 P sidecar 时，主码和 scale 的 hash 相同。
- 原 legacy decode 覆写 P 后，计算出的缺陷非零元素数为 **0**。
- raw decoder 与精确 sidecar 分开读取时，物理缺陷有 **1173** 个非零元素，L2 为 **0.1724423795**。
- 直接 gather raw P 与完整 raw decode 后 gather 逐元素相同；错误地以新 P 次序重新分组会改变 **760** 个元素。
- 最终 native teacher P 覆写精确成立，且不需要覆盖缓存解码值来实现。

完整机器结果为 `CODEC_PROBE_CONTRACT_CERTIFICATE.json`。这份演示解释了接入需要保留哪两个值，没有测量 Wan 误差、视频质量或 GPU 延迟。
