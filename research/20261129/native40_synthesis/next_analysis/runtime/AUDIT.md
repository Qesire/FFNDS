# 新 Native40 回放的执行资格、精度边界与状态目标

本轮固定输入提交为 `47ca3100edda7ca9a3636771e26618e20d94a113`。审查对象是 `school_execution/` 的真实 checkpoint 与 skip-shadow 结果、三份执行/评分源码，以及对应的冻结回放和响应几何代码。新增分析没有发起模型调用。

`SOURCE_BINDING.json` 给出精确 commit、路径和 Git blob；`recompute_checks.py` 对已上传文件重算身份、窗口、调用计数及几何标量恒等式，结果在 `CHECKS.json`。学校原始 trace/teacher safetensors 的字节验证由执行器完成并留下哈希链；本地审查读取这些已上传收据与结果，不假称重新下载了未同步的全部张量。

## 1. 新证据确实补齐了两种不同的窗口

| 证据 | 窗口 | 预测比较 | 新增教师计算 | 精度 |
|---|---:|---:|---:|---|
| 原生 checkpoint 交叉回放 | 200 | 800 | 0 | FP64、输出 cast 前的数学参考 |
| 预登记 skip 6/21/32 | 60 | 240 | 120 次 cond/uncond 分支 | 数学参考预测转实测 FP32 flow dtype 后评分 |
| native 9/24 正控制 | 8 | 只核对真实原生输出 | 16 次 cond/uncond 分支 | 与归档原生 flow 逐位比较 |

checkpoint 的200窗是此前已有原生检查点的探索性回放；skip 的60窗正好覆盖四个 owner×五个 source×三个预登记步。现在可以使用后者评价预先定义的局部机制门，而不是借 checkpoint 样本替代它。

实际身份应从详细 `teacher_evidence` 读取：

| 产物/owner | 学校完成作业 |
|---|---:|
| checkpoint 回放 | 215591 |
| Hold skip teacher | 215867 |
| VGen skip teacher | 215879 |
| Scalar skip teacher | 215888 |
| Rank-2 multisecant skip teacher | 215603 |
| skip 评分 | 215611 |

`SCHOOL_EXECUTION.json` 中单一 `shadow_job=215603` 对应 MS owner，不能代替其余三个 teacher 作业。详细收据给出各自 receipt SHA、每源原 trace SHA 和 teacher 文件 SHA；本次逐源与原生成验签重新对齐。

## 2. skip teacher 位于严格相同的候选当前输入

`native40_skip_shadow.py` 没有从 Dense 取当前状态。它读取每个 owner 的原 `RESULT.json`，核对完成状态、生成 job、scope/spec hash 和五源身份，然后对同源 trace 文件核对两份记录中的 SHA。

每条重放按真实 seed、图像和文本重新初始化原 pipeline 与 scheduler。之后依次运行40步：

1. 调用原 `scheduler.step_pre`，保留原生 BF16 模型入口转换。
2. 对全部40个位置断言当前入口 latent 与该 owner 归档入口逐位相同。
3. 在6/21/32调用原 `model.infer`，分别执行 cond、uncond，核对专家、guidance=3.5、模型时间表和 solver sigma。
4. 记录 teacher 后，立刻用归档 owner 的原 flow 替换 `noise_pred/noise_pred_guided`；清空当次 cond/uncond 输出引用，调用原 `step_post`。
5. 第40次更新后，断言 FP32 末端 latent 与原 owner 归档终点逐位相同。

teacher 调用后还立即检查入口 latent 没有被修改。所有20条 owner/source 轨迹的执行收据均记录40个 exact entry 和 exact terminal，即 **800次入口核对、20次末端核对**。重放只产生 teacher 文件，不改写原视频或原预测轨迹。

每个 owner 的第一个 source 另外查询 native step9与24：两处 teacher 与原生成保存的 native flow 逐位相同，max_abs全部为0。它们横跨high和low，提供了8个原生输出正控制。其余source不执行这两处控制，故总额外控制为16个CFG分支，而不是每source都再加4个分支。

这条执行链使“同一当前输入、同一原生四点历史、不同预测公式”成为真实可比较对象。teacher没有进入owner后续solver更新，因此不存在用额外教师改善该次原视频后再评分的问题。

## 3. 专家、时间、CFG 与 dtype 都有实际核对

实际 run 使用原绑定模型权重、两专家和 order2 UniPC。执行器对 BaseScheduler、WanScheduler、MultiModelStruct、WanModel、dtype helper 的源码 SHA 同时与原 scope 和原生成 receipt 的 `module_sha256` 比较；两专家的 post-infer 文件另与原 scope 比较。模型权重文件在前后检查size/mtime，并校验预先绑定SHA。

每个 queried step核对当前专家等于原协议，当前模型时间表逐项一致、solver sigmas按原FP32数组匹配。每个实际teacher明确断言 `torch.float32`，并记录在每源 `teacher_dtype` 中。最终分支序列严格等于 queried steps 的 `(True,False)` 两条调用。

这补齐了上一轮生成摘要未单独序列化guided flow dtype的缺口。原post-infer源码返回FP32，两分支CFG也在该flow dtype上形成；本轮原生teacher的FP32有真实执行证据。skip评分将预测公式输出转FP32是有依据的，不应再把模型入口BF16误认为flow输出BF16。

高低专家只决定当前模型及预测器历史，模型时间仍取整数 `model_timesteps/1000`。UniPC消费的是 `solver_sigmas_FP32`，两个时间量不能互换。

## 4. 数学参考与原 CUDA 预测有可量化的一致性

冻结 NumPy 参考与原预测器保留同一个数学定义：最多四个同专家native点，输入增广为 `[z/sqrt(D),t]`，相对截断阈值1e-4，multisecant最多rank2；VGen使用增广flow的低秩生成器，Scalar保留原时间拟合与幅值规则。

实际 CUDA 适配器对小Gram做eigh，参考代码对高矩阵做直接SVD，矩阵指数库和舍入路径也不同。新结果没有把这种差别藏成逐位等价，而是与owner真实归档预测比较：

- skip60窗中，当前owner的参考预测转FP32后，与归档CUDA实际使用flow的最大相对L2差为 **6.100199335×10⁻¹¹**。
- checkpoint200窗中，参考的own预测相对误差与原运行记录的同一checkpoint误差的最大绝对差，Hold为1.72797×10⁻⁸，VGen为3.38134×10⁻⁸，Scalar为5.86754×10⁻⁸，MS为8.38955×10⁻⁸。

因此，这批已核对窗口的参考/CUDA差异远小于所讨论的预测误差量级。这里验证的是每个窗口**实际owner所用公式**与其归档CUDA输出；其余交叉公式仍由冻结数学参考执行，不是对全部240个预测重新运行四套CUDA。

checkpoint误差仍保持precast FP64的证据身份；skip误差使用cast后的FP32预测。两者可分别研究，但不应为了表面统一而抹去其数值合同。

## 5. 正交分解准确描述哪个对象

`response_geometry.py` 对固定窗口定义：

\[
r=v_{\rm teacher}-v_{\rm hold},\qquad
S=U\Sigma V^\top,\qquad
R=YV_r\Sigma_r^{-1},\qquad d=Rc.
\]

这里 R 是由输入截断SVD实际保留的响应空间，最多二维；不是原三条输出割线Y的完整列空间。几何诊断针对FP64 cast前的MS增量，以直接response SVD确定数值可见的输出空间。

当d非零，记P_R为保留响应空间投影，P_d为当前增量直线投影，eta*=⟨r,d⟩/||d||²，则

\[
\|r-d\|^2=
\|(I-P_R)r\|^2+
\|P_Rr-P_dr\|^2+
(1-\eta_*)^2\|d\|^2.
\]

三项分别是空间外残差、空间内方向选择误差和沿当前方向的增益误差。代码对数值秩、被丢弃的实际增量分量与分解有效性作了明确判定；本次200+60窗全部标为有效，标量恒等式独立重算差为0。

报告中的三项“占比”是先对每个窗口除以该窗口candidate error，再作平衡source/owner平均。它们不是把所有窗口的平方误差先相加后得到的能量占比，也不是最终latent或视频误差的分解。

skip的MS响应分解仍是precast FP64，而其四预测relative L2评分使用FP32 cast后的flow。二者分别正确表达对应对象，不能把前者称为对后者每一个FP32舍入误差的严格逐项分解。

当前teacher的最佳span系数、最佳gain均是离线oracle诊断。它们说明保留空间或当前方向的潜力，没有作为实际生成时的免费观测。

## 6. past-only gain 的因果顺序正确，但仍是冻结窗口评价

`report_native40_synthesis.py::past_only_gains` 只读取同source、同owner、同expert且step严格小于当前步的native checkpoint统计。eta使用过去的内积/增量能量，不读取当前teacher来选强度。

在step6与21，所属专家还没有符合条件的早先checkpoint，代码采用eta=0；step32才有之前的low checkpoint。当前teacher只用于事后计算本窗误差。全部60条的历史步号已重新核对，没有跨专家或未来teacher泄露。

但该结果仍固定原owner轨迹、历史和query输入：如果真正从较早步骤开始采用新的eta，后续状态与native历史会改变。因此它支持“这些已有窗口上可因果取得的gain产生了什么作用”，没有直接提供新gain方法的闭环视频结果。

## 7. 质量与局部机制门是两个已完成的不同结论

这次预登记skip方向门 `SCREEN_SUPPORT` 根据MS相对VGen和Scalar的逐源比值判定，具体阈值和统计对象由原policy定义。它不包含“优于Hold”的要求，也不推翻原S18完整视频的 `FAIL_NUMERIC_ALL_4`。

本轮新增了真实共同输入teacher，因而对局部机制的解释比仅有终点视频时更具体；下一步应使用这些窗口定位新构造，而不是把局部门通过写成原S18已达到视频质量要求。

## 8. 新的状态目标必须按 UniPC 真正消费的 m 构造

对可能的“先预测m，再还原flow”路线，实际 `WanScheduler.convert_model_output` 没有切换predict_x0类型的分支，而是直接执行：

```python
sigma_t = self.sigmas[self.step_index]
x0_pred = sample - sigma_t * model_output
```

`step_post` 先把当前真实入口latent和guided flow转FP32，**在UniC corrector之前**计算m。随后corrector修改sample，滚动 `model_outputs` 并将这一pre-corrector m放到末项；`last_sample`存的是corrected sample。UniP再使用这些状态预测下一latent。

因此同窗口零新增teacher的候选可定义为

\[
m_h=z_h-\sigma_hv_h,\qquad
\widehat v_s=\frac{z_s-\widehat m_s}{\sigma_s}.
\]

必要的执行条件是：

1. z_h取保存的真实model-input latent，已包含原BF16入口舍入；不能以corrected `last_sample`或上一步未经cast的solver输出替代。
2. v_h是已合并CFG的原生flow；sigma_h取同索引的 `solver_sigmas_FP32`，不能用整数模型时间/1000。
3. 模型调用step0–39的sigma均为正；最后附加的sigma40=0是终点，不可在该处用逆变换。
4. 固定当前输入与sigma，有 Δv=−Δm/sigma。当前窗口内的绝对误差排序可按此对应，跨时间加权与相对误差分母需分别定义。
5. 实际FP32 m计算、逆变换和solver再次convert会有round-trip舍入；即使数学上还原相同m，也不能先声称逐位等价。可用CPU精度证书单独核对该项。

现有native checkpoint与skip teacher张量足以在同一owner窗口形成m标签并比较新公式，不需要新的模型teacher。该实验仍是固定窗口的新表示诊断；闭环效果与完整solver状态响应应在其后明确验证。
