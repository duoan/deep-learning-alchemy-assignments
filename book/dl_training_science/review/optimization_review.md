# 独立数学与优化审稿：第一卷第1–12章、第二卷第1–10章

## 结论与审稿边界

本次逐章完整阅读了指定的22章，包含公式、论证、手算、图注、练习与答案。未发现需要立即阻断出版的 P0 或 P1 数学错误。现稿已修正许多这一题材中常见的危险混淆：有限时间与稳态、条件无偏与独立、原始梯度与实际更新、原始曲率与预处理曲率、最大模与代数最大特征值，以及“模型内部结论”与“真实训练保证”。这些内容应保留，不应为了制造修改量而重写成更强的结论。

发现6项 P2：2项可以明确复现的文档/数值适用范围问题，1项精确轨迹等价所需条件的补足，3项机制教学补强。其中应优先修复复现命令和 Lanczos 的绝对停止容差；其余建议都能用短段落完成，无须增加训练扫描。

审稿基线为用户提供 ZIP，SHA256：`3ae42623a121f67b7136096a2d4d801e3d3a70098b378380ce5fab23fa86fbeb`。初步审稿完成后，依主审授权直接修订第二卷正文与两条参考文献注释；第一卷未由本审稿人写入，以避免与主审的整合写入冲突。未重跑已有8组数值实验，未修改实验脚本、图或数值结果，也未执行训练模拟或超参数扫描。下述反例均为闭式代数。对高风险文献主张查阅了原论文或官方实现的相关段落；并未声称逐篇通读全书全部参考文献。

读取时文件 SHA256：

- `book/vol1/manuscript.md`：`ea748c7adf0fc39136c8901818c98a1de1eb055010f1084c66dc922b4bafe598`
- `book/vol2/manuscript.md`：`a5a21ed5dcb536f94813b8a46974270f9009aac326362c4af586b5c6e14f4e66`

行号按上述读取版本标记；总编辑合并后应以章、节与原句定位。第一卷第13–14章由主审另行负责，不计入此处覆盖。

## 修改优先级

| 编号 | 优先级 | 类型 | 位置 | 建议 |
|---|---|---|---|---|
| OPT-01 | P2，优先修复 | 确认错误 | V1 §12.1，2642–2649行 | 将源码包根目录命令改为 `vol1/research/...` |
| OPT-02 | P2，优先修复 | 确认数值适用范围问题 | V2 §9.4，1079行；随书 Lanczos | 去掉没有量纲说明的统一绝对停止阈值 |
| OPT-03 | P2 | 教学缺口 | V2 §9.5，1100行之后 | 明确 Ritz 最大值是下界，不能作“低于阈值即安全”的证书 |
| OPT-04 | P2 | 教学缺口 | V2 §7.8，869行 | 明确标量 RMSProp 的中心损失也可能上升 |
| OPT-05 | P2，可短句修复 | 概念边界 | V1 §6.2，1405、1415行 | 分开已处理 token 时钟和独立信息时钟 |
| OPT-06 | P2，可短句修复 | 缺少条件 | V1 §5.5，1244行 | 方向轨迹等价须有更新方向的尺度等变性 |

## 逐项意见与建议替换文字

### OPT-01：第一卷复现命令未适配合订源码目录

**原句与代码。** V1 §12.1：“在解压后的源码包根目录运行：”，随后给出 `python research/nqm_verify.py --out-dir research`、`python research/decay_verify.py` 等命令。

**问题。** 当前整书根目录存在 `vol1/research/`，不存在根目录的 `research/`。第二卷 §10.4 已按相同整书根目录正确写成 `python vol2/research/verify_vol2.py`。因此第一卷现有命令会在找到脚本之前失败。此项由实际文件清单、README 和各脚本的输出路径定义确认，不是未运行实验的猜测。

**建议替换。**

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python vol1/research/nqm_verify.py --out-dir vol1/research
OPENBLAS_NUM_THREADS=1 python vol1/research/decay_verify.py
OPENBLAS_NUM_THREADS=1 python vol1/research/matrix_verify.py
OPENBLAS_NUM_THREADS=1 python vol1/research/transfer_verify.py
```

也可优先给出整书 `verify_experiments.py` 的选择性入口，再把单脚本命令放在后面。此处只修正文档，不必为确认路径而重新执行数值实验。

**影响范围。** 第一卷单独阅读时的复现说明、合订本及源码包。既有结果数值不受影响。

**第一手证据。** `book/README.md`、`book/vol1/research/nqm_verify.py`、其他三个脚本的 `__file__` 路径定义，以及 V2 §10.4。

### OPT-02：Lanczos 的固定绝对容差不随目标尺度变化

**原句。** V2 §9.4 核心代码：`if bj < 1e-12 or j == m - 1:`。随书 `verify_vol2.py` 的 `lanczos` 同样采用 `b<1e-12`。

**问题与闭式反例。** 对

\[
H=10^{-14}\operatorname{diag}(1,3),\qquad q_1=(1,1)^\top/\sqrt2,
\]

第一步恰有 \(\alpha_1=2\times10^{-14}\)、\(\beta_1=10^{-14}\)。现有停止规则立即退出，返回最大 Ritz 值 \(2\times10^{-14}\)，但真实最大特征值是 \(3\times10^{-14}\)，相对误差为三分之一。绝对残差很小只是因为整个目标被缩小。若同时按等价规则采用 \(\eta=8\times10^{13}\)，估计的 \(\eta\hat S=1.6\)，真实的 \(\eta S=2.4\)：固定绝对容差会在完全相同的无量纲动力学上改变诊断结论。

这不是说既有 O(1) 合成谱实验错误；问题在于该段位于“可靠曲率测量”章节，读者容易把它复制到不同损失归约与尺度中。SciPy 官方 `eigsh` 文档也明确把 `tol` 定义为相对特征值精度。[S09]

**建议替换。** 把代码中的 `1e-12` 改为明确的尺度相关判据；例如在本次 `Aq=matvec(q)` 已计算后，使用

```python
scale = max(np.linalg.norm(Aq), abs(aj), abs(beta_prev))
if bj <= atol + rtol * scale or j == m - 1:
    break
```

其中 `atol` 应由算子的绝对数值分辨率声明，不能直接视为通用常数；浮点教学例可以用 `atol=0` 和与机器精度匹配的 `rtol`。必须处理零算子和非有限返回值。再补一句：

> “Krylov 扩展停止只表示当前子空间无法可靠继续扩展，不等于已证明找到全局谱端点。报告原始残差时同时给出以算子作用尺度归一化的残差，并保留目标归约、精度、子空间维度和起点信息。”

**影响范围。** V2 §9.4 伪代码、随书通用 Lanczos 辅助函数；V1 §10.5 可作交叉引用。无需改写已有实验结果，也无需重跑训练。

### OPT-03：把 Ritz 值下界直接连接到一侧稳定性诊断

**原句。** V2 §9.5：“所以小残差说明……接近某个真实特征值，却不单独证明它是最大的。”这一句正确，建议保留，并补充它对报警判断的后果。

**缺口。** 章节已经充分提醒残差不能确认排序，但尚未写出最大 Ritz 值的方向性。对正交基 \(Q\)，Rayleigh–Ritz 原理给出

\[
\lambda_{\max}(Q^\top HQ)\le\lambda_{\max}(H).
\]

因此“测得的值低于稳定边界”与“测得的值高于稳定边界”具有不对称的证据意义。缺少这一点，读者仍可能把未找到的危险方向解释为不存在。

**建议增补。**

> “对固定对称算子，最大 Ritz 值是全空间最大特征值的下界。若某个归一化方向的实测 Rayleigh 商已显著超过所声明冻结模型的阈值，就已发现一个超临界正曲率方向；即便它不是最大方向，这项发现仍成立。反过来，最大 Ritz 值在阈值以下，只能说明当前子空间尚未发现超临界方向，不能证明所有方向安全。求解误差、诊断子集误差和冻结模型误差还需分开记录。这里确认的是局部冻结模型的曲率条件，不是原非线性随机训练必然发散或安全。”

**影响范围。** V2 §9.5、§9.8 以及 V1 §10.5 的报警解释。该项为独立线性代数推论，不是修改现有残差定理；官方对称特征值接口与端点定义见 [S09]。

### OPT-04：GD 中心流的损失非增不能传给标量 RMSProp 中心流

**原句。** V2 §7.8：“它涉及路径和时间尺度：即时下降可能变慢，长期却因进入允许更大步长的区域而更快。”

**缺口与推导。** §7.4 对 GD 投影中心流的非增证明正确。§7.7–7.8 换成标量 RMSProp 后，约束集合同时依赖动态的 \(\nu\)，不再有同一个欧氏投影结论。用本章已有定义 \(q=\langle n,-g\rangle\)，在持续活跃分支上直接计算：

\[
\dot L=g^\top\dot w
=-\frac2S\left(\|g\|^2-\frac12\sigma^2q\right).
\]

当 \(q>0\) 且 \(\sigma^2q>2\|g\|^2\) 时，中心损失本身也上升。原论文附录 A.3 的 “Does the loss decrease?” 明确讨论此区别。[S07]

**建议替换。**

> “它涉及路径和时间尺度：当前降损可能减慢，在 \(\sigma^2q>2\|g\|^2\) 时，标量 RMSProp 中心损失甚至会暂时上升。第7.4节的非增结论只属于固定约束下的 GD 投影中心流。后续若路径进入较低锐度的区域，有效步长才可能变大；是否抵偿前期代价仍需评价完整轨迹。”

**影响范围。** V2 §7.8 及习题21。现有方差闭合公式、\(\gamma=(1-\beta_2)/\beta_2\)、互补分支与名义学习率单调性均已核对正确，不需要改动。

### OPT-05：样本计数时钟不要求样本独立

**原句。** V1 §6.2：“若每步处理 \(B\) 个独立样本或有效 token，按样本计的记忆长度就相应乘以 \(B\)。”又写：“对于相关事件流，\(B\) 也不能机械替换成张量中所有位置的数目，因为有效信息量不一定与位置数成比例。”

**问题。** 此处将两种时钟略微混在一起。对于恒定有效 token 数 \(B\)，\(B\tau_{\mathrm{step}}\) 是按已处理 token 数计量的遗忘跨度，不要求 token 独立；数据相关性影响的是统计信息量。即使同一个 token 被重复曝光，曝光数仍然是一个定义清楚的训练时钟。本书 V1 §3.6、§11.2 已将这两件事区分得很好，此处应保持同样精度。

**建议替换。**

> “若每步处理 \(B\) 个按同一规则计数的有效 token，EMA 的 \(e\) 折跨度按已处理 token 数计为 \(-B/\log\beta\)，这个计数换算不要求 token 独立。它不能被解释为保留了同样多的独立信息。相关性、重复曝光和目标分布变化需要另外测量；若要按真实时间、独特事件数或独立块跨度对齐，应先明确另一个时钟，再匹配该时钟上的遗忘因子。”

**影响范围。** V1 §6.2。\(\beta'=\beta^k\) 公式正确，不改；也不建议把 \(B\) 不加定义地换成某个统计 \(B_{\mathrm{eff}}\)。此项由 EMA 递推直接推出，原论文的联合 SDE 缩放是不同层次的结论 [S01]。

### OPT-06：半径轨迹等价比方向轨迹等价所需条件弱

**原句。** V1 §5.5：“……同时将初始半径加倍，\(a\) 不变，整条半径轨迹精确加倍，方向轨迹相同。”

**问题与反例。** 在该段实际脚本中，更新为 \(u(q)=(-q_2,q_1)\)，所以方向结论正确。但仅凭前文“切向且长度恒为 \(U\)”不能推出同一结论。可定义一个仍然切向、单位长度的更新：当 \(r<1\) 时用 \(u=Jq\)，当 \(r\ge1\) 时用 \(u=-Jq\)，其中 \(J\) 是二维90度旋转。取 \(r_0=0.75\) 与缩放后的 \(r'_0=1.5\)，并令 \(\eta'=2\eta\)、\(\lambda'=\lambda/2\)，两个半径仍按同一递推保持倍数关系，但第一步的转动方向已经相反。

**建议替换。**

> “本算例的更新定义为 \(u(q)=(-q_2,q_1)\)，仅依赖单位方向。因此在相同方向与相同随机输入下，正尺度变换满足 \(u(cw)=u(w)\)。在此附加条件下，将学习率和初始半径乘以 \(c\)、衰减除以 \(c\)，可逐步归纳得到 \(w'_t=cw_t\)，从而半径与方向轨迹都按预期对应。仅有固定长度与切向性，只保证半径递推，不能保证更新朝同一切向方向。”

**影响范围。** V1 §5.5 的措辞与习题2。实际示范代码及数值结果无须改动。第一手证据为 `decay_verify.py` 的 `tangent_path`；反例与归纳条件由本次审稿直接推导。

## 完整覆盖记录

以下均为完整正文阅读，不是只看标题或关键词。第一卷前置阅读指南也已阅读。

| 卷章 | 读取行范围 | 主要核验 | 判定 |
|---|---:|---|---|
| V1 第1章 | 27–152 | 四种预算时钟、条件重要性校正、Taylor 局部性 | 正确，无数学修改要求 |
| V1 第2章 | 153–428 | 条件矩、有限步和边界、非对易协方差、乘性噪声 | 正确，无数学修改要求 |
| V1 第3章 | 429–698 | 线性缩放近似、局部噪声尺度、无偏分量估计、有限总体、相关采样、Adam 联合缩放 | 正确；明确近似范围 |
| V1 第4章 | 699–1033 | 两种动量、Schur 条件、稳态风险、预处理相似变换、样本时钟 | 正确，无数学修改要求 |
| V1 第5章 | 1034–1362 | 尺度不变微分、径向交叉项、角度/弦长、自相关求和、随机分母近似 | 核心正确；OPT-06 补方向等变条件 |
| V1 第6章 | 1363–1574 | 累计衰减、准静态失效、Adam 重标度、Hyperball v2、零范数与分片语义 | 核心正确；OPT-05 分开计数与信息 |
| V1 第7章 | 1575–1839 | 初始化条件独立、对齐、坐标换算、μP 参数组表、首步证据边界 | 与官方 μP 实现吻合 |
| V1 第8章 | 1840–1995 | 深度相关项、Depth-μP 架构范围、CompleteP 一阶/高阶量级与参数组 | 与原论文限定范围吻合 |
| V1 第9章 | 1996–2276 | 谱范数对偶、秩亏非唯一、矩形极因子、RMS预算、Muon 动量与有限步多项式、分片 | 正确，无数学修改要求 |
| V1 第10章 | 2277–2455 | 实际更新与原始梯度、噪声分量、累积归约、HVP、幂迭代对象、训练时钟 | 正确；可交叉引用 OPT-02/03 |
| V1 第11章 | 2456–2626 | 采样噪声与总体信息、跨目标协方差、recency、重要性加权、标签可用时间 | 正确，无数学修改要求 |
| V1 第12章 | 2627–2741 | 数值证据分类、有限步递推、数据效率算例、复现指令 | OPT-01 修复路径 |
| V2 第1章 | 1–93 | 置换恒等式、参数/预测平均、整路径势垒与有限网格下界 | 正确，无数学修改要求 |
| V2 第2章 | 94–174 | 极小点必要/充分、Gauss–Newton 分解、GOE概率、随机场与网络的区别 | 正确；GOE系数已查原论文 |
| V2 第3章 | 175–311 | 确定性暂态、加性噪声地板、有限时间、相关与非平稳限制 | 正确，无数学修改要求 |
| V2 第4章 | 312–442 | 冷却推进损失、EMA平均年龄、交替信号、AR(1)滤波方差 | 正确，无数学修改要求 |
| V2 第5章 | 443–595 | 单重特征值微分、三阶平均、二周期、两步Jacobian、中心/实际点 | 正确，无数学修改要求 |
| V2 第6章 | 596–705 | 重球边界、冻结对称预处理、AEoS实证范围、随机动量指标 | 正确；已查原论文与2026原始会议页 |
| V2 第7章 | 706–886 | 切锥、互补条件、投影非增、临界协方差、标量RMSProp闭合 | 核心正确；OPT-04 强化损失非增边界 |
| V2 第8章 | 887–994 | SAM内外层、停止扰动反向、驻点负谱、坐标变换、共享扰动不等式 | 正确，无数学修改要求 |
| V2 第9章 | 995–1176 | HVP、LA/LM、Lanczos、残差、Hutchinson方差、固定算子 | 核心正确；OPT-02/03 完善诊断用法 |
| V2 第10章 | 1177–1266 | 竞争解释、三层证据、支路预算、单位与目标、机制反证 | 正确，无数学修改要求 |

## 高风险主张的原始来源核对

这些是“已正确，无需改强或改弱”的重点。完整 URL 与工具引用标识还保存在配套 JSON 的 `sources` 和 `verified_correct` 字段中。

| 核验对象 | 原始证据 | 结论 |
|---|---|---|
| Adam batch 联合缩放 | [S01] Definition 5.2 / Theorem 5.3 | 学习率、两矩遗忘率及平方根外 epsilon 的缩放一致；仍属有条件 SDE 弱近似 |
| Hyperball v2 | [S02] Eq.1 / Algorithm 1 | 权重球面重标、投影前长度、半径取初始化范数均正确；正文正确指出真实角度并不恒等于学习率 |
| μP MLP 参数组 | [S03] MuAdam/MuSGD | 隐藏矩阵 Adam LR 除宽度倍率，一可增长维度 SGD LR 乘倍率；读出 forward 乘数不可漏 |
| Depth-μP | [S04] 摘要与定义范围 | 单层残差分支、先宽后深极限的限定保留正确 |
| CompleteP v4 | [S05] Table 1、Appendix D | 隐藏矩阵 LR 与残差乘数一致；正文没有把一个隐藏层倍率冒充完整架构配方 |
| Muon | [S06] 作者实现 | EMA/Nesterov 约定、归一化和五次系数正确；有限步不保证精确极因子，正文对此说得正确 |
| EoS/AEoS | [S08]、[S10] | 全批量/较大batch实证、冻结预处理阈值与真实Adam状态的区别正确 |
| Central Flows | [S07] 主文与附录 A.2/A.3/限制 | 单方向方差、正半定互补、标量闭合匹配；属启发性平均模型而非普适严密离散定理 |
| 随机动量 | [S11] ICML 2026 原始会议页 | batch sharpness 不是全目标最大Hessian；正文保留了这项区别 |
| GOE全谱同号概率 | [S12] 摘要 | GOE主导指数确为 \(-\ln(3)P^2/4\)，不是独立符号硬币概率 |
| HVP / 对称端点接口 | [S09]、[S13] | HVP不需显式稠密Hessian；LA/LM区别正确；固定算子协议有必要且已写明 |
| SAM与平坦度参数化 | [S14]、[S15] | 一阶近似扰动和外层停止梯度的区分正确；原始锐度不具任意重参数化不变性 |
| River Valley | [S16] §3 | 正文只把二维直河谷作为独立机制模型，没有把它冒充原论文全部网络实证 |

## 原始来源清单

- **S01** Malladi et al., [On the SDEs and Scaling Rules for Adaptive Gradient Algorithms, v3](https://arxiv.org/html/2205.10287v3)，Definition 5.2、Theorem 5.3、Remark 5.4。
- **S02** Wen et al., [Hyperball Optimization, v2](https://arxiv.org/html/2606.16899v2)，§2 Definition、Algorithm 1。
- **S03** Microsoft, [mup/optim.py](https://github.com/microsoft/mup/blob/main/mup/optim.py)，MuAdam、MuSGD。核对的是读取时的官方代码，不把浮动分支视为永久版本锚点。
- **S04** Yang et al., [Tensor Programs VI](https://arxiv.org/abs/2310.02244)。
- **S05** Dey et al., [CompleteP, v4](https://arxiv.org/html/2505.01618v4)，Table 1、Appendix D，含 v4 epsilon 更正说明。
- **S06** Keller Jordan et al., [Muon 官方实现](https://github.com/KellerJordan/Muon/blob/master/muon.py)，`muon_update` 与 `zeropower_via_newtonschulz5`。
- **S07** Cohen et al., [Understanding Optimization in Deep Learning with Central Flows, v2](https://arxiv.org/html/2410.24206v2)，§3、§4、Appendix A.2/A.3、§8。
- **S08** Cohen et al., [Adaptive Gradient Methods at the Edge of Stability, v2](https://arxiv.org/html/2207.14484v2)，§2、§4。
- **S09** SciPy, [eigsh 官方文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.eigsh.html)，`which`、`tol`。
- **S10** Cohen et al., [Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability](https://arxiv.org/abs/2103.00065)。
- **S11** Andreyev et al., [Momentum Further Constrains Sharpness at the Edge of Stochastic Stability](https://proceedings.mlr.press/v306/andreyev26a.html)，ICML 2026 / PMLR 306。
- **S12** Dean & Majumdar, [Large Deviations of Extreme Eigenvalues of Random Matrices](https://arxiv.org/abs/cond-mat/0609651)。
- **S13** PyTorch, [Jacobians, Hessians, hvp, vhp, and more](https://docs.pytorch.org/tutorials/intermediate/jacobians_hessians.html)，Computing Hessian-vector products。
- **S14** Foret et al., [Sharpness-Aware Minimization, v3](https://arxiv.org/html/2010.01412v3)，§2、Appendix C.4。
- **S15** Dinh et al., [Sharp Minima Can Generalize For Deep Nets](https://arxiv.org/abs/1703.04933)。
- **S16** Wen et al., [Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective, v2](https://arxiv.org/html/2410.05192v2)，§3。

## 不建议为本轮增加的工作

已有数值实验所支持的证据范围已在多数章节清楚标记；没有发现必须靠重新训练才能裁定的争点。此次最有价值的增补是单位一致的谱停止规则、Ritz 下界的一侧解释、标量 RMSProp 的中心损失导数，以及精确对称性的条件。它们直接帮助读者决定某个观测是否足以支持机制判断，无须再加入泛化的学习率清单或扩大模型扫描。

## 授权修订与交付记录

本审稿人已将 OPT-02、OPT-03、OPT-04 落到第二卷：§7.8 与习题21补上标量 RMSProp 的中心损失导数和适用边界；§9.4 区分旧合成实验的绝对容差与新版正文的尺度相关 Krylov 扩展规则，报告归一化残差；§9.5 加入 Ritz 下界的一侧诊断解释。`references.json` 的 V2CENTRAL 和 V2EIGSH 注释同步补充核验范围。

逐处完整 before/after 存在 `review/optimization_edits.json`，机器可读问题、覆盖与原始来源存在 `review/optimization_findings.json`。第一卷 OPT-01、OPT-05、OPT-06 的精确原文与替换文本置于该 JSON 的 `vol1_exact_replacements_for_root`，主审已消息确认合并；本审稿人没有写入第一卷。

原始实验脚本及其生成的图、JSON 数值保持原样。正文新版 Lanczos 代码只完成静态语法核验，不声称已在真实神经网络 HVP 上执行；闭式二阶矩阵反例负责说明绝对容差的尺度问题，无须重跑原有实验。

## 主审新增第15章：补充只读快审

已完整阅读 `review/chapter15.md` 的15.1–15.8八节，未发现需修改的实质数学或语义问题。该补充与原22章基线审稿分开记录。BF16例子中，中点恰为1.49609375，四步理想主权重1.496已跨过中点，副本1.4921875正确；恒定建议位移、最近舍入与无余量存储等条件均已说明。裁剪与平均的1/0反例正确。参数对象、当前窗口梯度清理、None与zero状态语义区分正确；Adam恒定输入公式和逐参数矩时钟的条件充分。

补充核验的第一手来源为[NVIDIA精度说明](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/introduction/introduction.html)和[PyTorch zero_grad说明](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.zero_grad.html)；工具引用与精确范围已写入JSON的 `supplemental_review`。本次只用闭式分数算术，不增加训练实验。

## 第二卷排版验收

修订版已完成两轮构建与视觉检查，最终48页。新Lanczos段落改为两个完整逻辑代码块；全页联系图覆盖1–48页，修改公式和代码页另做整页检查。最终Overfull、Missing character和未定义引用均为0。详细范围、日志和PDF哈希见 `review/optimization_layout_review.md`；未重跑任何训练或随书数值实验。
