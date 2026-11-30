# 第二卷修订版 PDF 构建与视觉验收

## 结论

第二卷已构建并完成修改区视觉验收。最终 PDF 为 **48 页**；检查了全部 3 张联系图，覆盖第 1–48 页，并以 120 dpi 页面图检查修改公式、练习、代码与参考文献。初次构建发现 Lanczos 代码被拆成三页，其中前页仅两行注释、后页仅两行残差；已通过正文内的逻辑分块和局部分页修正。最终两段代码分别完整位于物理第 38、39 页，长残差行已拆开，没有增添页数。

- PDF：`book/pdf/Vol2_Loss_Landscapes_and_EoS_DeepDive.pdf`
- SHA256：`26c5718059c2ab20446779c27e34b2f7cca101795cd76f1fb0cdbb585fcd9466`
- 最终正文 SHA256：`92c0a056c63d6cecae114868feeb12e4e04791f1c665d954682c3fda7b525841`
- 验收图与机器检查：`tmp/qa_review/vol2/`
- 完整 before/after：`review/optimization_edits.json`

## 构建与检查方法

依主审提供的本地 TeX 环境执行：

```bash
env TEXMF='{/etc/texmf,/usr/share/texmf,/usr/share/texlive/texmf-dist}' TEXFORMATS='/workspace/scratch/d3058ec9fb28/tmp/tex:' python book/rebuild_book.py --target 2
python book/tools/inspect_pdf.py book/pdf/Vol2_Loss_Landscapes_and_EoS_DeepDive.pdf tmp/qa_review/vol2 --dpi 120
```

每次构建运行三遍 XeLaTeX。按 PDF 技能完成渲染后视觉检查，不把文本提取或编译成功当作版式正确的替代证据。仅修改第二卷正文局部排版，未修改全局 preamble 或 metadata。

## 最终日志与结构检查

| 检查项 | 结果 |
|---|---:|
| Overfull | 0 |
| Missing character | 0 |
| Undefined control sequence | 0 |
| LaTeX Error | 0 |
| 未定义引用 | 0 |
| 重复定义 | 0 |
| Underfull | 5 |
| 页外文本框 | 0 |
| 空文本页 | 0 |
| 替换字符页 | 0 |
| 书签 | 85 |
| 链接注释 | 57 |

5 条 Underfull 是既有段落/标题的松散行宽提示；逐页联系图和相关整页图未显示裁切或相互覆盖。不为消除该非阻断提示而修改数学内容或全局排版规则。

## 视觉检查覆盖

全部最终联系图已检查：`contact_001_016.png`、`contact_017_032.png`、`contact_033_048.png`。章首、图表、分页和页脚整体连续，没有空白插页或漏页。以下页码为 PDF 物理页码；正文印刷页码通常比它小 2。

| 物理页 | 内容 | 验收 |
|---|---|---|
| 30 | §7.8 标量 RMSProp 中心损失导数及增加条件 | 公式、分数、正负号和上下文完整 |
| 31 | 习题21及边界说明 | 题目与解析连续，负梯度符号清楚 |
| 37 | §9.4 递推和原实验口径说明 | 代码注释不再孤立于页尾 |
| 38 | Krylov基和系数构造 | 完整35行代码块，缩进和行末清楚 |
| 39 | Ritz对、绝对/相对残差及 §9.5 谱界 | 第二代码块完整；长行拆分；新公式无截断 |
| 40 | Ritz下界的单侧诊断解释、Hutchinson公式/代码 | 连续阅读，无内容覆盖 |
| 41 | 原谱实验图、固定算子与预处理协议 | 图注与坐标可读，图像未变更 |
| 42 | 端点残差、迹估计及随机HVP习题 | 题目与答案完整 |
| 47–48 | 两项更新的参考文献注释及其他原始链接 | 链接折行正确，无缺字 |

初轮以整页图检查30、31、37、38、39、47、48页；修正分页后，以最新整页图复查37–42页，并在全部最终联系图中复核未改变的公式与参考文献页。

## 源码与证据保持

第二卷正文的3个 Python 代码块已通过 AST 语法解析；将7处已记录正文修改反向应用后，与基线正文逐字节相同。参考文献语义改动仅 V2CENTRAL、V2EIGSH 两条注释。基线 ZIP 中第二卷 research 下全部10个脚本、图和结果文件与当前文件逐字节相同。原实验 Lanczos 的绝对阈值 `1e-12` 保留，正文已明确新教学代码与旧执行证据的区别。

没有执行训练、超参数扫描或既有数值实验。渲染与 AST 解析只用于修订验收，不增加算法执行证据。
