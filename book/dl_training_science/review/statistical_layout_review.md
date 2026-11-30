# 第四卷 PDF 构建与视觉验收

日期：2026-11-25。以下页码为 PDF 文件的物理页号，包含封面与目录，不等于正文页脚号码。

## 最终结果

最终文件：`book/pdf/Vol4_Generalization_RL_and_CrossDomain_DeepDive.pdf`。

| 项目 | 最终检查结果 |
|---|---:|
| PDF 页数 | 49 |
| 书签 | 87 |
| 链接注释 | 73 |
| Overfull hbox | 0 |
| Underfull hbox | 0 |
| Missing character | 0 |
| 最终遍 LaTeX Warning | 0 |
| 超出页面边界的文本框 | 0 |
| 无文本页面 | 0 |
| U+FFFD 替换字符页面 | 0 |
| 渲染分辨率 | 120 dpi |

PDF SHA256：`b9f294e6c23f4a121447cf04251618015ce5f025d8e910c3628d14d7454f3cab`。

最终正文 SHA256：`ffe54dba598b197f508b5bf88907f80a21e7a2016e0ca9f2b715c52842369dab`。

## 实际执行的构建与检查

按指定环境执行 `python book/rebuild_book.py --target 4`，完成 Pandoc 和三遍 XeLaTeX；没有执行任何实验脚本或训练。环境为：

```bash
env TEXMF='{/etc/texmf,/usr/share/texmf,/usr/share/texlive/texmf-dist}' \
  TEXFORMATS='/workspace/scratch/d3058ec9fb28/tmp/tex:' \
  python book/rebuild_book.py --target 4
python book/tools/inspect_pdf.py \
  book/pdf/Vol4_Generalization_RL_and_CrossDomain_DeepDive.pdf \
  tmp/qa_review/vol4 --dpi 120
```

读过 PDF 技能。每次影响排版的修改后均复建，最终将49页全部重新渲染；没有用文本抽取代替视觉检查。

## 视觉覆盖

完整查看最终版的四张联系图：`contact_001_016.png`、`contact_017_032.png`、`contact_033_048.png`、`contact_049_049.png`，覆盖全部49页。检查封面、目录、章标题、页眉页脚、分页、图表位置与文献链接的可读性。

另在完整120 dpi页面上逐页查看以下区域：

| 最终 PDF 物理页 | 重点检查 |
|---|---|
| 10–11 | EMA/SWA 与 BatchNorm 状态协议；参数、buffer 与续训语义 |
| 12、15、27、31、39 | 全部六幅图：图3.1、3.2、4.1、7.1、8.1、10.1；坐标、图例、图注完整可读 |
| 13、39–40、46 | 现有数值表、PPO四象限表、KL方向表和实验范围表；未新增表格 |
| 21–24 | 标签成熟分布、事件/时钟测度、逆概率梯度、全池masked目标、零有效项控制流、按头归约与加权条件均值 |
| 25–28 | 章标题、依赖条件、全方差分解、AR(1)均值方差、循环协方差、循环块条件方差、多重比较 |
| 36 | 习题9.2独立成行的导数与正确半梯度比较 |
| 44 | 第12章标题、条件风险与预测时可用状态的限制 |
| 48–49 | 21条文献及五条新增引用；URL换行、支持范围与末尾分页 |

完整页面查看集合为：10、11、12、13、15、21、22、23、24、25、26、27、28、31、36、39、40、44、46、48、49。新公式的求和上下限、条件期望、分母、上标和循环索引均完整；没有看到裁切、重叠或缺字。六幅图及四组表格未改写，版面完整。章节强制分页产生的章末自然留白保留，没有为填满页面改动知识内容。

## 根据视觉检查进行的精准调整

首轮新增内容后的版本为51页。检查发现第6章最后两行与文献最后两行各单独落入一页；精简重复表述与三条文献范围注释后，最终为49页，两个孤页消失。保留全部公式、反例、来源与适用条件。

第1、7、12章标题原来末尾单字换行，现改为简洁标题，章节主题不变。习题9.2的长导数改为独立公式行，并把长英文短语改写成“加权对数概率”；消除了两条Underfull提示，数学内容不变。

最后一次复建后检查最终编译日志，Overfull、Underfull、缺字与未解析引用均为零。结构检查来自 `tmp/qa_review/vol4/checks.json`，视觉结论来自实际渲染图。未编辑 shared、preamble、metadata、构建脚本、实验脚本、实验结果或原图。
