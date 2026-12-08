// Typography for the CS312 companion book. Pandoc injects this as header-includes.
#set text(font: ("Noto Serif", "Noto Sans CJK SC"), size: 10.5pt, lang: "zh", region: "cn")
#set par(justify: true, leading: 0.85em, first-line-indent: 0em, spacing: 1.1em)
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.4cm), numbering: "1")
#show raw: set text(font: ("DejaVu Sans Mono", "Noto Sans Mono CJK SC"), size: 9pt)
#show heading: set text(font: ("Noto Sans", "Noto Sans CJK SC"), weight: "bold")
// Chapter number parsed from titles like "第 3 章 ..."; drives figure numbers.
#let chapter-number = state("chapter-number", 0)
#let plain-text(c) = if type(c) == str { c } else if c.has("text") { c.text } else if c.has("children") { c.children.map(plain-text).join() } else if c.has("body") { plain-text(c.body) } else { "" }
#show heading.where(level: 1): it => {
  pagebreak(weak: true)
  let found = plain-text(it.body).match(regex("第\\s*(\\d+)\\s*章"))
  if found != none { chapter-number.update(int(found.captures.first())) }
  counter(figure.where(kind: image)).update(0)
  counter(figure.where(kind: table)).update(0)
  v(2em)
  text(size: 22pt, it.body)
  v(1.2em)
}
#show heading.where(level: 2): set text(size: 14pt)
#show heading.where(level: 3): set text(size: 11.5pt)
#set figure(numbering: n => {
  numbering("1.1", chapter-number.get(), n)
})
#show figure.where(kind: image): set figure(supplement: [图])
#show figure.where(kind: table): set figure(supplement: [表])
#show figure.caption: set text(size: 9.5pt)
#show link: set text(fill: rgb("#1f4e79"))
#show quote: it => block(
  fill: luma(245), inset: 10pt, radius: 3pt, width: 100%, it.body
)
