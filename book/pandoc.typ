// Minimal pandoc template: no title block, so chapters start on page one.
#let horizontalrule = line(start: (25%, 0%), end: (75%, 0%))
$for(header-includes)$
$header-includes$
$endfor$
$if(title)$
#page(numbering: none)[
  #v(30%)
  #text(size: 26pt, weight: "bold", font: ("Noto Sans", "Noto Sans CJK SC"))[$title$]
  $if(subtitle)$
  #v(1em)
  #text(size: 14pt)[$subtitle$]
  $endif$
]
$endif$
$if(toc)$
#page(numbering: none)[
  #outline(title: [目录], depth: $toc-depth$)
]
#counter(page).update(1)
$endif$
$body$
