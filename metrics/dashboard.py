"""Launch the local Trackio dashboard with project metric controls."""

import re
import shutil
import sys
from hashlib import sha256
from pathlib import Path

DASHBOARD_ASSETS = Path(__file__).with_name("dashboard_assets")
ENTRY_PATTERN = re.compile(r'src="/(assets/[^"]+\.js)"')


# Wire the comparison controls into the Metrics page's existing Svelte state.
METRIC_COMPARISON_COMPONENT = """
function setupMetricComparison(panel) {
  const open = Q(false);
  const selected = Q([]);
  const availableSelection = le(() => h(selected).filter(metric => h(x).includes(metric)));
  const plot = le(() => {
    if (!h(open) || h(availableSelection).length < 2) return null;
    return buildMetricComparison(h(availableSelection), h(_), r().length > 1, ie, s0);
  });
  const updatePicker = createMetricPicker(panel.querySelector(".metric-comparison-picker"),
    (metric, checked) => {
      const next = checked ? [...h(selected), metric] : h(selected).filter(name => name !== metric);
      C(selected, next);
    }
  );
  panel.addEventListener("toggle", () => C(open, panel.open));
  ee(() => {
    if (h(open)) updatePicker(h(x), h(availableSelection));
  });
  const renderChart = chart => Sb(chart, {
    get data() { return h(plot).data; },
    get colorMap() { return h(plot).colorMap; },
    get yExtent() { return h(plot).yExtent; },
    get xLabel() { return h(_); },
    get xLim() { return h($); },
    get logScaleX() { return u(); },
    get logScaleY() { return c(); },
    get colorLabel() { return r().length > 1 ? "Metric · Run" : "Metric"; },
    x: "x", y: "value", yLabel: "Value",
    colorField: "series", colorDisplayField: "label",
    onSelect: ft, onResetZoom: xe,
  });
  K(panel.lastChild, show => {
    if (h(plot)?.data.length) show(renderChart);
  });
}
"""


def patch_dashboard(bundle: str) -> str:
    """Customize the dashboard bundled with Trackio 0.46.0."""
    patches = (
        # The app also needs the default when the sidebar is hidden.
        (
            "o=r.filter(u=>a.has(u));if(r.length===0||o.length===0)return[...i];",
            "o=r.filter(u=>a.has(u));if(r.length===0&&s.length===0)return EM(i);"
            "if(r.length===0||o.length===0)return[...i];",
        ),
        # Enable Trackio's existing Latest only mode on a fresh dashboard.
        (
            'Ue=Q(!1),Ie=Q("share")',
            'Ue=Q(!l().length&&Jn("run_ids")==null&&!Jn("runs")),Ie=Q("share")',
        ),
        (
            "(_=t.onToggle)==null||_.call(t,n())}),M(e,f),ln()}",
            "(_=t.onToggle)==null||_.call(t,n())}),"
            "ea(()=>mountSidebarResize(f)),M(e,f),ln()}",
        ),
        (
            "const T=c7(),j=64;",
            "const T=c7(),j=64,metricTreeRevision=Q(0),"
            "metricTree=createMetricTree(()=>C(metricTreeRevision,h(metricTreeRevision)+1));",
        ),
        ("return RE(W,m())", "return metricTree.setGroups(RE(W,m()),d())"),
        (
            "function he(W,ae){const ue=h(D)[W]",
            "function he(W,ae){h(metricTreeRevision);"
            "ae=metricTree.visibleMetrics(ae,d());const ue=h(D)[W]",
        ),
        (
            'ea(()=>DG("metrics",',
            'ea(()=>metricTree.mount(h(B)));ea(()=>DG("metrics",',
        ),
        (
            'JFe=O("<!> <!> <!>",1),',
            "JFe=O('<details "
            'class="metric-comparison"><summary>Compare metrics</summary><div '
            'class="metric-comparison-picker"></div><!></details> <!> <!> <!>\',1),',
        ),
        (
            "var je=ZFe(),nt=w(je);",
            METRIC_COMPARISON_COMPONENT + "var je=ZFe(),nt=w(je);",
        ),
        (
            "ce=W=>{var ae=JFe(),ue=ot(ae);",
            "ce=W=>{var ae=JFe(),panel=ot(ae),ue=A(panel,2);setupMetricComparison(panel);",
        ),
        (
            'h(B).querySelectorAll(".plot-container[data-metric]")',
            'h(B).querySelectorAll(".plot-container[data-metric]:not(.metric-comparison *)")',
        ),
        # Pass the scale settings to both chart layouts on each metrics page.
        (
            "Sb(de,{get data(){return h(We)},",
            "Sb(de,{get logScaleX(){return u()},get logScaleY(){return c()},"
            "get data(){return h(We)},",
        ),
        (
            "Sb(Ht,{get data(){return h(Qt)},",
            "Sb(Ht,{get logScaleX(){return u()},get logScaleY(){return c()},"
            "get data(){return h(Qt)},",
        ),
        (
            "Sb(Vt,{get data(){return h(St)},",
            "Sb(Vt,{get logScaleX(){return c()},get logScaleY(){return f()},"
            "get data(){return h(St)},",
        ),
        (
            "Sb(nn,{get data(){return h(Et)},",
            "Sb(nn,{get logScaleX(){return c()},get logScaleY(){return f()},"
            "get data(){return h(Et)},",
        ),
        (
            'c=ne(t,"yLabel",3,""),',
            'c=ne(t,"yLabel",3,""),xLabel=ne(t,"xLabel",3,""),'
            'logScaleX=ne(t,"logScaleX",3,!1),'
            'logScaleY=ne(t,"logScaleY",3,!1),',
        ),
        (
            "St=h(T),Ct=[];",
            "xTitle=logScaleX()?`log(${xLabel()||r()})`:xLabel()||r(),"
            "St=logScaleY()?`log(${h(T)})`:h(T),Ct=[];",
        ),
        (
            'Ct.push({field:Xe,type:"quantitative",title:r()},',
            'Ct.push({field:Xe,type:"quantitative",title:xTitle},',
        ),
        (
            "encoding:{y:{title:St}}",
            "encoding:{...logScaleX()||xLabel()?{x:{title:xTitle}}:{},y:{title:St}}",
        ),
        # Rebuild the line plot even when the numeric domains are unchanged.
        (
            r"${!!m()}\0${Ee}\0${De}`}",
            r"${!!m()}\0${xLabel()}\0${logScaleX()}\0${logScaleY()}\0${Ee}\0${De}`}",
        ),
        (
            "Lt(()=>{n(),i(),r(),h(q),h(he),p(),g(),d(),h($),h(E),h(F),Ie()})",
            "Lt(()=>{n(),i(),r(),h(q),h(he),p(),g(),d(),h($),h(E),h(F),"
            "xLabel(),logScaleX(),logScaleY(),Ie()})",
        ),
        # Keep a marker visible for a metric with only one sample in its series.
        (
            'tooltip:Ct,opacity:{condition:{param:"hover",empty:!1,value:1},value:0}',
            'tooltip:Ct,opacity:{condition:[{param:"hover",empty:!1,value:1},'
            '{test:"datum.singlePoint",value:1}],value:0}',
        ),
        # Single-point bar charts have a numeric Y axis and a categorical X axis.
        (
            "gN(de,{get data(){return h(We)},",
            "gN(de,{get logScaleY(){return c()},get data(){return h(We)},",
        ),
        (
            "gN(Ht,{get data(){return h(Qt)},",
            "gN(Ht,{get logScaleY(){return c()},get data(){return h(Qt)},",
        ),
        (
            "function gN(e,t){on(t,!0);",
            'function gN(e,t){on(t,!0);const logScaleY=ne(t,"logScaleY",3,!1);',
        ),
        (
            'ht=D$e(Ge),L=r().includes("/")?r().split("/").pop():r();',
            'ht=D$e(Ge),yLabel=r().includes("/")?r().split("/").pop():r(),'
            "L=logScaleY()?`log(${yLabel})`:yLabel;",
        ),
        (
            "Lt(()=>{n(),r(),h(_),o(),h(m),h(d),h(v),N()})",
            "Lt(()=>{n(),r(),h(_),o(),h(m),h(d),h(v),logScaleY(),N()})",
        ),
    )
    for native, replacement in patches:
        if bundle.count(native) != 1:
            raise ValueError(
                "The bundled Trackio dashboard does not match version 0.46.0."
            )
        bundle = bundle.replace(native, replacement, 1)
    return bundle


def prepare_frontend(bundled: Path, destination: Path) -> Path:
    """Layer project controls over the dashboard shipped with Trackio."""
    html = (bundled / "index.html").read_text(encoding="utf-8")
    html, closing_head, body = html.partition("</head>")
    if not closing_head:
        raise ValueError("Trackio's bundled dashboard has no closing head tag.")

    entry = ENTRY_PATTERN.search(html)
    if entry is None:
        raise ValueError("The bundled Trackio dashboard has no JavaScript entry.")
    bundle = (bundled / entry.group(1)).read_text(encoding="utf-8")
    imports = []
    for filename, names in (
        ("metric-tree.js", "createMetricTree"),
        ("metric-comparison.js", "createMetricPicker, buildMetricComparison"),
        ("sidebar-resize.js", "mountSidebarResize"),
    ):
        asset_version = sha256((DASHBOARD_ASSETS / filename).read_bytes()).hexdigest()[
            :12
        ]
        imports.append(f'import {{{names}}} from "/{filename}?v={asset_version}";\n')
    patched_bundle = "".join(imports) + patch_dashboard(bundle)
    version = sha256(patched_bundle.encode()).hexdigest()[:12]
    patched_entry = f"assets/metric-dashboard-{version}.js"
    html = html[: entry.start(1)] + patched_entry + html[entry.end(1) :]

    shutil.copytree(bundled, destination, dirs_exist_ok=True)
    shutil.copytree(DASHBOARD_ASSETS, destination, dirs_exist_ok=True)
    (destination / patched_entry).write_text(patched_bundle, encoding="utf-8")
    (destination / "index.html").write_text(
        html
        + '<link rel="stylesheet" href="/metric-tree.css">\n'
        + '<link rel="stylesheet" href="/metric-comparison.css">\n'
        + '<link rel="stylesheet" href="/sidebar-resize.css">\n'
        + closing_head
        + body,
        encoding="utf-8",
    )
    return destination


def main(destination: Path) -> None:
    import trackio
    from trackio.frontend_config import resolve_frontend_dir

    frontend = resolve_frontend_dir()
    frontend_dir = (
        frontend.path
        if frontend.is_custom
        else prepare_frontend(frontend.path, destination)
    )
    trackio.show(project="dl-alchemy", host="127.0.0.1", frontend_dir=frontend_dir)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
