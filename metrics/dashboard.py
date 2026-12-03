"""Launch the local Trackio dashboard with collapsible metric branches."""

import re
import shutil
import sys
from hashlib import sha256
from pathlib import Path

DASHBOARD_ASSETS = Path(__file__).with_name("dashboard_assets")
ENTRY_PATTERN = re.compile(r'src="/(assets/[^"]+\.js)"')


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
            'c=ne(t,"yLabel",3,""),logScaleX=ne(t,"logScaleX",3,!1),'
            'logScaleY=ne(t,"logScaleY",3,!1),',
        ),
        (
            "St=h(T),Ct=[];",
            "xTitle=logScaleX()?`log(${r()})`:r(),"
            "St=logScaleY()?`log(${h(T)})`:h(T),Ct=[];",
        ),
        (
            'Ct.push({field:Xe,type:"quantitative",title:r()},',
            'Ct.push({field:Xe,type:"quantitative",title:xTitle},',
        ),
        (
            "encoding:{y:{title:St}}",
            "encoding:{...logScaleX()?{x:{title:xTitle}}:{},y:{title:St}}",
        ),
        # Rebuild the line plot even when the numeric domains are unchanged.
        (
            r"${!!m()}\0${Ee}\0${De}`}",
            r"${!!m()}\0${logScaleX()}\0${logScaleY()}\0${Ee}\0${De}`}",
        ),
        (
            "Lt(()=>{n(),i(),r(),h(q),h(he),p(),g(),d(),h($),h(E),h(F),Ie()})",
            "Lt(()=>{n(),i(),r(),h(q),h(he),p(),g(),d(),h($),h(E),h(F),"
            "logScaleX(),logScaleY(),Ie()})",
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
    """Layer metric navigation over the dashboard shipped with Trackio."""
    html = (bundled / "index.html").read_text(encoding="utf-8")
    html, closing_head, body = html.partition("</head>")
    if not closing_head:
        raise ValueError("Trackio's bundled dashboard has no closing head tag.")

    entry = ENTRY_PATTERN.search(html)
    if entry is None:
        raise ValueError("The bundled Trackio dashboard has no JavaScript entry.")
    bundle = (bundled / entry.group(1)).read_text(encoding="utf-8")
    tree_version = sha256(
        (DASHBOARD_ASSETS / "metric-tree.js").read_bytes()
    ).hexdigest()[:12]
    patched_bundle = (
        f'import {{createMetricTree}} from "/metric-tree.js?v={tree_version}";\n'
        + patch_dashboard(bundle)
    )
    version = sha256(patched_bundle.encode()).hexdigest()[:12]
    patched_entry = f"assets/metric-dashboard-{version}.js"
    html = html[: entry.start(1)] + patched_entry + html[entry.end(1) :]

    shutil.copytree(bundled, destination, dirs_exist_ok=True)
    shutil.copytree(DASHBOARD_ASSETS, destination, dirs_exist_ok=True)
    (destination / patched_entry).write_text(patched_bundle, encoding="utf-8")
    (destination / "index.html").write_text(
        html
        + '<link rel="stylesheet" href="/metric-tree.css">\n'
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
