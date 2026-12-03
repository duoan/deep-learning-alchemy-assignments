"""Launch the local Trackio dashboard with collapsible metric branches."""

import shutil
import sys
from pathlib import Path

DASHBOARD_ASSETS = Path(__file__).with_name("dashboard_assets")


def prepare_frontend(bundled: Path, destination: Path) -> Path:
    """Layer metric navigation over the dashboard shipped with Trackio."""
    html = (bundled / "index.html").read_text(encoding="utf-8")
    html, closing_head, body = html.partition("</head>")
    if not closing_head:
        raise ValueError("Trackio's bundled dashboard has no closing head tag.")

    shutil.copytree(bundled, destination, dirs_exist_ok=True)
    shutil.copytree(DASHBOARD_ASSETS, destination, dirs_exist_ok=True)
    (destination / "index.html").write_text(
        html
        + '<link rel="stylesheet" href="/metric-tree.css">\n'
        + '<script type="module" src="/metric-tree.js"></script>\n'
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
