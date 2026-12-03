import re

from metrics.dashboard import prepare_frontend


def test_trackio_frontend_filters_metrics_before_mounting_charts(tmp_path):
    from trackio.frontend_config import BUNDLED_FRONTEND_DIR

    frontend = prepare_frontend(BUNDLED_FRONTEND_DIR, tmp_path / "frontend")
    original = (BUNDLED_FRONTEND_DIR / "index.html").read_text()
    html = (frontend / "index.html").read_text()
    original_entry = re.search(r'src="/(assets/[^"]+\.js)"', original)
    entry = re.search(r'src="/(assets/[^"]+\.js)"', html)
    assert original_entry is not None and entry is not None
    assert entry.group(1) != original_entry.group(1)
    assert "metricTree.visibleMetrics" in (frontend / entry.group(1)).read_text()
    assert (frontend / original_entry.group(1)).read_bytes() == (
        BUNDLED_FRONTEND_DIR / original_entry.group(1)
    ).read_bytes()
    assert '"/metric-tree.css"' in html
