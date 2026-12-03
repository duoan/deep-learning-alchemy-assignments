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


def test_trackio_frontend_defaults_to_latest_run_without_overriding_run_links(tmp_path):
    from trackio.frontend_config import BUNDLED_FRONTEND_DIR

    frontend = prepare_frontend(BUNDLED_FRONTEND_DIR, tmp_path / "frontend")
    entry = re.search(
        r'src="/(assets/[^"]+\.js)"', (frontend / "index.html").read_text()
    )
    assert entry is not None
    dashboard = (frontend / entry.group(1)).read_text()
    assert "if(r.length===0&&s.length===0)return EM(i);" in dashboard
    assert 'Ue=Q(!l().length&&Jn("run_ids")==null&&!Jn("runs"))' in dashboard


def test_trackio_frontend_includes_metric_comparison(tmp_path):
    from trackio.frontend_config import BUNDLED_FRONTEND_DIR

    frontend = prepare_frontend(BUNDLED_FRONTEND_DIR, tmp_path / "frontend")
    html = (frontend / "index.html").read_text()
    entry = re.search(r'src="/(assets/[^\"]+\.js)"', html)
    assert entry is not None
    dashboard = (frontend / entry.group(1)).read_text()
    assert 'from "/metric-comparison.js?v=' in dashboard
    assert 'class="metric-comparison"><summary>Compare metrics</summary>' in dashboard
    assert (frontend / "metric-comparison.js").is_file()
    assert (frontend / "metric-comparison.css").is_file()
    assert 'href="/metric-comparison.css"' in html
