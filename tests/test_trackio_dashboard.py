from metrics.dashboard import prepare_frontend


def test_trackio_frontend_keeps_native_assets_and_loads_metric_tree(tmp_path):
    bundled = tmp_path / "bundled"
    (bundled / "assets").mkdir(parents=True)
    index = '<head><script src="/assets/native.js"></script></head><body></body>'
    (bundled / "index.html").write_text(index)
    (bundled / "assets" / "native.js").write_text("// Native dashboard")

    frontend = prepare_frontend(bundled, tmp_path / "frontend")

    assert (bundled / "index.html").read_text() == index
    assert (frontend / "assets" / "native.js").read_text() == "// Native dashboard"
    html = (frontend / "index.html").read_text()
    for asset in ("metric-tree.js", "metric-tree.css"):
        assert f'"/{asset}"' in html
        assert (frontend / asset).is_file()
