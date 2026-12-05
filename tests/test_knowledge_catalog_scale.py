from scripts.benchmark_knowledge_catalog import run


def test_catalog_scale_smoke(tmp_path):
    report = run(40, 4, tmp_path)
    assert report["passed"]
    assert report["active"] == 20
    assert report["unique_blobs"] == 24
    assert report["events_replayed"] == 40
