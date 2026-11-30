from scripts.check_runtime_packaging import validate


def test_current_setuptools_installations(tmp_path):
    roots = [tmp_path / "base", tmp_path / "venv"]
    for root in roots:
        (root / "setuptools-84.2.1.dist-info").mkdir(parents=True)
    records, failures = validate(roots)
    assert len(records) == 2
    assert failures == []


def test_stale_setuptools_detected_even_if_active_version_is_new(tmp_path):
    root = tmp_path / "base"
    (root / "site-packages/setuptools-84.2.1.dist-info").mkdir(parents=True)
    (root / "site-packages/setuptools-70.3.0.dist-info").mkdir()
    bundled = root / "ensurepip/_bundled"
    bundled.mkdir(parents=True)
    (bundled / "setuptools-65.5.0-py3-none-any.whl").touch()
    records, failures = validate([root])
    assert len(records) == 3
    assert {row["version"] for row in failures} == {"65.5.0", "70.3.0"}
