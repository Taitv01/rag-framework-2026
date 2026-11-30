from scripts.check_runtime_packaging import sbom_references, validate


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


def test_sbom_reference_is_reported_but_not_treated_as_installed_copy(tmp_path):
    root = tmp_path / "venv"
    (root / "setuptools-84.2.1.dist-info").mkdir(parents=True)
    sbom = root / "dependency.cdx.json"
    sbom.write_text('{"components":[{"name":"setuptools","version":"70.3.0"},'
                    '{"name":"other","version":"1"}]}', encoding="utf-8")
    _, failures = validate([root])
    assert failures == []
    assert sbom_references([root]) == [{"path": str(sbom), "version": "70.3.0"}]
