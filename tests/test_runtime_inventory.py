from types import SimpleNamespace

import pytest

from scripts.runtime_inventory import inventory


def dist(name, version):
    return SimpleNamespace(metadata={"Name": name}, version=version)


def test_inventory_normalizes_names_and_preserves_cpu_build():
    assert inventory([dist("Torch", "2.9.0+cpu"), dist("Foo_Bar", "1.2.3")]) == [
        "foo-bar==1.2.3", "torch==2.9.0+cpu"
    ]


@pytest.mark.parametrize("rows", [
    [],
    [dist("pip", "26.3")],
    [dist("Foo_Bar", "1"), dist("foo-bar", "2")],
    [dist("foo", "1\n--extra-index-url=https://example.invalid")],
])
def test_rejects_unsafe_or_incomplete_inventory(rows):
    with pytest.raises(ValueError):
        inventory(rows)
