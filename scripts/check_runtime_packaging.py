"""Independent filesystem check for setuptools copies in the built image.

Do not treat a clean result as permission to ignore Trivy/SBOM findings.
"""
import json
from pathlib import Path
import sys

from packaging.version import Version

MINIMUM = Version("78.1.1")


def inspect_root(root: Path):
    records = []
    for path in sorted(root.rglob("setuptools-*.dist-info")):
        version = path.name.removeprefix("setuptools-").removesuffix(".dist-info")
        records.append({"path": str(path), "version": version, "kind": "installed"})
    for path in sorted(root.rglob("setuptools-*.whl")):
        version = path.name.split("-")[1]
        records.append({"path": str(path), "version": version, "kind": "wheel"})
    return records


def validate(roots):
    records = []
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"Runtime Python root missing: {root}")
        found = inspect_root(root)
        if not any(item["kind"] == "installed" for item in found):
            raise ValueError(f"No installed setuptools metadata in {root}")
        records.extend(found)
    failures = [item for item in records if Version(item["version"]) < MINIMUM]
    return records, failures


def main():
    roots = [Path(arg) for arg in sys.argv[1:]] or [
        Path("/usr/local/lib/python3.11"), Path("/opt/venv/lib/python3.11")
    ]
    records, failures = validate(roots)
    print(json.dumps({"copies": records, "below_minimum": failures}, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
