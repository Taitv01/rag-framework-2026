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


def sbom_references(roots):
    """Report setuptools references in recognizable SBOM JSON; never dump raw metadata.

    A reference may describe a build dependency rather than an installed package.
    This is diagnostic only and does not suppress findings or attest completeness.
    """
    references = []
    for root in roots:
        for path in sorted(root.rglob("*.json")):
            if path.is_symlink() or not path.is_file():
                continue
            relative = path.relative_to(root).as_posix().casefold()
            if not ("sbom" in relative or path.name.casefold().endswith(
                    (".cdx.json", ".spdx.json"))):
                continue
            if path.stat().st_size > 16 * 1024 * 1024:
                references.append({"path": str(path), "status": "too_large"})
                continue
            try:
                document = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                references.append({"path": str(path), "status": "unreadable"})
                continue
            pending = [document]
            versions = set()
            while pending:
                item = pending.pop()
                if isinstance(item, dict):
                    name = str(item.get("name", "")).casefold()
                    if name == "setuptools" or name == "python-setuptools":
                        version = item.get("version") or item.get("versionInfo")
                        if isinstance(version, str):
                            versions.add(version)
                    pending.extend(item.values())
                elif isinstance(item, list):
                    pending.extend(item)
            for version in sorted(versions):
                references.append({"path": str(path), "version": version})
    return references


def main():
    roots = [Path(arg) for arg in sys.argv[1:]] or [
        Path("/usr/local/lib/python3.11"), Path("/opt/venv/lib/python3.11")
    ]
    records, failures = validate(roots)
    print(json.dumps({"copies": records, "below_minimum": failures,
                      "sbom_references": sbom_references(roots)}, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
