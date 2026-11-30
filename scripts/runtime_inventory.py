"""Inventory the active interpreter's installed distributions without pip.

Run inside each runtime interpreter separately. No package code is imported.
Reject malformed or duplicate metadata rather than silently losing coverage.
"""
from importlib import metadata, util
import re
from sys import stdout


def inventory(distributions):
    result = {}
    for dist in distributions:
        name = dist.metadata["Name"]
        version = dist.version
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError("Invalid distribution name")
        if not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+!_-]*", version):
            raise ValueError("Invalid distribution version")
        normalized = re.sub(r"[-_.]+", "-", name).lower()
        if normalized in result:
            raise ValueError("Duplicate distribution metadata: " + normalized)
        result[normalized] = version
    if not result:
        raise ValueError("Empty runtime inventory")
    if "pip" in result:
        raise ValueError("Build-time installer still installed")
    return [f"{name}=={version}" for name, version in sorted(result.items())]


def main():
    if util.find_spec("pip") is not None:
        raise ValueError("Build-time pip is still importable")
    stdout.write("\n".join(inventory(metadata.distributions())) + "\n")


if __name__ == "__main__":
    main()
