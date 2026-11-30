"""Print scanner locations and rule IDs only, never matching content."""
import json
import sys
from pathlib import Path


def main():
    scanner, filename = sys.argv[1:]
    path = Path(filename)
    if not path.is_file():
        raise SystemExit("Scanner report not available")
    report = json.loads(path.read_text(encoding="utf-8"))
    if scanner == "gitleaks":
        findings = report or []
        for item in findings:
            print(json.dumps({key: item.get(key) for key in
                              ("RuleID", "File", "StartLine", "Commit")}, ensure_ascii=True))
    elif scanner == "bandit":
        findings = report.get("results", [])
        for item in findings:
            print(json.dumps({key: item.get(key) for key in
                              ("test_id", "filename", "line_number", "issue_severity", "issue_confidence")}))
    elif scanner == "pip-audit":
        findings = []
        skipped = []
        for dep in report.get("dependencies", []):
            if dep.get("skip_reason"):
                skipped.append(dep["name"])
            for vuln in dep.get("vulns", []):
                row = {"package": dep["name"], "version": dep["version"],
                       "id": vuln["id"], "fixed": vuln.get("fix_versions", [])}
                findings.append(row)
                print(json.dumps(row))
        print(f"pip-audit: {len(findings)} findings; unaudited packages: {skipped}")
        if skipped:
            raise SystemExit("Unaudited runtime packages")
    elif scanner == "trivy":
        findings = []
        for target in report.get("Results", []):
            for vuln in target.get("Vulnerabilities") or []:
                row = {key: vuln.get(key) for key in ("PkgName", "InstalledVersion",
                       "VulnerabilityID", "Severity", "FixedVersion", "Status")}
                uid = (vuln.get("PkgIdentifier") or {}).get("UID")
                if uid:
                    row["inventory"] = [
                        {key: pkg.get(key) for key in ("FilePath", "AnalyzedBy", "Layer")}
                        for pkg in target.get("Packages", [])
                        if (pkg.get("Identifier") or {}).get("UID") == uid
                    ]
                findings.append(row)
                print(json.dumps(row))
        print(f"trivy: {len({v['VulnerabilityID'] for v in findings})} distinct vulnerability IDs")
    else:
        raise ValueError("Unknown scanner")
    print(f"{scanner}: {len(findings)} findings")


if __name__ == "__main__":
    main()
