"""Print scanner locations and rule IDs only, never matching content."""
import json
import sys
from pathlib import Path


def main():
    scanner, filename = sys.argv[1:]
    path = Path(filename)
    if not path.is_file():
        print("Scanner report not available")
        return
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
    else:
        raise ValueError("Unknown scanner")
    print(f"{scanner}: {len(findings)} findings")


if __name__ == "__main__":
    main()
