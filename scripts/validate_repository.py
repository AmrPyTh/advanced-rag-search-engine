from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = 5 * 1024 * 1024
REQUIRED = {
    ".env.example", ".gitignore", "README.md", "API.md", "QDRANT.md",
    "STREAMLIT.md", "DOCKER.md", "compose.yaml", "Dockerfile.api",
    "Dockerfile.ui", "requirements-ci.txt", "ci_test_scope.txt",
    ".github/workflows/ci.yml",
}
ALLOWED_EVALUATION = {
    "evaluation/results/pipeline_adoption/final_retrieval_approval_manifest.json",
    "evaluation/results/heldout_evaluation/per_question_metrics.json",
    "evaluation/results/answer_evaluation/aggregate_evaluation_metrics.json",
    "evaluation/results/docker_implementation/phase_i_manifest.json",
    "evaluation/results/docker_implementation/phase_i_validation.json",
    "evaluation/results/docker_implementation/phase_i_implementation_report.md",
}
SECRET_PATTERNS = {
    "google_api_key": re.compile(rb"AIza[0-9A-Za-z_-]{30,}"),
    "openai_api_key": re.compile(rb"\bsk-[A-Za-z0-9_-]{20,}"),
    "github_token": re.compile(rb"\b(?:ghp|github_pat)_[A-Za-z0-9_]{20,}"),
    "private_key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}
ABSOLUTE_LOCAL_PATH = re.compile(
    rb"(?i)(?:[A-Z]:[\\/](?:Users|advanced-rag-search-engine)[\\/]|/home/(?!appuser(?:/|\s|$))[A-Za-z0-9._-]+/)"
)
FORBIDDEN_SUFFIXES = {".pdf", ".db", ".sqlite", ".sqlite3", ".pem", ".key", ".p12", ".pfx"}


def proposed_files() -> list[Path]:
    command = [
        "git", "-c", f"safe.directory={ROOT.as_posix()}", "ls-files",
        "--cached", "--others", "--exclude-standard", "-z",
    ]
    result = subprocess.run(command, cwd=ROOT, check=True, capture_output=True)
    return sorted(ROOT / item.decode() for item in result.stdout.split(b"\0") if item)


def pinned_requirements(path: Path) -> list[str]:
    failures = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith(("-r ", "--extra-index-url ")):
            continue
        if "==" not in line:
            failures.append(f"{path.name}:{number}")
    return failures


def main() -> int:
    failures: list[str] = []
    paths = proposed_files()
    relative = {path.relative_to(ROOT).as_posix() for path in paths}

    failures.extend(f"missing required file: {name}" for name in sorted(REQUIRED - relative))
    for name in sorted(relative):
        path = ROOT / name
        if not path.is_file():
            continue
        if name.startswith("data/"):
            failures.append(f"forbidden published data path: {name}")
        if name.startswith("evaluation/") and name not in ALLOWED_EVALUATION and not name.startswith(
            (
                "evaluation/results/github_ci_preparation/",
                "evaluation/results/portfolio_documentation/",
                "evaluation/results/final_portfolio_demo/owner_acceptance/",
            )
        ):
            failures.append(f"unreviewed evaluation artifact: {name}")
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            failures.append(f"forbidden file type: {name}")
        if path.stat().st_size > MAX_FILE_BYTES:
            failures.append(f"file exceeds 5 MiB: {name}")
        data = path.read_bytes()
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(data):
                failures.append(f"{label} candidate: {name}")
        if name != "scripts/validate_repository.py" and ABSOLUTE_LOCAL_PATH.search(data):
            failures.append(f"absolute local path: {name}")

    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    if "GEMINI_API_KEY=replace-with-the-dedicated-project-key" not in example:
        failures.append(".env.example does not contain the approved placeholder")

    for requirements in ("requirements-backend.txt", "requirements-ui.txt", "requirements-ci.txt"):
        failures.extend(f"unpinned dependency: {item}" for item in pinned_requirements(ROOT / requirements))

    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    if workflow.get("permissions") != {"contents": "read"}:
        failures.append("workflow permissions are not minimal read-only contents")
    workflow_text = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    if "secrets." in workflow_text or "GEMINI_API_KEY: ${{" in workflow_text:
        failures.append("workflow references a GitHub secret")

    summary = {
        "status": "passed" if not failures else "failed",
        "proposed_files": len(paths),
        "proposed_bytes": sum(path.stat().st_size for path in paths if path.is_file()),
        "sha256": hashlib.sha256("\n".join(sorted(relative)).encode()).hexdigest(),
        "failures": failures,
    }
    print(json.dumps(summary, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
