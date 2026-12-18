from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess

import yaml


ROOT = Path(__file__).resolve().parents[1]


def git_check_ignored(path: str) -> bool:
    result = subprocess.run(
        [
            "git", "-c", f"safe.directory={ROOT.as_posix()}", "check-ignore",
            "--no-index", "-q", path,
        ],
        cwd=ROOT,
    )
    return result.returncode == 0


def test_phase_i_manifest_remains_authoritative():
    path = ROOT / "evaluation/results/docker_implementation/phase_i_manifest.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "f873d3d2164da5380454b1378bd3f5b10f18b8ccd63d802f7e6cc56e471d0acf"
    )


def test_gitignore_blocks_private_data_and_runtime_state():
    assert git_check_ignored("data/raw/Attention.pdf")
    assert git_check_ignored("data/vector_store/attention.db")
    assert git_check_ignored(".env")
    assert git_check_ignored(".venv/pyvenv.cfg")
    assert git_check_ignored("evaluation/heldout/heldout_ground_truth.csv")


def test_gitignore_allows_dashboard_sources_and_example_environment():
    assert not git_check_ignored(".env.example")
    assert not git_check_ignored(
        "evaluation/results/answer_evaluation/aggregate_evaluation_metrics.json"
    )


def test_workflow_events_permissions_and_python_version():
    path = ROOT / ".github/workflows/ci.yml"
    workflow = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    assert set(workflow["on"]) == {"push", "pull_request", "workflow_dispatch"}
    assert workflow["on"]["push"]["branches"] == ["main"]
    assert workflow["on"]["pull_request"]["branches"] == ["main"]
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["jobs"]["offline-tests"]["steps"][1]["with"]["python-version"] == "3.10"


def test_workflow_has_no_secret_or_live_request_dependency():
    source = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "secrets." not in source
    assert "scripts/run_portable_ci_tests.py" in source
    assert "docker compose --project-name advanced-rag config --quiet" in source
    assert "POST" not in source and "/api/v1/query" not in source


def test_portable_scope_uses_only_committed_test_files():
    scope = (ROOT / "ci_test_scope.txt").read_text(encoding="utf-8").splitlines()
    paths = [line for line in scope if line and not line.startswith("#")]
    assert len(paths) == len(set(paths))
    assert all(path.startswith("tests/test_") and (ROOT / path).is_file() for path in paths)
    assert "tests/test_chunk_coverage.py" not in paths
    assert "tests/test_answer_evaluation.py" not in paths


def test_environment_example_contains_only_placeholder_credential():
    source = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=replace-with-the-dedicated-project-key" in source
    assert "C:" + "/Users/" not in source
    assert "E:" + "/" not in source


def test_readme_documents_publication_boundary_and_mit_license():
    source = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "intentionally not published" in source
    assert "MIT License" in source
    assert "does not grant rights to third-party" in source
    assert "scripts/run_portable_ci_tests.py" in source
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert license_text.startswith("MIT License\n")
    assert "Copyright (c) 2026 Amr Khaled" in license_text
