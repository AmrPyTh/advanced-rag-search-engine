from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from scripts.validate_documentation import mermaid_blocks, png_dimensions


ROOT = Path(__file__).resolve().parents[1]


def test_documentation_validator_passes():
    result = subprocess.run(
        [sys.executable, "scripts/validate_documentation.py"], cwd=ROOT,
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_architecture_has_three_named_mermaid_diagrams():
    source = (ROOT / "docs/ARCHITECTURE.md").read_text(encoding="utf-8")
    assert len(mermaid_blocks(source)) == 3
    for label in ("A. System architecture", "B. Offline ingestion pipeline", "C. Online retrieval and generation pipeline"):
        assert label in source


def test_online_diagram_matches_orchestration_order():
    source = mermaid_blocks((ROOT / "docs/ARCHITECTURE.md").read_text(encoding="utf-8"))[2]
    stages = ("Context[", "Prompt[", "Pre[", "Generate[", "Citation[", "Post[", "Validate[")
    positions = [source.index(stage) for stage in stages]
    assert positions == sorted(positions)


def test_quality_and_fast_paths_use_actual_depths():
    source = (ROOT / "docs/ARCHITECTURE.md").read_text(encoding="utf-8")
    assert "Dense top 30" in source
    assert "BM25 top 30" in source
    assert "Final top 10" in source
    assert "Multi-Query" in source and "intentionally absent" in source


def test_readme_metrics_match_publication_safe_aggregates():
    source = (ROOT / "README.md").read_text(encoding="utf-8")
    for value in ("12.40%", "16.00%", "61.00%", "72.13%", "0.5167", "0.7324"):
        assert value in source
    for value in ("87.50%", "67.71%", "2/2", "12.50%", "10/10", "14.19 s"):
        assert value in source


def test_screenshots_are_actual_desktop_png_dimensions():
    expected = {
        "application-overview.png": (1440, 1000),
        "answer-and-citations.png": (1440, 1000),
        "evaluation-dashboard.png": (1440, 1000),
        "live/live-application-overview.png": (1440, 1000),
        "live/demo-01-quality.png": (1416, 908),
        "live/live-evaluation-dashboard.png": (1416, 908),
    }
    for name, dimensions in expected.items():
        path = ROOT / "docs/images" / name
        assert png_dimensions(path) == dimensions
        assert path.stat().st_size > 20000


def test_readme_preserves_owner_accepted_live_demo_limitations():
    source = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "portfolio publication with documented limitations" in source
    assert "DEMO-02 returned a supported partial abstention" in source
    assert "only DEMO-01 completed through Streamlit submission" in source
    assert "No Fast Mode or abstention screenshot is fabricated" in source


def test_synthetic_demo_is_labeled_in_backend_and_ui():
    backend = (ROOT / "scripts/run_api_mock_smoke.py").read_text(encoding="utf-8")
    ui = (ROOT / "src/ui/components.py").read_text(encoding="utf-8")
    demo = (ROOT / "docs/DEMO.md").read_text(encoding="utf-8")
    assert "Synthetic UI Smoke" in backend
    assert "no retrieval or Gemini request" in ui
    assert "not a new live generation" in demo


def test_readme_has_no_unverified_actions_badge():
    source = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "actions/workflows" not in source
    assert "badge.svg" not in source
