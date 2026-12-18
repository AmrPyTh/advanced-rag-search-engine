from __future__ import annotations

import json
from pathlib import Path
import re
import struct


ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
ARCHITECTURE = ROOT / "docs/ARCHITECTURE.md"
DEMO = ROOT / "docs/DEMO.md"
REQUIRED_SECTIONS = (
    "Project overview", "Key features", "System architecture",
    "Document ingestion pipeline", "Advanced retrieval pipeline",
    "Fast Mode versus Quality Mode", "Grounded answer generation",
    "Citation and abstention mechanisms", "Evaluation methodology and results",
    "Technology stack", "Repository structure", "Prerequisites",
    "Quick start with Docker Compose", "Local development setup",
    "API endpoints", "Testing and Continuous Integration",
    "Application screenshots and demonstration", "Limitations and future improvements",
)
SCREENSHOTS = (
    "application-overview.png", "answer-and-citations.png", "evaluation-dashboard.png",
    "live/live-application-overview.png", "live/demo-01-quality.png",
    "live/live-evaluation-dashboard.png",
)
SCREENSHOT_DIMENSIONS = {
    "application-overview.png": (1440, 1000),
    "answer-and-citations.png": (1440, 1000),
    "evaluation-dashboard.png": (1440, 1000),
    "live/live-application-overview.png": (1440, 1000),
    "live/demo-01-quality.png": (1416, 908),
    "live/live-evaluation-dashboard.png": (1416, 908),
}


def markdown_links(source: str) -> list[str]:
    return re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", source)


def mermaid_blocks(source: str) -> list[str]:
    return re.findall(r"```mermaid\s+(.*?)```", source, flags=re.DOTALL)


def png_dimensions(path: Path) -> tuple[int, int]:
    data = path.read_bytes()[:24]
    if len(data) != 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"invalid PNG: {path.name}")
    return struct.unpack(">II", data[16:24])


def main() -> int:
    failures: list[str] = []
    readme = README.read_text(encoding="utf-8")
    architecture = ARCHITECTURE.read_text(encoding="utf-8")
    demo = DEMO.read_text(encoding="utf-8")

    for section in REQUIRED_SECTIONS:
        if f"## {section}" not in readme:
            failures.append(f"README section missing: {section}")

    for source_path, source in ((README, readme), (ARCHITECTURE, architecture), (DEMO, demo)):
        for target in markdown_links(source):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            relative = target.split("#", 1)[0]
            if relative and not (source_path.parent / relative).resolve().is_file():
                failures.append(f"broken link in {source_path.name}: {target}")

    blocks = mermaid_blocks(readme) + mermaid_blocks(architecture)
    if len(blocks) != 4:
        failures.append(f"expected 4 Mermaid blocks, found {len(blocks)}")
    for index, block in enumerate(blocks, 1):
        if not block.lstrip().startswith("flowchart "):
            failures.append(f"Mermaid block {index} is not a flowchart")
        if block.count("subgraph ") != len(re.findall(r"^\s*end\s*$", block, flags=re.MULTILINE)):
            failures.append(f"Mermaid block {index} has unbalanced subgraphs")

    required_metrics = (
        "12.40%", "16.00%", "+29.03%", "61.00%", "72.13%", "+18.25%",
        "0.5167", "0.7324", "+41.76%", "87.50%", "67.71%", "14.19 s",
    )
    for value in required_metrics:
        if value not in readme:
            failures.append(f"README metric missing: {value}")

    required_disclosures = (
        "historical **SQLite-based** results",
        "complete held-out evaluation was not rerun on Qdrant",
        "small AI-assisted, source-based assessment",
        "do **not** guarantee hallucination-free operation",
        "accepted the project for portfolio publication with documented limitations",
        "DEMO-02 returned a supported partial abstention",
        "only DEMO-01 completed through Streamlit submission",
        "MIT License",
    )
    for disclosure in required_disclosures:
        if disclosure not in readme:
            failures.append(f"README disclosure missing: {disclosure}")

    if "actions/workflows" in readme or "badge.svg" in readme:
        failures.append("README includes an unverified hosted CI badge")
    if "Synthetic offline demo backend" not in demo or "not a new live generation" not in demo:
        failures.append("demo synthetic-response disclosure is incomplete")

    image_results = {}
    for name in SCREENSHOTS:
        path = ROOT / "docs/images" / name
        if not path.is_file():
            failures.append(f"screenshot missing: {name}")
            continue
        try:
            dimensions = png_dimensions(path)
        except ValueError as exc:
            failures.append(str(exc))
            continue
        if dimensions != SCREENSHOT_DIMENSIONS[name] or path.stat().st_size < 20000:
            failures.append(f"screenshot failed size validation: {name}")
        image_results[name] = {"width": dimensions[0], "height": dimensions[1], "bytes": path.stat().st_size}

    result = {
        "status": "passed" if not failures else "failed",
        "readme_sections": len(REQUIRED_SECTIONS),
        "mermaid_diagrams": len(blocks),
        "screenshots": image_results,
        "failures": failures,
    }
    print(json.dumps(result, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
