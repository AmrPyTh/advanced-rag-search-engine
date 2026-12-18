from __future__ import annotations

from pathlib import Path
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCOPE = ROOT / "ci_test_scope.txt"


def main() -> int:
    sys.path.insert(0, str(ROOT))
    paths = [
        line.strip()
        for line in SCOPE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    missing = [path for path in paths if not (ROOT / path).is_file()]
    if missing:
        raise FileNotFoundError(f"portable CI test paths are missing: {missing}")
    return int(pytest.main(["-q", *paths]))


if __name__ == "__main__":
    raise SystemExit(main())
