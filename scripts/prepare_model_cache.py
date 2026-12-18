from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import snapshot_download


MODELS = (
    (
        "dense",
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        ("config.json", "model.safetensors", "modules.json"),
    ),
    (
        "cross_encoder",
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
        ("config.json", "model.safetensors"),
    ),
)


def make_tree_readable(root: Path) -> None:
    """Give the non-root runtime read/traverse access to a copied snapshot."""
    root.chmod(0o755)
    for path in root.rglob("*"):
        path.chmod(0o755 if path.is_dir() else 0o644)


def copy_snapshot(source: Path, destination: Path, *, repo_id: str, revision: str, required: tuple[str, ...]) -> str:
    manifest = destination / ".model-cache.json"
    expected = {"repo_id": repo_id, "revision": revision}
    if destination.exists():
        if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")) == expected:
            if all((destination / name).is_file() for name in required):
                make_tree_readable(destination)
                return "already_initialized"
        raise RuntimeError(f"model cache destination is incompatible: {destination.name}")
    if not source.is_dir() or any(not (source / name).is_file() for name in required):
        raise RuntimeError(f"host model snapshot is incomplete: {repo_id}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        for child in source.iterdir():
            target = temporary / child.name
            if child.is_dir():
                shutil.copytree(child, target, symlinks=False)
            else:
                shutil.copy2(child, target, follow_symlinks=True)
        (temporary / ".model-cache.json").write_text(
            json.dumps(expected, sort_keys=True) + "\n", encoding="utf-8",
        )
        make_tree_readable(temporary)
        os.replace(temporary, destination)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return "initialized"


def prepare(host_cache: Path, output_root: Path) -> dict:
    os.environ.update({
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
    })
    results = {}
    for name, repo_id, revision, required in MODELS:
        try:
            snapshot = Path(snapshot_download(
                repo_id, revision=revision, cache_dir=str(host_cache), local_files_only=True,
            ))
        except Exception as exc:
            raise RuntimeError(f"pinned host model snapshot is unavailable: {repo_id}") from exc
        results[name] = copy_snapshot(
            snapshot, output_root / name,
            repo_id=repo_id, revision=revision, required=required,
        )
    return {"status": "passed", "network_downloads": 0, "models": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host-cache", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.host_cache, args.output_root)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
