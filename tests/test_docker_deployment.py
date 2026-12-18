from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml

from scripts.prepare_model_cache import copy_snapshot


ROOT = Path(__file__).resolve().parents[1]


def compose_config() -> dict:
    return yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))


def test_compose_has_three_long_running_services_and_two_one_shots():
    services = compose_config()["services"]
    assert set(services) == {"qdrant", "model-cache-init", "qdrant-init", "api", "ui"}
    assert {name for name, value in services.items() if value.get("restart") == "unless-stopped"} == {
        "qdrant", "api", "ui",
    }
    assert services["model-cache-init"]["restart"] == "no"
    assert services["qdrant-init"]["restart"] == "no"


def test_compose_uses_pinned_qdrant_and_internal_network():
    config = compose_config()
    qdrant = config["services"]["qdrant"]
    assert qdrant["image"] == "qdrant/qdrant:v1.20.4-unprivileged"
    assert "ports" not in qdrant
    assert qdrant["healthcheck"]
    assert set(config["networks"]) == {"rag_internal"}
    assert set(config["volumes"]) == {"qdrant_data", "model_cache"}


def test_external_ports_are_loopback_only_and_dependencies_are_guarded():
    services = compose_config()["services"]
    assert services["api"]["ports"] == ["127.0.0.1:${API_PORT:-8000}:8000"]
    assert services["ui"]["ports"] == ["127.0.0.1:${UI_PORT:-8501}:8501"]
    assert services["api"]["depends_on"]["qdrant-init"]["condition"] == "service_completed_successfully"
    assert services["api"]["depends_on"]["model-cache-init"]["condition"] == "service_completed_successfully"
    assert services["ui"]["depends_on"]["api"]["condition"] == "service_healthy"


def test_credential_is_backend_only_and_not_baked_into_builds():
    services = compose_config()["services"]
    assert "GEMINI_API_KEY" in services["api"]["environment"]
    assert all("GEMINI_API_KEY" not in (value.get("environment") or {}) for name, value in services.items() if name != "api")
    for dockerfile in ("Dockerfile.api", "Dockerfile.ui"):
        source = (ROOT / dockerfile).read_text(encoding="utf-8")
        assert "GEMINI_API_KEY" not in source
        assert "ARG GEMINI" not in source
        assert "snapshot_download" not in source


def test_runtime_containers_are_non_root_and_hardened():
    api_dockerfile = (ROOT / "Dockerfile.api").read_text(encoding="utf-8")
    ui_dockerfile = (ROOT / "Dockerfile.ui").read_text(encoding="utf-8")
    assert "USER 10001:10001" in api_dockerfile
    assert "USER 10001:10001" in ui_dockerfile
    services = compose_config()["services"]
    for name in ("api", "ui"):
        assert services[name]["read_only"] is True
        assert services[name]["cap_drop"] == ["ALL"]
        assert "no-new-privileges:true" in services[name]["security_opt"]


def test_backend_and_frontend_dependency_separation():
    backend = (ROOT / "requirements-backend.txt").read_text(encoding="utf-8")
    frontend = (ROOT / "requirements-ui.txt").read_text(encoding="utf-8")
    assert "torch==2.14.1+cpu" in backend
    assert "sentence-transformers==6.2.0" in backend
    assert "streamlit" not in backend
    assert "streamlit==1.65.0" in frontend
    assert "torch" not in frontend and "sentence-transformers" not in frontend and "qdrant-client" not in frontend


def test_dockerignore_excludes_large_and_sensitive_content_but_keeps_dashboard_sources():
    value = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    for required in (".env", ".venv", "data/**", "evaluation/**", "*.pdf", "tests"):
        assert required in value
    assert "!evaluation/results/pipeline_adoption/final_retrieval_approval_manifest.json" in value
    assert "!evaluation/results/answer_evaluation/aggregate_evaluation_metrics.json" in value


def test_model_cache_copy_is_idempotent_and_dereferences_files(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    (source / "model.safetensors").write_bytes(b"weights")
    destination = tmp_path / "output" / "dense"
    required = ("config.json", "model.safetensors")
    assert copy_snapshot(source, destination, repo_id="repo/model", revision="abc", required=required) == "initialized"
    assert copy_snapshot(source, destination, repo_id="repo/model", revision="abc", required=required) == "already_initialized"
    assert (destination / "model.safetensors").read_bytes() == b"weights"
    if os.name != "nt":
        assert (destination / "model.safetensors").stat().st_mode & 0o777 == 0o644
    assert json.loads((destination / ".model-cache.json").read_text())["revision"] == "abc"


def test_model_cache_refuses_incompatible_existing_destination(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "output" / "dense"
    source.mkdir(); destination.mkdir(parents=True)
    (source / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="incompatible"):
        copy_snapshot(source, destination, repo_id="repo/model", revision="abc", required=("config.json",))


def test_environment_examples_contain_placeholders_only():
    value = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "replace-with-the-dedicated-project-key" in value
    assert "HF_CACHE_HOST_PATH=" in value
    assert "VECTOR_STORE_BACKEND=qdrant" in value
    assert "QDRANT_MODE=server" in value
