from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.local_runtime_validation import NetworkGuard, ScenarioProvider
from src.generation.exceptions import ServiceUnavailableError
from src.generation.types import GenerationRequest


def request():
    return GenerationRequest(
        "prompt", response_schema={"properties": {"sources": {"items": {"enum": ["S1", "S2"]}}}}
    )


@pytest.mark.parametrize(
    "scenario,raw_fragment,sources,insufficient",
    [
        ("valid_answer", "Synthetic grounded answer", ["S1"], False),
        ("model_abstention", '"answer":""', [], True),
        ("unauthorized_citation", "S999", ["S999"], False),
        ("malformed_response", "{malformed", ["S1"], False),
        ("unsupported_claim", "Synthetic grounded answer", ["S1"], False),
    ],
)
def test_mock_provider_scenarios(scenario, raw_fragment, sources, insufficient):
    provider = ScenarioProvider()
    provider.scenario = scenario
    response = provider.generate(request())
    assert raw_fragment in response.text
    assert response.structured_output["sources"] == sources
    assert response.structured_output["insufficient_evidence"] is insufficient


def test_mock_provider_failure_is_typed_and_single_attempt():
    provider = ScenarioProvider()
    provider.scenario = "provider_failure"
    with pytest.raises(ServiceUnavailableError):
        provider.generate(request())
    assert len(provider.calls) == 1


def test_network_guard_blocks_and_records_socket_attempt():
    import socket
    guard = NetworkGuard()
    with guard, pytest.raises(RuntimeError, match="network guard"):
        socket.create_connection(("example.invalid", 443))
    assert len(guard.attempts) == 1


def test_frozen_protocol_has_exact_bounded_order():
    path = Path("evaluation/results/rag_local_runtime_validation/runtime_smoke_test_protocol.json")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    assert protocol["status"] == "frozen_before_retrieval"
    assert protocol["actual_retrieval_call_budget"] == 8
    assert protocol["maximum_authorized_calls"] == 12
    assert [x["mode"] for x in protocol["execution_order"]] == ["fast"] * 4 + ["quality"] * 4
    assert len({q["id"] for q in protocol["questions"]}) == 4


def test_output_target_is_scoped_by_runner_contract():
    source = Path("evaluation/local_runtime_validation.py").read_text(encoding="utf-8")
    assert 'evaluation/results/rag_local_runtime_validation/recovery_r1' in source
    assert "output.parent != allowed" in source
