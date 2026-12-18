from __future__ import annotations
import copy,hashlib,json
from pathlib import Path
import pytest
from evaluation.local_runtime_validation import atomic_write_json
from evaluation.validate_local_runtime_evidence import validate

def test_large_unicode_atomic_roundtrip(tmp_path):
    p=tmp_path/"large.json"; value={"text":"مرحبا Δ 🚀"*10000,"records":[{"nested":{"x":list(range(100))}}]*20}
    digest=atomic_write_json(p,value,overwrite=False)
    assert json.loads(p.read_text(encoding="utf-8"))==value
    assert digest==hashlib.sha256(p.read_bytes()).hexdigest() and p.stat().st_size>100000

def test_missing_directory_and_existing_file_protected(tmp_path):
    with pytest.raises(FileNotFoundError):atomic_write_json(tmp_path/"missing"/"x.json",{})
    p=tmp_path/"x.json";atomic_write_json(p,{"a":1},overwrite=False)
    with pytest.raises(FileExistsError):atomic_write_json(p,{"a":2},overwrite=False)
    assert json.loads(p.read_text())=={"a":1}

def test_write_failure_preserves_existing(monkeypatch,tmp_path):
    p=tmp_path/"x.json";atomic_write_json(p,{"old":True})
    import evaluation.local_runtime_validation as m
    monkeypatch.setattr(m.os,"replace",lambda *a: (_ for _ in ()).throw(OSError("fail")))
    with pytest.raises(OSError):atomic_write_json(p,{"new":True})
    assert json.loads(p.read_text())=={"old":True}

def fixture(tmp_path):
    protocol=Path("evaluation/results/rag_local_runtime_validation/runtime_smoke_test_protocol.json")
    records=[]
    outcomes=["validated_answer","validated_abstention","citation_failure","response_validation_failure","operational_failure","validated_answer","validated_answer","validated_answer"]
    scenarios=["valid_answer","model_abstention","unauthorized_citation","malformed_response","provider_failure","valid_answer","unsupported_claim","valid_answer"]
    for i in range(8):
        mode="fast" if i<4 else "quality"
        records.append({"invocation_id":f"i{i}","sequence":i+1,"question_id":f"q{i%4}","mode":mode,"mock_scenario":scenarios[i],"outcome":outcomes[i],"diagnostics":{},"stage_durations_ms":{"retrieval":1.0},"total_duration_ms":1.0,"retrieval":{"result_limit":10,"results":[{"final_rank":j,"score":1.0,"score_type":"x"} for j in range(1,11)]},"context":{"selected":[],"estimated_context_tokens":10},"authorized_source_ids":["S1"],"provider_called":True,"citations":[]})
    evidence={"status":"complete","protocol_sha256":hashlib.sha256(protocol.read_bytes()).hexdigest(),"records":records,"network_attempt_count":0,"resource_lifecycle":{"embedding_model_initializations":1,"bm25_initializations":1,"bm25_inference_count":4,"cross_encoder_initializations":1,"cross_encoder_inference_count":4,"mock_provider_invocations":8}}
    ledger={"status":"complete","attempted_count":8,"completed_count":8}
    ep=tmp_path/"e.json";lp=tmp_path/"l.json";atomic_write_json(ep,evidence);atomic_write_json(lp,ledger)
    return ep,lp,protocol,evidence,ledger

def test_validator_accepts_complete_fixture(tmp_path):
    ep,lp,p,_,_=fixture(tmp_path);assert validate(ep,lp,p)["status"]=="passed"

@pytest.mark.parametrize("mutation,needle",[
 (lambda e,l:e["records"].pop(),"incorrect invocation count"),
 (lambda e,l:e["records"].__setitem__(1,copy.deepcopy(e["records"][0])),"duplicate invocation identifiers"),
 (lambda e,l:e["records"][0].pop("context"),"missing mandatory fields"),
 (lambda e,l:e.__setitem__("status","incomplete"),"incomplete execution"),
 (lambda e,l:e["records"][0].__setitem__("sequence",8),"invalid stage/order"),
 (lambda e,l:e["records"][0].__setitem__("outcome","wrong"),"incorrect final outcome"),
 (lambda e,l:e["records"][0]["stage_durations_ms"].__setitem__("retrieval",-1),"invalid timing"),
 (lambda e,l:e.__setitem__("network_attempt_count",1),"network isolation violation"),
 (lambda e,l:e["records"][0]["retrieval"].__setitem__("result_limit",11),"retrieval budget/results violation"),
])
def test_validator_rejects_faults(tmp_path,mutation,needle):
    ep,lp,p,e,l=fixture(tmp_path);mutation(e,l);atomic_write_json(ep,e);atomic_write_json(lp,l)
    result=validate(ep,lp,p);assert result["status"]=="failed" and any(needle in x for x in result["errors"])
