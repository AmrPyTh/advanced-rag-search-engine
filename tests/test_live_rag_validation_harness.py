import json
import urllib.request
from pathlib import Path
import pytest
from evaluation.run_live_rag_validation import (
    GuardedGeminiTransport, JournaledRetrieval, RecordingContextBuilder, _select_scenarios, _verify_authorization,
    ALLOWED_PATH, atomic_json,
)
from src.context import ContextConfig
from src.retrieval.types import RetrievalMode, RetrievalResult

def test_transport_rejects_nonapproved_destination_before_attempt():
    transport=GuardedGeminiTransport()
    request=urllib.request.Request("https://example.com/",data=b"{}",method="POST")
    with pytest.raises(RuntimeError,match="destination forbidden"): transport(request,timeout=1)
    assert transport.attempts == []

def test_transport_rejects_discovery_and_count_tokens():
    transport=GuardedGeminiTransport()
    for path in ("/v1beta/models", "/v1beta/models/gemini-3.6-flash:countTokens"):
        request=urllib.request.Request("https://generativelanguage.googleapis.com"+path,data=b"{}",method="POST")
        with pytest.raises(RuntimeError): transport(request,timeout=1)
    assert transport.attempts == []

def test_atomic_json_refuses_overwrite(tmp_path: Path):
    path=tmp_path/"evidence.json"; atomic_json(path,{"safe":True})
    with pytest.raises(FileExistsError): atomic_json(path,{"safe":False})
    assert json.loads(path.read_text()) == {"safe":True}

def test_approved_path_is_exact():
    assert ALLOWED_PATH == "/v1beta/models/gemini-3.6-flash:generateContent"

class _Journal:
    def __init__(self): self.completed=[]
    def reserve(self,*args,**kwargs): pass
    def mark_started(self,*args,**kwargs): pass
    def persist_completed(self,iid,evidence): self.completed.append((iid,evidence))

class _Retrieval:
    quality_initialized=False
    def __init__(self,result): self.result=result
    def retrieve(self,*args,**kwargs): return [self.result]

def _result(rank=1):
    return RetrievalResult("chunk-1","doc-1","source.pdf",2,"evidence",rank,RetrievalMode.FAST,
                           0.75,"cosine_similarity",("dense",),1,0.75,None,None,None,{"key":"value"})

def test_retrieval_evidence_preserves_scores_provenance_metadata_and_text():
    journal=_Journal(); wrapper=JournaledRetrieval(_Retrieval(_result()),journal)
    wrapper.current={"id":"MVP-02","sequence":2,"mode":"fast","objective":"regression"}
    wrapper.retrieve("question",result_limit=10,mode=RetrievalMode.FAST)
    evidence=journal.completed[0][1]; row=evidence["results"][0]
    assert row["score"] == 0.75 and row["score_type"] == "cosine_similarity"
    assert row["candidate_sources"] == ["dense"] and row["dense_source_rank"] == 1
    assert row["metadata"] == {"key":"value"} and row["text"] == "evidence"

def test_context_capture_preserves_selected_evidence_and_exclusions():
    builder=RecordingContextBuilder(ContextConfig(1,2000))
    value=builder.build([_result(1), RetrievalResult("chunk-2","doc-1","source.pdf",3,"other",2,
        RetrievalMode.FAST,0.5,"cosine_similarity",("dense",),2,0.5,None,None,None,{})])
    capture=builder.calls[0]
    assert value.selected_evidence_count == 1
    assert capture["selected"][0]["chunk_id"] == "chunk-1"
    assert capture["excluded"] == [{"chunk_id":"chunk-2","original_rank":2,"reason":"item_limit"}]

def test_live_execution_requires_matching_owner_authorization(tmp_path: Path):
    protocol=b'{"phase":"MVP"}'
    with pytest.raises(RuntimeError,match="owner authorization artifact"):
        _verify_authorization(protocol,None)
    path=tmp_path/"authorization.json"
    path.write_text(json.dumps({"status":"owner_approved","protocol_sha256":"wrong",
        "maximum_retrieval_invocations":4,"maximum_generation_requests":4}))
    with pytest.raises(RuntimeError,match="does not match"):
        _verify_authorization(protocol,path)

def test_continuation_selects_only_frozen_remaining_scenario_with_budget():
    protocol={"scenarios":[{"id":f"MVP-0{i}"} for i in range(1,5)]}
    assert [x["id"] for x in _select_scenarios(protocol,("MVP-04",),3,3)] == ["MVP-04"]
    with pytest.raises(RuntimeError,match="budget would be exceeded"):
        _select_scenarios(protocol,("MVP-03","MVP-04"),3,3)
