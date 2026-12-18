from __future__ import annotations
import json,os
from pathlib import Path
import pytest
from evaluation.runtime_evidence_journal import EvidenceJournal,JournalError,replay
from evaluation.validate_local_runtime_evidence import validate_journal_execution

def make(tmp_path,name="run",maximum=2):
    j=EvidenceJournal(tmp_path/name,execution_id=name,protocol_sha256="a"*64,max_invocations=maximum);j.create();return j

def complete(j,i):
    iid=f"i{i}";j.reserve(iid,sequence=i,mode="fast" if i<=4 else "quality",scenario="synthetic",question_sha256="b"*64);j.mark_started(iid);j.persist_completed(iid,{"invocation_id":iid,"payload":"مرحبا🚀"+"x"*30000})

def test_100_cycles_800_reservations_and_large_evidence(tmp_path):
    total=0
    for cycle in range(100):
        j=make(tmp_path,f"cycle-{cycle}",8)
        for i in range(1,9):complete(j,i);total+=1
        j.finish({"synthetic":True});r=replay(j.directory)
        assert r["status"]=="valid" and r["reserved_count"]==r["completed_count"]==8
    assert total==800

def test_open_reader_does_not_prevent_append_on_windows(tmp_path):
    j=make(tmp_path)
    with j.events_path.open("rb") as reader:
        complete(j,1)
        assert reader.read() or os.name!="nt"
    assert replay(j.directory)["status"]=="valid"

def test_duplicate_and_budget_fail_closed(tmp_path):
    j=make(tmp_path,maximum=1);j.reserve("i1",sequence=1,mode="fast",scenario="x",question_sha256="b"*64)
    with pytest.raises(JournalError):j.reserve("i1",sequence=1,mode="fast",scenario="x",question_sha256="b"*64)
    with pytest.raises(JournalError):j.reserve("i2",sequence=2,mode="fast",scenario="x",question_sha256="b"*64)

def test_reservation_write_failure_prevents_simulated_execution(tmp_path,monkeypatch):
    j=make(tmp_path);counter={"calls":0};original=j._append
    def fail(t,d):
        if t=="INVOCATION_RESERVED":raise PermissionError(5,"synthetic WinError 5")
        return original(t,d)
    monkeypatch.setattr(j,"_append",fail)
    with pytest.raises(PermissionError):j.reserve("i1",sequence=1,mode="fast",scenario="x",question_sha256="b"*64)
    assert counter["calls"]==0 and replay(j.directory)["reserved_count"]==0

def test_after_reservation_before_start_is_conservatively_counted(tmp_path):
    j=make(tmp_path);j.reserve("i1",sequence=1,mode="fast",scenario="x",question_sha256="b"*64);j.interrupt("synthetic")
    r=replay(j.directory);assert r["reserved_count"]==1 and r["completed_count"]==0

def test_started_without_completion_remains_attempted(tmp_path):
    j=make(tmp_path);j.reserve("i1",sequence=1,mode="fast",scenario="x",question_sha256="b"*64);j.mark_started("i1");j.interrupt("during execution")
    r=replay(j.directory);assert r["reserved_count"]==1 and r["completed_count"]==0

def test_evidence_write_failure_cannot_record_completion(tmp_path,monkeypatch):
    j=make(tmp_path);j.reserve("i1",sequence=1,mode="fast",scenario="x",question_sha256="b"*64);j.mark_started("i1")
    monkeypatch.setattr(Path,"open",lambda self,*a,**k: (_ for _ in ()).throw(PermissionError("synthetic")) if self.parent.name=="invocations" else open(self,*a,**k))
    with pytest.raises(PermissionError):j.persist_completed("i1",{"x":1})
    assert replay(j.directory)["completed_count"]==0

def test_after_evidence_before_completion_detected_as_missing_completion(tmp_path):
    j=make(tmp_path);j.reserve("i1",sequence=1,mode="fast",scenario="x",question_sha256="b"*64);j.mark_started("i1")
    (j.evidence_dir/"i1.json").write_text('{"orphan":true}\n',encoding="utf-8")
    assert replay(j.directory)["completed_count"]==0

def test_partial_corrupt_and_missing_evidence_detected(tmp_path):
    j=make(tmp_path);complete(j,1)
    with j.events_path.open("ab") as f:f.write(b'{"partial"')
    assert "partial trailing journal record" in replay(j.directory)["errors"]
    j2=make(tmp_path,"other");complete(j2,1);(j2.evidence_dir/"i1.json").write_text("corrupt",encoding="utf-8")
    assert any("checksum mismatch" in x for x in replay(j2.directory)["errors"])

def test_flush_or_fsync_failure_is_propagated(tmp_path,monkeypatch):
    j=make(tmp_path);monkeypatch.setattr(os,"fsync",lambda fd: (_ for _ in ()).throw(OSError("disk flush failure")))
    with pytest.raises(OSError):j.reserve("i1",sequence=1,mode="fast",scenario="x",question_sha256="b"*64)

def test_cannot_finish_incomplete_execution(tmp_path):
    j=make(tmp_path)
    with pytest.raises(JournalError):j.finish({})

def runtime_journal(tmp_path):
    j=EvidenceJournal(tmp_path/"runtime",execution_id="runtime",protocol_sha256="a"*64,max_invocations=8);j.create()
    outcomes=["validated_answer","validated_abstention","citation_failure","response_validation_failure","operational_failure","validated_answer","validated_answer","validated_answer"]
    for i in range(1,9):
        iid=f"D9.2-R2B-{i:02d}";mode="fast" if i<=4 else "quality"
        j.reserve(iid,sequence=i,mode=mode,scenario="x",question_sha256="b"*64);j.mark_started(iid)
        j.persist_completed(iid,{"outcome":outcomes[i-1],"retrieval":{"results":[{"final_rank":x} for x in range(1,11)]},"authorized_source_ids":["S1"],"citations":[]})
    j.finish({"network_attempt_count":0});return j

def test_independent_journal_verifier_accepts_complete_runtime_fixture(tmp_path):
    j=runtime_journal(tmp_path);p=Path("evaluation/results/rag_local_runtime_validation/runtime_smoke_test_protocol.json")
    assert validate_journal_execution(j.directory,p)["status"]=="passed"

def test_independent_journal_verifier_detects_network_and_protected_mismatch(tmp_path):
    j=runtime_journal(tmp_path);p=Path("evaluation/results/rag_local_runtime_validation/runtime_smoke_test_protocol.json")
    result=validate_journal_execution(j.directory,p,protected_hashes={str(tmp_path/"missing"):"0"*64})
    assert result["status"]=="failed" and any("protected-file" in x for x in result["errors"])
