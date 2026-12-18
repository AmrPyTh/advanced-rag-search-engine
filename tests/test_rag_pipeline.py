from __future__ import annotations
import json
from dataclasses import FrozenInstanceError
import pytest
from src.context import ContextConfig
from src.generation.exceptions import (AuthenticationError,InvalidProviderResponseError,NetworkError,PermissionDeniedError,
 RateLimitError,RequestTimeoutError,SafetyBlockedError,ServiceUnavailableError,TruncatedResponseError,UnknownRequestOutcomeError)
from src.generation.types import GenerationCapabilities,GenerationResponse,ThinkingLevel,TokenUsage
from src.prompting import PromptConfig
from src.rag import *
from src.retrieval.types import RetrievalMode,RetrievalResult
from src.validation import FinalOutcomeStatus

class Retrieval:
 def __init__(self,results=None,error=None):self.results=[] if results is None else results;self.error=error;self.calls=[]
 def retrieve(self,question,**kwargs):
  self.calls.append((question,kwargs))
  if self.error:raise self.error
  return list(self.results)
class Provider:
 provider_id="synthetic";model_id="model";capabilities=GenerationCapabilities(True,True,True,True,tuple(ThinkingLevel))
 def __init__(self,raw=None,structured=None,error=None,usage=None):
  self.obj=structured or {"answer":"answer","sources":["S1"],"insufficient_evidence":False};self.raw=raw if raw is not None else json.dumps(self.obj,separators=(",",":"));self.error=error;self.usage=usage or TokenUsage(10,3,None,13);self.calls=[]
 def generate(self,request):
  self.calls.append(request)
  if self.error:raise self.error
  return GenerationResponse(self.raw,"synthetic","model","STOP",self.usage,None,2.0,self.obj,{})
 def stream(self,r):yield from ()
def rows(document="d",mode=RetrievalMode.QUALITY,count=2):
 return [RetrievalResult(f"c{i}",document,"f.pdf",i,f"e{i}",i,mode,1.0,"score",(),metadata={}) for i in range(1,count+1)]
def config(context_budget=2000,prompt_budget=5000,**generation):
 return RAGPipelineConfig(10,ContextConfig(5,context_budget),PromptConfig(prompt_budget,**generation))
def pipeline(retrieval=None,provider=None,cfg=None):return compose_rag_pipeline(retrieval or Retrieval(rows()),provider or Provider(),cfg or config())

def test_valid_default_quality_and_exact_invocations():
 r=Retrieval(rows());p=Provider();result=pipeline(r,p).ask("Question?")
 assert result.final_outcome.status is FinalOutcomeStatus.VALIDATED_ANSWER
 assert len(r.calls)==len(p.calls)==1 and r.calls[0][1]["mode"] is RetrievalMode.QUALITY
def test_explicit_fast_mode_forwarded_without_routing():
 r=Retrieval(rows(mode=RetrievalMode.FAST));result=pipeline(r).ask("Question?",RetrievalMode.FAST)
 assert result.retrieval_mode is RetrievalMode.FAST and r.calls[0][1]["mode"] is RetrievalMode.FAST
@pytest.mark.parametrize("question",["","  ",None,1])
def test_invalid_question(question):
 with pytest.raises(RAGRequestError):pipeline().ask(question)
def test_invalid_mode():
 with pytest.raises(RAGRequestError):pipeline().ask("Q?","auto")
def test_explicit_and_unset_generation_configuration_forwarded():
 p=Provider();pipeline(provider=p,cfg=config(max_output_tokens=12,thinking_level="low",timeout_seconds=4)).ask("Q?")
 assert (p.calls[0].max_output_tokens,p.calls[0].thinking_level,p.calls[0].timeout_seconds)==(12,ThinkingLevel.LOW,4)
 p2=Provider();pipeline(provider=p2).ask("Q?");assert p2.calls[0].max_output_tokens is None
def test_factory_construction_has_no_dependency_invocation():
 r=Retrieval(rows());p=Provider();made=pipeline(r,p);assert not r.calls and not p.calls and made.retrieval_service is r
def test_execution_diagnostics_and_order_all_succeed():
 result=pipeline().ask("Q?");d=result.diagnostics
 assert all(getattr(d,x) is StageState.SUCCEEDED for x in ("retrieval","context","prompt","pre_assessment","generation","citation","post_assessment","validation"))
 assert d.retrieved_count==2 and d.selected_count==2 and d.terminal_stage=="validation"
def test_exact_generation_request_from_prompt_reaches_provider_once():
 p=Provider();result=pipeline(provider=p).ask("Q?")
 assert len(p.calls)==1 and "USER_QUESTION_JSON=\"Q?\"" in p.calls[0].prompt
def test_provenance_and_citations_preserved():
 result=pipeline().ask("Q?");citation=result.final_outcome.citations[0]
 assert (citation.source_id,citation.chunk_id,citation.document_id)==("S1","c1","d")

def test_no_results_short_circuits_provider_and_validates_application_abstention():
 r=Retrieval([]);p=Provider();result=pipeline(r,p).ask("Q?")
 assert result.final_outcome.status is FinalOutcomeStatus.VALIDATED_ABSTENTION and not p.calls
 assert result.diagnostics.generation is StageState.NOT_APPLICABLE
def test_context_budget_short_circuit_is_budget_failure():
 p=Provider();result=pipeline(Retrieval(rows()),p,config(context_budget=1)).ask("Q?")
 assert result.final_outcome.status is FinalOutcomeStatus.BUDGET_FAILURE and not p.calls
def test_prompt_budget_short_circuit_is_budget_failure():
 p=Provider();result=pipeline(Retrieval(rows()),p,config(prompt_budget=1)).ask("Q?")
 assert result.final_outcome.status is FinalOutcomeStatus.BUDGET_FAILURE and not p.calls

@pytest.mark.parametrize("error",[AuthenticationError("x"),PermissionDeniedError("x"),RateLimitError("x"),ServiceUnavailableError("x"),NetworkError("x"),RequestTimeoutError("x"),UnknownRequestOutcomeError("x"),SafetyBlockedError("x"),TruncatedResponseError("x"),InvalidProviderResponseError("x")])
def test_generation_failures_preserved_no_retry_or_abstention(error):
 p=Provider(error=error);result=pipeline(provider=p).ask("Q?")
 assert result.final_outcome.status is FinalOutcomeStatus.OPERATIONAL_FAILURE and len(p.calls)==1
def test_unauthorized_mixed_duplicate_citations_fail():
 for sources in (["S999"],["S1","S999"],["S1","S1"]):
  obj={"answer":"a","sources":sources,"insufficient_evidence":False};result=pipeline(provider=Provider(structured=obj)).ask("Q?")
  assert result.final_outcome.status is FinalOutcomeStatus.CITATION_FAILURE
def test_malformed_invalid_and_missing_response_fail_validation():
 cases=[Provider(raw="{bad"),Provider(structured={"answer":1,"sources":[],"insufficient_evidence":True}),Provider(structured={"sources":[],"insufficient_evidence":True})]
 for p in cases:assert pipeline(provider=p).ask("Q?").final_outcome.status is FinalOutcomeStatus.RESPONSE_VALIDATION_FAILURE
def test_model_generated_abstention_and_partial_answer():
 for obj in ({"answer":"","sources":[],"insufficient_evidence":True},{"answer":"partial","sources":["S1"],"insufficient_evidence":True}):
  assert pipeline(provider=Provider(structured=obj)).ask("Q?").final_outcome.status is FinalOutcomeStatus.VALIDATED_ABSTENTION
def test_unsupported_claim_structurally_valid_not_verified():
 obj={"answer":"Unsupported factual claim","sources":["S1"],"insufficient_evidence":False};o=pipeline(provider=Provider(structured=obj)).ask("Q?").final_outcome
 assert o.status is FinalOutcomeStatus.VALIDATED_ANSWER and not o.factually_verified and not o.semantic_groundedness_verified
def test_retrieval_failure_terminal_prevents_downstream():
 r=Retrieval(error=RuntimeError("sensitive"));p=Provider();result=pipeline(r,p).ask("Q?")
 assert result.failure.stage=="retrieval" and not p.calls and result.final_outcome is None
 assert result.diagnostics.context is StageState.NOT_ATTEMPTED
def test_sequential_request_state_isolation_same_s1_different_mapping():
 r=Retrieval(rows("doc-A"));made=pipeline(r);a=made.ask("A?");r.results=rows("doc-B");b=made.ask("B?")
 assert a.final_outcome.citations[0].document_id=="doc-A" and b.final_outcome.citations[0].document_id=="doc-B"
def test_failure_then_success_and_success_then_failure_no_leakage():
 r=Retrieval(rows());p=Provider(error=ServiceUnavailableError("x"));made=pipeline(r,p);a=made.ask("A?");p.error=None;b=made.ask("B?")
 assert a.final_outcome.status is FinalOutcomeStatus.OPERATIONAL_FAILURE and b.final_outcome.status is FinalOutcomeStatus.VALIDATED_ANSWER
 p.error=ServiceUnavailableError("x");c=made.ask("C?");assert c.final_outcome.status is FinalOutcomeStatus.OPERATIONAL_FAILURE
def test_usage_preserved_and_missing_remains_none():
 usage=TokenUsage(4,2,1,7);r=pipeline(provider=Provider(usage=usage)).ask("Q?");assert r.usage==usage
 empty=TokenUsage();r=pipeline(provider=Provider(usage=empty)).ask("Q?");assert r.usage.total_tokens is None
def test_stage_timings_are_nonnegative_and_total_not_sum_claim():
 r=pipeline().ask("Q?");assert all(v>=0 for v in r.stage_durations_ms.values()) and r.total_duration_ms>=0
def test_result_and_diagnostics_immutable():
 r=pipeline().ask("Q?")
 with pytest.raises(FrozenInstanceError):r.total_duration_ms=0
 with pytest.raises(TypeError):r.stage_durations_ms["x"]=1
def test_architecture_has_no_gemini_evaluation_or_real_factory_import():
 import src.rag.pipeline as m
 names=" ".join(m.__dict__).lower()
 assert "geminiprovider" not in names and "evaluation" not in names and "create_retrieval_service" not in names
