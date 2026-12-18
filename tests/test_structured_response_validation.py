from __future__ import annotations
import json
from dataclasses import FrozenInstanceError,replace
import pytest
from src.abstention import AbstentionPolicy,DecisionStatus
from src.answering import AnswerGenerator,ExecutionStatus,GenerationFailure
from src.citations import CitationValidator
from src.context import ContextBuilder,ContextConfig
from src.generation.types import GenerationCapabilities,GenerationResponse,ThinkingLevel,TokenUsage
from src.prompting import PromptBuilder,PromptConfig
from src.retrieval.types import RetrievalMode,RetrievalResult
from src.validation import *

class Provider:
 provider_id="synthetic";model_id="model";capabilities=GenerationCapabilities(True,True,True,True,tuple(ThinkingLevel))
 def __init__(self,raw,structured,error=None):self.raw=raw;self.structured=structured;self.error=error;self.calls=0
 def generate(self,r):
  self.calls+=1
  if self.error:raise self.error
  return GenerationResponse(self.raw,"synthetic","model","STOP",TokenUsage(10,3,None,13),None,1.2,self.structured,{})
 def stream(self,r):yield from ()
def row(i=1):return RetrievalResult(f"c{i}","d","f.pdf",i,"e",i,RetrievalMode.QUALITY,1.0,"score",(),metadata={})
def ready(raw=None,structured=None,sources=("S1",),answer="answer",flag=False):
 obj={"answer":answer,"sources":list(sources),"insufficient_evidence":flag}
 if structured is None:structured=obj
 if raw is None:raw=json.dumps(obj,separators=(",",":"))
 ctx=ContextBuilder(ContextConfig(3,1000)).build([row()]);p=PromptBuilder(PromptConfig(4000)).build("Q?",ctx)
 provider=Provider(raw,structured);g=AnswerGenerator(provider).generate(p);c=CitationValidator().validate(g,sources);a=AbstentionPolicy().assess_post_generation(g,c)
 return g,c,a,provider
def outcome(**kwargs):
 g,c,a,_=ready(**kwargs);return StructuredResponseValidator().validate(g,c,a)

def test_valid_answer_and_abstention():
 assert outcome().status is FinalOutcomeStatus.VALIDATED_ANSWER
 assert outcome(answer="",sources=(),flag=True).status is FinalOutcomeStatus.VALIDATED_ABSTENTION
def test_partial_answer_abstention_is_preserved():
 o=outcome(answer="supported part",sources=("S1",),flag=True)
 assert o.status is FinalOutcomeStatus.VALIDATED_ABSTENTION and o.answer=="supported part"
@pytest.mark.parametrize("raw",["",'{bad','[]','42','true','{} trailing','{}{}','```json\n{}\n```','{"x":NaN}','{"x":Infinity}','{"answer":"a","answer":"b","sources":[],"insufficient_evidence":true}'])
def test_strict_json_rejections(raw):
 g,c,a,_=ready(raw=raw);o=StructuredResponseValidator().validate(g,c,a)
 assert o.status is FinalOutcomeStatus.RESPONSE_VALIDATION_FAILURE
def test_duplicate_nested_key_rejected():
 raw='{"answer":"a","sources":[],"insufficient_evidence":true,"x":{"a":1,"a":2}}'
 assert outcome(raw=raw).status is FinalOutcomeStatus.RESPONSE_VALIDATION_FAILURE
def test_raw_parsed_mismatch_detected():
 o=outcome(raw='{"answer":"raw","sources":["S1"],"insufficient_evidence":false}',structured={"answer":"other","sources":["S1"],"insufficient_evidence":False})
 assert o.reason_code=="RAW_PARSED_RESPONSE_MISMATCH"
@pytest.mark.parametrize("obj,reason",[
 ({"sources":[],"insufficient_evidence":True},"MISSING_OR_UNEXPECTED_FIELDS"),
 ({"answer":"a","insufficient_evidence":False},"MISSING_OR_UNEXPECTED_FIELDS"),
 ({"answer":"a","sources":[]},"MISSING_OR_UNEXPECTED_FIELDS"),
 ({"answer":1,"sources":[],"insufficient_evidence":True},"INVALID_ANSWER_TYPE"),
 ({"answer":"a","sources":"S1","insufficient_evidence":False},"INVALID_SOURCES_TYPE"),
 ({"answer":"a","sources":[1],"insufficient_evidence":False},"INVALID_SOURCE_REFERENCE_TYPE"),
 ({"answer":"a","sources":[],"insufficient_evidence":"false"},"INVALID_INSUFFICIENT_EVIDENCE_TYPE"),
 ({"answer":None,"sources":None,"insufficient_evidence":None},"INVALID_ANSWER_TYPE"),
 ({"answer":"a","sources":[],"insufficient_evidence":False,"extra":1},"MISSING_OR_UNEXPECTED_FIELDS")])
def test_exact_schema_validation(obj,reason):
 raw=json.dumps(obj);g,c,a,_=ready(raw=raw,structured=obj,sources=tuple(obj.get("sources",())) if isinstance(obj.get("sources"),list) else ())
 o=StructuredResponseValidator().validate(g,c,a);assert o.reason_code==reason
def test_unauthorized_mixed_and_duplicate_citations_fail():
 assert outcome(sources=("S999",)).status is FinalOutcomeStatus.CITATION_FAILURE
 assert outcome(sources=("S1","S999")).status is FinalOutcomeStatus.CITATION_FAILURE
 assert outcome(sources=("S1","S1")).status is FinalOutcomeStatus.CITATION_FAILURE
def test_citation_input_mismatch_is_inconsistent():
 g,c,a,_=ready();c=replace(c,original_references=())
 assert StructuredResponseValidator().validate(g,c,a).status is FinalOutcomeStatus.INCONSISTENT_PROVENANCE
def test_abstention_decision_mismatch_fails():
 g,c,a,_=ready();a=replace(a,status=DecisionStatus.ABSTENTION_CANDIDATE)
 assert StructuredResponseValidator().validate(g,c,a).reason_code=="ABSTENTION_DECISION_MISMATCH"
def test_wrong_policy_template_or_schema_identity_fails():
 g,c,a,_=ready()
 assert StructuredResponseValidator().validate(g,c,replace(a,policy_version="2")).status is FinalOutcomeStatus.INCONSISTENT_PROVENANCE
 assert StructuredResponseValidator().validate(replace(g,schema_version="2"),c,a).status is FinalOutcomeStatus.INCONSISTENT_PROVENANCE
 assert StructuredResponseValidator().validate(replace(g,template_version="2"),c,a).status is FinalOutcomeStatus.INCONSISTENT_PROVENANCE
def test_application_no_evidence_and_budget_outcomes_need_no_json():
 ctx=ContextBuilder(ContextConfig(2,100)).build([]);p=PromptBuilder(PromptConfig(1000)).build("Q?",ctx)
 provider=Provider("",None);g=AnswerGenerator(provider).generate(p);c=CitationValidator().validate(g,());a=AbstentionPolicy().assess_post_generation(g,c)
 o=StructuredResponseValidator().validate(g,c,a);assert o.status is FinalOutcomeStatus.VALIDATED_ABSTENTION and provider.calls==0
 ctx=ContextBuilder(ContextConfig(2,1)).build([row()]);p=PromptBuilder(PromptConfig(1000)).build("Q?",ctx);g=AnswerGenerator(provider).generate(p);c=CitationValidator().validate(g,());a=AbstentionPolicy().assess_post_generation(g,c)
 assert StructuredResponseValidator().validate(g,c,a).status is FinalOutcomeStatus.BUDGET_FAILURE
@pytest.mark.parametrize("category",["authentication","rate_limit","service_unavailable","network","timeout","unknown_outcome","safety_blocked","truncated_response","invalid_provider_response"])
def test_operational_failure_preserved(category):
 g,c,a,_=ready();g=replace(g,execution_status=ExecutionStatus.FAILED,failure=GenerationFailure(category,"safe",False),provider_response=None,generated_text=None)
 a=AbstentionPolicy().assess_post_generation(g,c);o=StructuredResponseValidator().validate(g,c,a)
 assert o.status is FinalOutcomeStatus.OPERATIONAL_FAILURE and o.diagnostics==(category,)
def test_failed_generation_cannot_have_success_decision():
 g,c,a,_=ready();g=replace(g,execution_status=ExecutionStatus.FAILED,failure=GenerationFailure("network","safe",True),provider_response=None)
 assert StructuredResponseValidator().validate(g,c,a).status is FinalOutcomeStatus.INCONSISTENT_PROVENANCE
def test_not_attempted_with_fabricated_output_rejected():
 g,c,a,_=ready();g=replace(g,execution_status=ExecutionStatus.NOT_ATTEMPTED)
 assert StructuredResponseValidator().validate(g,c,a).status is FinalOutcomeStatus.INCONSISTENT_PROVENANCE
def test_structurally_valid_unsupported_claim_never_factually_verified():
 o=outcome(answer="Unsupported synthetic factual claim")
 assert o.status is FinalOutcomeStatus.VALIDATED_ANSWER and not o.factually_verified and not o.semantic_groundedness_verified
def test_model_insufficient_flag_not_independently_verified():
 o=outcome(answer="",sources=(),flag=True)
 assert o.status is FinalOutcomeStatus.VALIDATED_ABSTENTION and not o.semantic_groundedness_verified
def test_final_outcome_immutable_and_deterministic():
 g,c,a,_=ready();v=StructuredResponseValidator();x=v.validate(g,c,a);y=v.validate(g,c,a);assert x==y
 with pytest.raises(FrozenInstanceError):x.answer="changed"
def test_parser_safeguards():
 with pytest.raises(StrictJsonError):parse_strict_json_object("{"+(' '*1_000_001)+"}")
 nested='0'
 for _ in range(66):nested='['+nested+']'
 with pytest.raises(StrictJsonError):parse_strict_json_object('{"x":'+nested+'}')
def test_architecture_no_io_network_database_retrieval_generation_evaluation():
 import src.validation.validator as m
 names=" ".join(m.__dict__).lower()
 for x in ("gemini","urllib","sqlite","evaluation","answergenerator","retrievalservice"):assert x not in names
