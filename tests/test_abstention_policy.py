from __future__ import annotations
from dataclasses import FrozenInstanceError, replace
import pytest
from src.abstention import *
from src.answering import AnswerGenerator, ExecutionStatus, GenerationFailure, ResponseValidationStatus
from src.citations import CitationStatus, CitationValidator
from src.context import ContextBuilder, ContextConfig
from src.generation.types import GenerationCapabilities, GenerationResponse, ThinkingLevel, TokenUsage
from src.prompting import PromptBuilder, PromptConfig, PromptStatus
from src.retrieval.types import RetrievalMode, RetrievalResult

class Provider:
    provider_id="synthetic";model_id="model"
    capabilities=GenerationCapabilities(True,True,True,True,tuple(ThinkingLevel))
    def __init__(self,structured):self.structured=structured;self.calls=0
    def generate(self,r):
        self.calls+=1;return GenerationResponse("json","synthetic","model","STOP",TokenUsage(),None,1.0,self.structured,{})
    def stream(self,r):yield from ()
def row(i=1,score=1.0):return RetrievalResult(f"c{i}","d","f.pdf",i,f"e{i}",i,RetrievalMode.QUALITY,score,"score",(),metadata={})
def context(count=1,budget=2000):return ContextBuilder(ContextConfig(10,budget)).build([row(i) for i in range(1,count+1)])
def prompt(ctx=None,budget=4000):return PromptBuilder(PromptConfig(budget)).build("Synthetic?",ctx or context())
def generated(answer="answer",sources=("S1",),flag=False,count=1):
    p=prompt(context(count)); provider=Provider({"answer":answer,"sources":list(sources),"insufficient_evidence":flag})
    g=AnswerGenerator(provider).generate(p); c=CitationValidator().validate(g,sources);return g,c,provider

def test_pre_ready_is_generation_eligible_without_provider_call():
    ctx=context();p=prompt(ctx);d=AbstentionPolicy().assess_pre_generation(ctx,p)
    assert d.status is DecisionStatus.GENERATION_ELIGIBLE and d.generation_eligible
def test_pre_no_results_and_empty_context():
    ctx=ContextBuilder(ContextConfig(2,100)).build([]);p=prompt(ctx)
    d=AbstentionPolicy().assess_pre_generation(ctx,p)
    assert d.status is DecisionStatus.NO_USABLE_EVIDENCE and d.reason_code=="NO_RETRIEVAL_RESULTS"
def test_pre_context_budget_failure_precedes_empty():
    ctx=context(budget=1);p=prompt(ctx);d=AbstentionPolicy().assess_pre_generation(ctx,p)
    assert d.status is DecisionStatus.BUDGET_FAILURE
def test_pre_full_prompt_budget_failure():
    ctx=context();p=prompt(ctx,budget=1);d=AbstentionPolicy().assess_pre_generation(ctx,p)
    assert p.status is PromptStatus.BUDGET_EXCEEDED and d.status is DecisionStatus.BUDGET_FAILURE
def test_pre_missing_request_or_invalid_prompt():
    ctx=context();p=replace(prompt(ctx),generation_request=None)
    assert AbstentionPolicy().assess_pre_generation(ctx,p).status is DecisionStatus.INVALID_INPUT
    assert AbstentionPolicy().assess_pre_generation(None,p).status is DecisionStatus.INVALID_INPUT
def test_pre_inconsistent_provenance_has_highest_precedence():
    ctx=context();p=replace(prompt(ctx),included_source_ids=("S9",))
    assert AbstentionPolicy().assess_pre_generation(ctx,p).status is DecisionStatus.INCONSISTENT_PROVENANCE

def test_consistent_answer_candidate():
    g,c,_=generated();d=AbstentionPolicy().assess_post_generation(g,c)
    assert d.status is DecisionStatus.ANSWER_CANDIDATE and d.response_consistency is ConsistencyStatus.CONSISTENT
    assert not d.factually_verified and not d.trusted_final_answer
@pytest.mark.parametrize("answer,sources,reason",[("",(),"FULL_ABSTENTION_CANDIDATE"),("Cannot fully answer",(),"PARTIAL_OR_EXPLANATORY_ABSTENTION_CANDIDATE"),("Supported part",("S1",),"PARTIAL_OR_EXPLANATORY_ABSTENTION_CANDIDATE")])
def test_consistent_abstention_and_partial_candidates(answer,sources,reason):
    g,c,_=generated(answer,sources,True);d=AbstentionPolicy().assess_post_generation(g,c)
    assert d.status is DecisionStatus.ABSTENTION_CANDIDATE and d.reason_code==reason
@pytest.mark.parametrize("answer,sources,flag,reason",[("",("S1",),True,"EMPTY_ANSWER_WITH_SOURCES_AND_INSUFFICIENT_FLAG"),("",(),False,"EMPTY_ANSWER_WITH_SUFFICIENT_FLAG"),("answer",(),False,"ANSWER_WITHOUT_SOURCES")])
def test_inconsistent_answer_flag_source_combinations(answer,sources,flag,reason):
    g,c,_=generated(answer,sources,flag);d=AbstentionPolicy().assess_post_generation(g,c)
    assert d.status is DecisionStatus.INVALID_RESPONSE and d.reason_code==reason
@pytest.mark.parametrize("structured",[{}, {"answer":1,"sources":[],"insufficient_evidence":True},{"answer":"","sources":"S1","insufficient_evidence":True},{"answer":"","sources":[],"insufficient_evidence":"true"}])
def test_missing_or_invalid_field_types_are_malformed(structured):
    p=prompt();provider=Provider(structured);g=AnswerGenerator(provider).generate(p)
    c=CitationValidator().validate(g,())
    assert AbstentionPolicy().assess_post_generation(g,c).status is DecisionStatus.INVALID_RESPONSE
def test_invalid_citations_override_insufficient_flag():
    g,c,_=generated("Cannot answer",("S999",),True);d=AbstentionPolicy().assess_post_generation(g,c)
    assert d.status is DecisionStatus.CITATION_FAILURE
def test_duplicate_citation_policy_preserved():
    g,c,_=generated("answer",("S1","S1"),False);d=AbstentionPolicy().assess_post_generation(g,c)
    assert c.status is CitationStatus.INVALID and d.status is DecisionStatus.CITATION_FAILURE
def test_response_citation_input_mismatch_is_provenance_failure():
    g,_,_=generated();c=CitationValidator().validate(g,())
    assert AbstentionPolicy().assess_post_generation(g,c).status is DecisionStatus.INCONSISTENT_PROVENANCE
def test_citation_provenance_inconsistency_precedes_response():
    g,c,_=generated();c=replace(c,status=CitationStatus.PROVENANCE_INCONSISTENT)
    assert AbstentionPolicy().assess_post_generation(g,c).status is DecisionStatus.INCONSISTENT_PROVENANCE

@pytest.mark.parametrize("category",["authentication","permission","configuration","rate_limit","service_unavailable","network","timeout","unknown_outcome","safety_blocked","truncated_response","invalid_provider_response"])
def test_operational_failures_never_become_abstention(category):
    g,c,_=generated();failure=GenerationFailure(category,"safe",False)
    g=replace(g,execution_status=ExecutionStatus.FAILED,failure=failure,provider_response=None,generated_text=None)
    d=AbstentionPolicy().assess_post_generation(g,c)
    assert d.status is DecisionStatus.OPERATIONAL_FAILURE and d.model_reported_insufficient_evidence is None
def test_provider_failure_precedes_missing_response_fields():
    g,c,_=generated();g=replace(g,execution_status=ExecutionStatus.FAILED,failure=GenerationFailure("service_unavailable","safe",True),provider_response=None)
    assert AbstentionPolicy().assess_post_generation(g,c).status is DecisionStatus.OPERATIONAL_FAILURE
def test_not_attempted_budget_and_no_evidence_distinct():
    g,c,_=generated();g1=replace(g,execution_status=ExecutionStatus.NOT_ATTEMPTED,not_attempted_reason="budget exceeded")
    g2=replace(g,execution_status=ExecutionStatus.NOT_ATTEMPTED,not_attempted_reason="no evidence")
    p=AbstentionPolicy();assert p.assess_post_generation(g1,c).status is DecisionStatus.BUDGET_FAILURE
    assert p.assess_post_generation(g2,c).status is DecisionStatus.NO_USABLE_EVIDENCE

@pytest.mark.parametrize("score",[-100.0,999.0])
def test_retrieval_scores_never_change_decision(score):
    ctx=ContextBuilder(ContextConfig(2,2000)).build([row(score=score)]);p=prompt(ctx)
    assert AbstentionPolicy().assess_pre_generation(ctx,p).status is DecisionStatus.GENERATION_ELIGIBLE
def test_large_evidence_count_does_not_claim_sufficiency():
    ctx=context(10);d=AbstentionPolicy().assess_pre_generation(ctx,prompt(ctx))
    assert d.status is DecisionStatus.GENERATION_ELIGIBLE and not d.semantic_sufficiency_verified
def test_valid_citations_with_unsupported_claim_not_verified():
    g,c,_=generated("Unsupported factual claim",("S1",),False);d=AbstentionPolicy().assess_post_generation(g,c)
    assert d.status is DecisionStatus.ANSWER_CANDIDATE and not d.factually_verified
def test_policy_version_checksum_deterministic():
    assert POLICY_ID=="evidence_abstention" and POLICY_VERSION=="1.0.0" and len(policy_checksum())==64
def test_decision_immutable_and_cross_request_stateless():
    p=AbstentionPolicy();g,c,_=generated();a=p.assess_post_generation(g,c);b=p.assess_post_generation(g,c)
    assert a==b
    with pytest.raises(FrozenInstanceError):a.status=DecisionStatus.INVALID_INPUT
def test_architecture_has_no_io_provider_retrieval_citation_execution_or_evaluation():
    import src.abstention.policy as m
    names=" ".join(m.__dict__).lower()
    for x in ("gemini","urllib","sqlite","evaluation","answergenerator","citationvalidator","retrievalservice"):assert x not in names
