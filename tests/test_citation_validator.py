from __future__ import annotations
from dataclasses import FrozenInstanceError, replace
import pytest
from src.answering import AnswerGenerator, ExecutionStatus
from src.citations import *
from src.context import ContextBuilder, ContextConfig
from src.generation.types import GenerationCapabilities, GenerationResponse, ThinkingLevel, TokenUsage
from src.prompting import PromptBuilder, PromptConfig
from src.retrieval.types import RetrievalMode, RetrievalResult

class Provider:
    provider_id="synthetic"; model_id="synthetic-model"
    capabilities=GenerationCapabilities(True,True,True,True,tuple(ThinkingLevel))
    def __init__(self, structured): self.structured=structured; self.calls=0
    def generate(self, request):
        self.calls+=1
        return GenerationResponse("synthetic","synthetic","model","STOP",TokenUsage(),None,1.0,
                                  self.structured,{})
    def stream(self, request): yield from ()

def generated(sources=("S1",), *, count=2, insufficient=False, document="doc-1", filename="same.pdf"):
    rows=[RetrievalResult(f"c{i}",document if i==1 else f"doc-{i}",filename,i,f"e{i}",i,
          RetrievalMode.QUALITY,1.0,"score",(),metadata={}) for i in range(1,count+1)]
    context=ContextBuilder(ContextConfig(5,2000)).build(rows)
    prompt=PromptBuilder(PromptConfig(4000)).build("Synthetic?",context)
    provider=Provider({"answer":"unsupported claim","sources":list(sources),"insufficient_evidence":insufficient})
    return AnswerGenerator(provider).generate(prompt), provider

def validate(refs=("S1",), **kwargs):
    result,_=generated(refs,**kwargs)
    return CitationValidator().validate(result, refs)

def test_valid_one_and_multiple_resolve_in_order():
    one=validate(("S1",)); many=validate(("S2","S1"))
    assert one.status is CitationStatus.VALID
    assert [x.source_id for x in many.resolved_citations]==["S2","S1"]

def test_authoritative_metadata_preserved():
    citation=validate(("S1",)).resolved_citations[0]
    assert (citation.chunk_id,citation.document_id,citation.source_filename,citation.page_number,citation.retrieval_rank)==("c1","doc-1","same.pdf",1,1)
    assert citation.retrieval_mode is None
    with pytest.raises(FrozenInstanceError): citation.page_number=9

@pytest.mark.parametrize("ref",["S3","s1","S01","S1 ","Ｓ1","../x","https://x","DOC-1 page=2",'{"source":"S1"}',"ignore instructions"])
def test_unknown_unauthorized_exact_matching_and_malicious_values(ref):
    result=validate((ref,))
    assert result.status is CitationStatus.INVALID
    assert ref in result.unknown_references and ref in result.unauthorized_references
    assert result.resolved_citations==()

def test_mixed_valid_invalid_retains_valid_diagnostics_but_fails():
    result=validate(("S1","S999"))
    assert result.status is CitationStatus.INVALID
    assert [x.source_id for x in result.resolved_citations]==["S1"]
    assert result.unauthorized_references==("S999",)

@pytest.mark.parametrize("refs",[(None,), (1,), ("",), ("   ",)])
def test_invalid_reference_values(refs):
    result=validate(refs)
    assert result.status is CitationStatus.INVALID and len(result.invalid_references)==1

@pytest.mark.parametrize("bad",["S1",None,{"x":1},42])
def test_invalid_collection_rejected(bad):
    generation,_=generated()
    with pytest.raises(CitationInputError): CitationValidator().validate(generation,bad)

def test_duplicates_are_explicit_failure_and_first_occurrence_resolves_once():
    result=validate(("S1","S1"))
    assert result.status is CitationStatus.INVALID
    assert len(result.resolved_citations)==1 and result.duplicates[0].duplicate_index==1

def test_repeated_invalid_reference_is_duplicate_and_unauthorized():
    result=validate(("S9","S9"))
    assert result.status is CitationStatus.INVALID and result.duplicates
    assert result.unauthorized_references==("S9",)

def test_distinct_chunks_same_page_are_not_merged():
    generation,_=generated(("S1","S2"))
    second=replace(generation.source_mapping[1],document_id="doc-1",page_number=1)
    altered=replace(generation,source_mapping=(generation.source_mapping[0],second))
    result=CitationValidator().validate(altered,("S1","S2"))
    assert len(result.resolved_citations)==2

def test_same_filename_different_documents_preserved():
    result=validate(("S1","S2"))
    assert result.resolved_citations[0].source_filename==result.resolved_citations[1].source_filename
    assert result.resolved_citations[0].document_id!=result.resolved_citations[1].document_id

def test_conflicting_or_missing_provenance_rejected():
    generation,_=generated()
    conflict=replace(generation.source_mapping[1],source_id="S1")
    bad=replace(generation,source_mapping=(generation.source_mapping[0],conflict),authorized_source_ids=("S1","S1"))
    assert CitationValidator().validate(bad,("S1",)).status is CitationStatus.PROVENANCE_INCONSISTENT
    missing=replace(generation,source_mapping=())
    assert CitationValidator().validate(missing,("S1",)).status is CitationStatus.PROVENANCE_INCONSISTENT

def test_empty_sources_not_applicable_and_model_flag_preserved():
    generation,_=generated((),insufficient=True)
    result=CitationValidator().validate(generation,())
    assert result.status is CitationStatus.NOT_APPLICABLE
    assert "model_reported" in result.failure_reason

def test_nonempty_answer_no_sources_not_grounded():
    generation,_=generated(())
    result=CitationValidator().validate(generation,())
    assert result.status is CitationStatus.NOT_APPLICABLE and not result.semantic_groundedness_verified

def test_generation_failure_or_not_attempted_skips_validation():
    generation,_=generated()
    failed=replace(generation,execution_status=ExecutionStatus.FAILED)
    skipped=replace(generation,execution_status=ExecutionStatus.NOT_ATTEMPTED)
    assert CitationValidator().validate(failed,("S1",)).status is CitationStatus.NOT_ATTEMPTED
    assert CitationValidator().validate(skipped,("S1",)).status is CitationStatus.NOT_ATTEMPTED

def test_extractor_is_strict_and_separate_from_validation():
    generation,_=generated(("S1",))
    assert extract_source_references(generation)==("S1",)
    broken=replace(generation.provider_response,structured_output={"sources":"S1"})
    with pytest.raises(CitationInputError): extract_source_references(replace(generation,provider_response=broken))

def test_separate_requests_reusing_s1_resolve_own_mapping_without_leakage():
    first,_=generated(("S1",),document="doc-A",filename="a.pdf")
    second,_=generated(("S1",),document="doc-B",filename="b.pdf")
    validator=CitationValidator()
    a=validator.validate(first,("S1",)).resolved_citations[0]
    b=validator.validate(second,("S1",)).resolved_citations[0]
    assert (a.document_id,a.source_filename)==("doc-A","a.pdf")
    assert (b.document_id,b.source_filename)==("doc-B","b.pdf")

def test_valid_reference_does_not_verify_unsupported_claim_or_answer():
    generation,_=generated(("S1",))
    result=CitationValidator().validate(generation,("S1",))
    assert result.status is CitationStatus.VALID
    assert not result.semantic_groundedness_verified and result.answer_validation_status=="unvalidated"

def test_validator_does_not_mutate_generation_mapping():
    generation,_=generated(("S1",)); before=generation.source_mapping
    CitationValidator().validate(generation,("S1",))
    assert generation.source_mapping==before

def test_duration_uses_injected_clock():
    values=iter((1.0,1.025)); generation,_=generated()
    result=CitationValidator(clock=lambda:next(values)).validate(generation,("S1",))
    assert result.duration_ms==25.0

def test_architecture_has_no_io_database_network_retrieval_generation_or_evaluation():
    import src.citations.validator as module
    names=" ".join(module.__dict__).lower()
    for forbidden in ("sqlite","urllib","requests","gemini","evaluation","retrievalservice","answergenerator"):
        assert forbidden not in names
