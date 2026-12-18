from __future__ import annotations
import hashlib, json
from collections.abc import Mapping
from src.answering.types import AnswerGenerationResult, ExecutionStatus
from src.citations.types import CitationStatus, CitationValidationResult
from src.context.types import ContextResult
from src.prompting.types import PromptResult, PromptStatus
from .types import AbstentionDecision, ConsistencyStatus, DecisionStage, DecisionStatus

POLICY_ID="evidence_abstention"; POLICY_VERSION="1.0.0"
_RULES=("integrity>operational>budget/no-evidence>response-shape>citation>consistency;"
        "true flag permits explanatory abstention or supported partial answer; no scores or thresholds")
def policy_checksum(): return hashlib.sha256(_RULES.encode()).hexdigest()
class AbstentionInputError(ValueError): pass

class AbstentionPolicy:
    def assess_pre_generation(self, context: ContextResult, prompt: PromptResult) -> AbstentionDecision:
        if not isinstance(context,ContextResult) or not isinstance(prompt,PromptResult):
            return self._decision(DecisionStatus.INVALID_INPUT,"INVALID_INPUT",DecisionStage.PRE_GENERATION,False,False,False,None,None,ConsistencyStatus.NOT_ASSESSED)
        context_ids=tuple(x.source_id for x in context.source_mapping)
        if prompt.included_source_ids!=context_ids:
            return self._decision(DecisionStatus.INCONSISTENT_PROVENANCE,"CONTEXT_PROMPT_PROVENANCE_MISMATCH",DecisionStage.PRE_GENERATION,False,False,bool(context.selected_evidence),None,None,ConsistencyStatus.NOT_ASSESSED)
        if context.context_empty:
            if context.budget_exhausted:
                return self._decision(DecisionStatus.BUDGET_FAILURE,"CONTEXT_BUDGET_EXCLUDED_ALL_EVIDENCE",DecisionStage.PRE_GENERATION,False,False,False,None,None,ConsistencyStatus.NOT_ASSESSED)
            return self._decision(DecisionStatus.NO_USABLE_EVIDENCE,"NO_RETRIEVAL_RESULTS" if context.empty_reason=="no_results" else "NO_USABLE_EVIDENCE",DecisionStage.PRE_GENERATION,False,False,False,None,None,ConsistencyStatus.NOT_ASSESSED)
        if prompt.status is PromptStatus.BUDGET_EXCEEDED:
            return self._decision(DecisionStatus.BUDGET_FAILURE,"FULL_PROMPT_BUDGET_EXCEEDED",DecisionStage.PRE_GENERATION,False,False,True,None,None,ConsistencyStatus.NOT_ASSESSED)
        if prompt.status is not PromptStatus.READY or prompt.generation_request is None:
            return self._decision(DecisionStatus.INVALID_INPUT,"PROMPT_NOT_READY",DecisionStage.PRE_GENERATION,False,False,True,None,None,ConsistencyStatus.NOT_ASSESSED)
        return self._decision(DecisionStatus.GENERATION_ELIGIBLE,"READY_PROMPT_WITH_EVIDENCE",DecisionStage.PRE_GENERATION,True,False,True,None,None,ConsistencyStatus.NOT_ASSESSED)

    def assess_post_generation(self, generation: AnswerGenerationResult, citation: CitationValidationResult) -> AbstentionDecision:
        if not isinstance(generation,AnswerGenerationResult) or not isinstance(citation,CitationValidationResult):
            return self._decision(DecisionStatus.INVALID_INPUT,"INVALID_INPUT",DecisionStage.POST_GENERATION,False,False,False,None,None,ConsistencyStatus.NOT_ASSESSED)
        evidence=bool(generation.authorized_source_ids)
        if citation.authorized_source_ids!=generation.authorized_source_ids:
            return self._decision(DecisionStatus.INCONSISTENT_PROVENANCE,"GENERATION_CITATION_PROVENANCE_MISMATCH",DecisionStage.POST_GENERATION,False,generation.execution_status is not ExecutionStatus.NOT_ATTEMPTED,evidence,None,citation.status.value,ConsistencyStatus.NOT_ASSESSED)
        if generation.execution_status is ExecutionStatus.FAILED:
            category=generation.failure.category if generation.failure else "unknown"
            return self._decision(DecisionStatus.OPERATIONAL_FAILURE,f"PROVIDER_{category.upper()}",DecisionStage.POST_GENERATION,False,True,evidence,None,citation.status.value,ConsistencyStatus.NOT_ASSESSED,(f"retryable={bool(generation.failure and generation.failure.retryable)}",))
        if generation.execution_status is ExecutionStatus.NOT_ATTEMPTED:
            reason=generation.not_attempted_reason or "not_attempted"
            status=DecisionStatus.BUDGET_FAILURE if "budget" in reason else DecisionStatus.NO_USABLE_EVIDENCE
            return self._decision(status,"GENERATION_NOT_ATTEMPTED_BUDGET" if status is DecisionStatus.BUDGET_FAILURE else "GENERATION_NOT_ATTEMPTED_NO_EVIDENCE",DecisionStage.POST_GENERATION,False,False,evidence,None,citation.status.value,ConsistencyStatus.NOT_ASSESSED)
        if citation.status is CitationStatus.PROVENANCE_INCONSISTENT:
            return self._decision(DecisionStatus.INCONSISTENT_PROVENANCE,"CITATION_PROVENANCE_INCONSISTENT",DecisionStage.POST_GENERATION,False,True,evidence,None,citation.status.value,ConsistencyStatus.NOT_ASSESSED)
        parsed=generation.provider_response.structured_output if generation.provider_response else None
        fields=self._fields(parsed)
        if fields is None:
            return self._decision(DecisionStatus.INVALID_RESPONSE,"MALFORMED_PROVISIONAL_RESPONSE",DecisionStage.POST_GENERATION,False,True,evidence,None,citation.status.value,ConsistencyStatus.INCONSISTENT)
        answer,sources,insufficient=fields
        if tuple(sources)!=citation.original_references:
            return self._decision(DecisionStatus.INCONSISTENT_PROVENANCE,"RESPONSE_CITATION_INPUT_MISMATCH",DecisionStage.POST_GENERATION,False,True,evidence,insufficient,citation.status.value,ConsistencyStatus.INCONSISTENT)
        if citation.status is CitationStatus.INVALID:
            return self._decision(DecisionStatus.CITATION_FAILURE,"INVALID_CITATION_REFERENCES",DecisionStage.POST_GENERATION,False,True,evidence,insufficient,citation.status.value,ConsistencyStatus.INCONSISTENT)
        has_answer=bool(answer.strip()); has_sources=bool(sources)
        if insufficient:
            if not has_answer and has_sources:
                return self._decision(DecisionStatus.INVALID_RESPONSE,"EMPTY_ANSWER_WITH_SOURCES_AND_INSUFFICIENT_FLAG",DecisionStage.POST_GENERATION,False,True,evidence,True,citation.status.value,ConsistencyStatus.INCONSISTENT)
            reason="PARTIAL_OR_EXPLANATORY_ABSTENTION_CANDIDATE" if has_answer else "FULL_ABSTENTION_CANDIDATE"
            return self._decision(DecisionStatus.ABSTENTION_CANDIDATE,reason,DecisionStage.POST_GENERATION,False,True,evidence,True,citation.status.value,ConsistencyStatus.CONSISTENT)
        if not has_answer:
            return self._decision(DecisionStatus.INVALID_RESPONSE,"EMPTY_ANSWER_WITH_SUFFICIENT_FLAG",DecisionStage.POST_GENERATION,False,True,evidence,False,citation.status.value,ConsistencyStatus.INCONSISTENT)
        if not has_sources:
            return self._decision(DecisionStatus.INVALID_RESPONSE,"ANSWER_WITHOUT_SOURCES",DecisionStage.POST_GENERATION,False,True,evidence,False,citation.status.value,ConsistencyStatus.INCONSISTENT)
        if citation.status is not CitationStatus.VALID:
            return self._decision(DecisionStatus.CITATION_FAILURE,"CITATIONS_NOT_VALID",DecisionStage.POST_GENERATION,False,True,evidence,False,citation.status.value,ConsistencyStatus.INCONSISTENT)
        return self._decision(DecisionStatus.ANSWER_CANDIDATE,"UNVALIDATED_ANSWER_WITH_VALID_REFERENCES",DecisionStage.POST_GENERATION,False,True,evidence,False,citation.status.value,ConsistencyStatus.CONSISTENT)

    @staticmethod
    def _fields(value):
        if not isinstance(value,Mapping) or not all(k in value for k in ("answer","sources","insufficient_evidence")): return None
        a,s,i=value["answer"],value["sources"],value["insufficient_evidence"]
        if not isinstance(a,str) or not isinstance(s,(list,tuple)) or any(not isinstance(x,str) for x in s) or type(i) is not bool: return None
        return a,tuple(s),i
    @staticmethod
    def _decision(status,reason,stage,eligible,attempted,evidence,flag,citation,consistency,diagnostics=()):
        return AbstentionDecision(status,reason,stage,eligible,attempted,evidence,flag,citation,consistency,POLICY_ID,POLICY_VERSION,policy_checksum(),tuple(diagnostics))
