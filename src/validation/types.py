from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Any
from src.citations.types import ResolvedCitation
from src.generation.types import TokenUsage

class FinalOutcomeStatus(str,Enum):
    VALIDATED_ANSWER="validated_answer";VALIDATED_ABSTENTION="validated_abstention"
    RESPONSE_VALIDATION_FAILURE="response_validation_failure";CITATION_FAILURE="citation_failure"
    BUDGET_FAILURE="budget_failure";OPERATIONAL_FAILURE="operational_failure"
    INVALID_INPUT="invalid_input";INCONSISTENT_PROVENANCE="inconsistent_provenance"
@dataclass(frozen=True)
class ParsedResponse:
    answer:str;sources:tuple[str,...];insufficient_evidence:bool
@dataclass(frozen=True)
class FinalResponseOutcome:
    status:FinalOutcomeStatus;reason_code:str;answer:str|None
    citations:tuple[ResolvedCitation,...];insufficient_evidence:bool|None
    abstention_origin:str|None;generation_attempted:bool
    provider_id:str|None;model_id:str|None;template_id:str;template_version:str
    schema_id:str;schema_version:str;policy_id:str;policy_version:str
    validator_id:str;validator_version:str;validator_checksum:str
    usage:TokenUsage;retrieval_mode:str|None;diagnostics:tuple[str,...]
    parsed_response:ParsedResponse|None
    semantic_groundedness_verified:bool=False;factually_verified:bool=False
    citation_completeness_verified:bool=False
