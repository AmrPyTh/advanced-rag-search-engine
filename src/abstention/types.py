from __future__ import annotations
from dataclasses import dataclass
from enum import Enum

class DecisionStatus(str, Enum):
    GENERATION_ELIGIBLE="generation_eligible"
    ANSWER_CANDIDATE="answer_candidate"
    ABSTENTION_CANDIDATE="abstention_candidate"
    NO_USABLE_EVIDENCE="no_usable_evidence"
    INVALID_RESPONSE="invalid_response"
    CITATION_FAILURE="citation_failure"
    BUDGET_FAILURE="budget_failure"
    OPERATIONAL_FAILURE="operational_failure"
    INVALID_INPUT="invalid_input"
    INCONSISTENT_PROVENANCE="inconsistent_provenance"

class DecisionStage(str, Enum): PRE_GENERATION="pre_generation"; POST_GENERATION="post_generation"
class ConsistencyStatus(str, Enum): CONSISTENT="consistent"; INCONSISTENT="inconsistent"; NOT_ASSESSED="not_assessed"

@dataclass(frozen=True)
class AbstentionDecision:
    status: DecisionStatus
    reason_code: str
    stage: DecisionStage
    generation_eligible: bool
    generation_attempted: bool
    evidence_available: bool
    model_reported_insufficient_evidence: bool | None
    citation_status: str | None
    response_consistency: ConsistencyStatus
    policy_id: str
    policy_version: str
    policy_checksum: str
    diagnostics: tuple[str,...]
    semantic_sufficiency_verified: bool=False
    factually_verified: bool=False
    trusted_final_answer: bool=False
