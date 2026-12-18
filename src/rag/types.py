from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Mapping
from src.generation.types import TokenUsage
from src.retrieval.types import RetrievalMode
from src.validation.types import FinalResponseOutcome

class StageState(str,Enum): NOT_ATTEMPTED="not_attempted";SUCCEEDED="succeeded";FAILED="failed";NOT_APPLICABLE="not_applicable"
@dataclass(frozen=True)
class PipelineDiagnostics:
    retrieval:StageState;context:StageState;prompt:StageState;pre_assessment:StageState
    generation:StageState;citation:StageState;post_assessment:StageState;validation:StageState
    retrieved_count:int;selected_count:int;generation_eligible:bool;terminal_stage:str;final_outcome:str|None
@dataclass(frozen=True)
class PipelineFailure:
    stage:str;category:str;message:str;retryable:bool=False
@dataclass(frozen=True)
class RAGPipelineResult:
    final_outcome:FinalResponseOutcome|None
    retrieval_mode:RetrievalMode
    diagnostics:PipelineDiagnostics
    stage_durations_ms:Mapping[str,float]
    total_duration_ms:float
    usage:TokenUsage
    failure:PipelineFailure|None=None
