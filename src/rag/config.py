from __future__ import annotations
from dataclasses import dataclass
from src.context import ContextConfig
from src.prompting import PromptConfig
@dataclass(frozen=True)
class RAGPipelineConfig:
    retrieval_result_limit:int
    context:ContextConfig
    prompt:PromptConfig
    def __post_init__(self):
        if type(self.retrieval_result_limit) is not int or self.retrieval_result_limit<=0:raise ValueError("retrieval_result_limit must be positive")
