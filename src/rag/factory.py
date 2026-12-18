from __future__ import annotations
from src.abstention import AbstentionPolicy
from src.answering import AnswerGenerator
from src.citations import CitationValidator
from src.context import ContextBuilder
from src.prompting import PromptBuilder
from src.validation import StructuredResponseValidator
from .pipeline import RAGPipeline
def compose_rag_pipeline(retrieval_service,provider,config,*,clock=None):
 return RAGPipeline(retrieval_service,ContextBuilder(config.context),PromptBuilder(config.prompt),AnswerGenerator(provider),
                    CitationValidator(),AbstentionPolicy(),StructuredResponseValidator(),config,clock=clock)
