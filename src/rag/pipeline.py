from __future__ import annotations
import time
from types import MappingProxyType
from src.abstention import AbstentionPolicy,DecisionStatus
from src.answering import AnswerGenerationResult,AnswerGenerator,ExecutionStatus,ResponseValidationStatus
from src.citations import CitationInputError,CitationValidator,extract_source_references
from src.context import ContextBuilder
from src.generation.types import TokenUsage
from src.prompting import PromptBuilder
from src.retrieval.types import RetrievalMode
from src.validation import StructuredResponseValidator
from .config import RAGPipelineConfig
from .types import PipelineDiagnostics,PipelineFailure,RAGPipelineResult,StageState

class RAGRequestError(ValueError):pass
class RAGPipeline:
 def __init__(self,retrieval_service,context_builder:ContextBuilder,prompt_builder:PromptBuilder,
              answer_generator:AnswerGenerator,citation_validator:CitationValidator,
              abstention_policy:AbstentionPolicy,response_validator:StructuredResponseValidator,
              config:RAGPipelineConfig,*,clock=None):
  self.retrieval_service=retrieval_service;self.context_builder=context_builder;self.prompt_builder=prompt_builder
  self.answer_generator=answer_generator;self.citation_validator=citation_validator
  self.abstention_policy=abstention_policy;self.response_validator=response_validator
  self.config=config;self.clock=clock or time.monotonic
 def ask(self,question:str,mode:RetrievalMode|str=RetrievalMode.QUALITY)->RAGPipelineResult:
  if not isinstance(question,str) or not question.strip():raise RAGRequestError("question must be a non-empty string")
  try:selected=RetrievalMode.parse(mode)
  except ValueError as exc:raise RAGRequestError(str(exc)) from exc
  start=self.clock();times={};states={k:StageState.NOT_ATTEMPTED for k in ("retrieval","context","prompt","pre_assessment","generation","citation","post_assessment","validation")}
  try:
   results=self._stage("retrieval",times,states,lambda:self.retrieval_service.retrieve(question,result_limit=self.config.retrieval_result_limit,mode=selected))
   context=self._stage("context",times,states,lambda:self.context_builder.build(results))
   prompt=self._stage("prompt",times,states,lambda:self.prompt_builder.build(question,context))
   pre=self._stage("pre_assessment",times,states,lambda:self.abstention_policy.assess_pre_generation(context,prompt))
  except Exception as exc:
   terminal=next((k for k,v in states.items() if v is StageState.FAILED),"request")
   return self._failure(selected,states,times,start,terminal,exc)
  if not pre.generation_eligible:
   generation=self._no_generation(prompt,prompt.failure_reason or pre.reason_code)
   states["generation"]=StageState.NOT_APPLICABLE
  else:
   try:generation=self._stage("generation",times,states,lambda:self.answer_generator.generate(prompt))
   except Exception as exc:return self._failure(selected,states,times,start,"generation",exc,len(results),context.selected_evidence_count)
  try:
   try:references=extract_source_references(generation)
   except CitationInputError:references=()
   citation=self._stage("citation",times,states,lambda:self.citation_validator.validate(generation,references))
   post=self._stage("post_assessment",times,states,lambda:self.abstention_policy.assess_post_generation(generation,citation))
   final=self._stage("validation",times,states,lambda:self.response_validator.validate(generation,citation,post))
  except Exception as exc:
   terminal=next((k for k,v in states.items() if v is StageState.FAILED),"validation")
   return self._failure(selected,states,times,start,terminal,exc,len(results),context.selected_evidence_count,generation.usage)
  total=self._elapsed(start)
  diagnostics=PipelineDiagnostics(**states,retrieved_count=len(results),selected_count=context.selected_evidence_count,
      generation_eligible=pre.generation_eligible,terminal_stage="validation",final_outcome=final.status.value)
  return RAGPipelineResult(final,selected,diagnostics,MappingProxyType(dict(times)),total,generation.usage)
 def close(self):
  close=getattr(self.retrieval_service,"close",None)
  if close is not None:close()
 def _stage(self,name,times,states,call):
  started=self.clock()
  try:value=call();states[name]=StageState.SUCCEEDED;return value
  except Exception:states[name]=StageState.FAILED;raise
  finally:times[name]=self._elapsed(started)
 def _elapsed(self,started):return round(max(0.0,(self.clock()-started)*1000),3)
 @staticmethod
 def _no_generation(prompt,reason):
  return AnswerGenerationResult(ExecutionStatus.NOT_ATTEMPTED,ResponseValidationStatus.NOT_AVAILABLE,None,None,None,None,
   prompt.template_id,prompt.template_version,prompt.template_checksum,prompt.schema_id,prompt.schema_version,
   tuple(prompt.included_source_ids),tuple(prompt.source_mapping),None,len(prompt.included_source_ids),None,TokenUsage(),None,0.0,None,reason,
   prompt.diagnostics.estimated_context_tokens,prompt.estimated_input_tokens)
 def _failure(self,mode,states,times,start,stage,exc,retrieved=0,selected=0,usage=None):
  diagnostics=PipelineDiagnostics(**states,retrieved_count=retrieved,selected_count=selected,generation_eligible=False,terminal_stage=stage,final_outcome=None)
  failure=PipelineFailure(stage,type(exc).__name__,f"Pipeline stage failed: {stage}.",False)
  return RAGPipelineResult(None,mode,diagnostics,MappingProxyType(dict(times)),self._elapsed(start),usage or TokenUsage(),failure)
