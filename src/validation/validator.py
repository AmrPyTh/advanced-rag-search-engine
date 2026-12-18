from __future__ import annotations
import hashlib
from collections.abc import Mapping
from src.abstention import POLICY_ID,POLICY_VERSION,policy_checksum
from src.abstention.types import AbstentionDecision,DecisionStatus
from src.answering.types import AnswerGenerationResult,ExecutionStatus
from src.citations.types import CitationStatus,CitationValidationResult
from src.generation.types import TokenUsage
from src.prompting.config import SCHEMA_ID,SCHEMA_VERSION,TEMPLATE_ID,TEMPLATE_VERSION
from src.prompting.templates import template_checksum
from .parser import StrictJsonError,parse_strict_json_object
from .types import FinalOutcomeStatus,FinalResponseOutcome,ParsedResponse

VALIDATOR_ID="structured_response_validation";VALIDATOR_VERSION="1.0.0"
_RULES="raw-json-authoritative;strict-object-no-duplicates;exact-schema;provenance>operation>parse>schema>citation>abstention"
def validator_checksum():return hashlib.sha256(_RULES.encode()).hexdigest()

class StructuredResponseValidator:
 def validate(self,g:AnswerGenerationResult,c:CitationValidationResult,a:AbstentionDecision)->FinalResponseOutcome:
  if not isinstance(g,AnswerGenerationResult) or not isinstance(c,CitationValidationResult) or not isinstance(a,AbstentionDecision):
   return self._out(FinalOutcomeStatus.INVALID_INPUT,"INVALID_INPUT",g if isinstance(g,AnswerGenerationResult) else None,a if isinstance(a,AbstentionDecision) else None)
  if (g.template_id,g.template_version,g.template_checksum)!=(TEMPLATE_ID,TEMPLATE_VERSION,template_checksum()) or (g.schema_id,g.schema_version)!=(SCHEMA_ID,SCHEMA_VERSION):
   return self._out(FinalOutcomeStatus.INCONSISTENT_PROVENANCE,"TEMPLATE_OR_SCHEMA_IDENTITY_MISMATCH",g,a)
  if (a.policy_id,a.policy_version,a.policy_checksum)!=(POLICY_ID,POLICY_VERSION,policy_checksum()):
   return self._out(FinalOutcomeStatus.INCONSISTENT_PROVENANCE,"ABSTENTION_POLICY_IDENTITY_MISMATCH",g,a)
  if c.authorized_source_ids!=g.authorized_source_ids or a.citation_status!=(c.status.value if c else None):
   return self._out(FinalOutcomeStatus.INCONSISTENT_PROVENANCE,"CROSS_COMPONENT_PROVENANCE_MISMATCH",g,a)
  if g.execution_status is ExecutionStatus.FAILED:
   if a.status is not DecisionStatus.OPERATIONAL_FAILURE:return self._out(FinalOutcomeStatus.INCONSISTENT_PROVENANCE,"FAILED_GENERATION_DECISION_MISMATCH",g,a)
   return self._out(FinalOutcomeStatus.OPERATIONAL_FAILURE,a.reason_code,g,a,diagnostics=(g.failure.category if g.failure else "unknown",))
  if g.execution_status is ExecutionStatus.NOT_ATTEMPTED:
   if g.generated_text is not None or g.provider_response is not None:return self._out(FinalOutcomeStatus.INCONSISTENT_PROVENANCE,"NOT_ATTEMPTED_WITH_MODEL_OUTPUT",g,a)
   if a.status is DecisionStatus.BUDGET_FAILURE:return self._out(FinalOutcomeStatus.BUDGET_FAILURE,a.reason_code,g,a,origin="application")
   if a.status is DecisionStatus.NO_USABLE_EVIDENCE:return self._out(FinalOutcomeStatus.VALIDATED_ABSTENTION,a.reason_code,g,a,origin="application")
   return self._out(FinalOutcomeStatus.INVALID_INPUT,"NOT_ATTEMPTED_DECISION_MISMATCH",g,a)
  if not g.provider_response:return self._out(FinalOutcomeStatus.RESPONSE_VALIDATION_FAILURE,"MISSING_PROVIDER_RESPONSE",g,a)
  try:raw=parse_strict_json_object(g.generated_text)
  except StrictJsonError as exc:return self._out(FinalOutcomeStatus.RESPONSE_VALIDATION_FAILURE,"STRICT_JSON_PARSE_FAILURE",g,a,diagnostics=(str(exc),))
  parsed_provider=self._plain(g.provider_response.structured_output)
  if parsed_provider is not None and raw!=parsed_provider:return self._out(FinalOutcomeStatus.RESPONSE_VALIDATION_FAILURE,"RAW_PARSED_RESPONSE_MISMATCH",g,a)
  parsed,error=self._schema(raw)
  if error:return self._out(FinalOutcomeStatus.RESPONSE_VALIDATION_FAILURE,error,g,a)
  if parsed.sources!=c.original_references:return self._out(FinalOutcomeStatus.INCONSISTENT_PROVENANCE,"PARSED_CITATION_REFERENCE_MISMATCH",g,a,parsed=parsed)
  if c.status is CitationStatus.PROVENANCE_INCONSISTENT:return self._out(FinalOutcomeStatus.INCONSISTENT_PROVENANCE,"CITATION_PROVENANCE_INCONSISTENT",g,a,parsed=parsed)
  if c.status is CitationStatus.INVALID:return self._out(FinalOutcomeStatus.CITATION_FAILURE,"INVALID_CITATION_REFERENCES",g,a,parsed=parsed)
  expected=DecisionStatus.ABSTENTION_CANDIDATE if parsed.insufficient_evidence else DecisionStatus.ANSWER_CANDIDATE
  if a.status is not expected:return self._out(FinalOutcomeStatus.RESPONSE_VALIDATION_FAILURE,"ABSTENTION_DECISION_MISMATCH",g,a,parsed=parsed)
  if expected is DecisionStatus.ANSWER_CANDIDATE and c.status is not CitationStatus.VALID:return self._out(FinalOutcomeStatus.CITATION_FAILURE,"ANSWER_CITATIONS_NOT_VALID",g,a,parsed=parsed)
  status=FinalOutcomeStatus.VALIDATED_ABSTENTION if parsed.insufficient_evidence else FinalOutcomeStatus.VALIDATED_ANSWER
  return self._out(status,"STRUCTURALLY_VALIDATED",g,a,parsed=parsed,citations=c.resolved_citations,answer=parsed.answer,origin="model" if parsed.insufficient_evidence else None)
 @staticmethod
 def _plain(value):
  if isinstance(value,Mapping):return {k:StructuredResponseValidator._plain(v) for k,v in value.items()}
  if isinstance(value,tuple):return [StructuredResponseValidator._plain(v) for v in value]
  return value
 @staticmethod
 def _schema(value):
  required={"answer","sources","insufficient_evidence"}
  if set(value)!=required:return None,"MISSING_OR_UNEXPECTED_FIELDS"
  if not isinstance(value["answer"],str):return None,"INVALID_ANSWER_TYPE"
  if not isinstance(value["sources"],list):return None,"INVALID_SOURCES_TYPE"
  if any(not isinstance(x,str) for x in value["sources"]):return None,"INVALID_SOURCE_REFERENCE_TYPE"
  if type(value["insufficient_evidence"]) is not bool:return None,"INVALID_INSUFFICIENT_EVIDENCE_TYPE"
  return ParsedResponse(value["answer"],tuple(value["sources"]),value["insufficient_evidence"]),None
 def _out(self,status,reason,g,a,*,parsed=None,citations=(),answer=None,origin=None,diagnostics=()):
  return FinalResponseOutcome(status,reason,answer,tuple(citations),parsed.insufficient_evidence if parsed else None,origin,
   bool(g and g.execution_status is not ExecutionStatus.NOT_ATTEMPTED),g.provider_id if g else None,g.model_id if g else None,
   g.template_id if g else TEMPLATE_ID,g.template_version if g else TEMPLATE_VERSION,g.schema_id if g else SCHEMA_ID,g.schema_version if g else SCHEMA_VERSION,
   a.policy_id if a else POLICY_ID,a.policy_version if a else POLICY_VERSION,VALIDATOR_ID,VALIDATOR_VERSION,validator_checksum(),
   g.usage if g else TokenUsage(),g.retrieval_mode if g else None,tuple(diagnostics),parsed)
