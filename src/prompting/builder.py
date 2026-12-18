from __future__ import annotations

import json
from collections.abc import Sequence

from src.context.token_estimator import TokenEstimator, Utf8ByteTokenEstimator
from src.context.types import ContextResult, SourceMapping
from src.generation.types import GenerationRequest

from .config import PromptConfig, SCHEMA_ID, SCHEMA_VERSION, TEMPLATE_ID, TEMPLATE_VERSION
from .templates import SYSTEM_INSTRUCTION, response_schema, template_checksum
from .types import PromptDiagnostics, PromptResult, PromptStatus


class PromptInputError(ValueError):
    pass


class PromptBuilder:
    def __init__(self, config: PromptConfig, *, estimator: TokenEstimator | None = None) -> None:
        self.config = config
        self.estimator = estimator or Utf8ByteTokenEstimator()

    def build(self, question: str, context: ContextResult) -> PromptResult:
        if not isinstance(question, str) or not question.strip():
            raise PromptInputError("question must be a non-empty string")
        self._validate_context(context)
        source_ids = tuple(item.source_id for item in context.selected_evidence)
        if context.context_empty:
            reason = f"context_not_ready:{context.empty_reason or 'no_usable_evidence'}"
            return self._outcome(context, source_ids, PromptStatus.NO_CONTEXT, reason)

        schema = response_schema(source_ids)
        user_message = self._user_message(question, context.formatted_context, source_ids)
        full_serialization = self._model_visible_serialization(SYSTEM_INSTRUCTION, user_message, schema)
        estimated = self._estimate(full_serialization)
        schema_estimate = self._estimate(json.dumps(schema, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
        if estimated > self.config.application_input_token_budget:
            return self._outcome(
                context, source_ids, PromptStatus.BUDGET_EXCEEDED,
                "complete_prompt_estimate_exceeds_application_input_budget",
                estimated=estimated, schema_estimate=schema_estimate,
            )
        request = GenerationRequest(
            prompt=user_message, system_instruction=SYSTEM_INSTRUCTION, response_schema=schema,
            max_output_tokens=self.config.max_output_tokens, temperature=self.config.temperature,
            thinking_level=self.config.thinking_level, timeout_seconds=self.config.timeout_seconds,
        )
        diagnostics = self._diagnostics(
            context, source_ids, PromptStatus.READY, None, estimated, schema_estimate
        )
        return PromptResult(
            template_id=TEMPLATE_ID, template_version=TEMPLATE_VERSION,
            template_checksum=template_checksum(), schema_id=SCHEMA_ID, schema_version=SCHEMA_VERSION,
            system_instruction=SYSTEM_INSTRUCTION, user_message=user_message,
            generation_request=request, included_source_ids=source_ids,
            source_mapping=tuple(context.source_mapping), estimated_input_tokens=estimated,
            token_estimation_method=self.estimator.method, diagnostics=diagnostics,
            empty_context=False, status=PromptStatus.READY, failure_reason=None,
        )

    @staticmethod
    def _user_message(question: str, formatted_context: str, source_ids: tuple[str, ...]) -> str:
        question_json = json.dumps(question, ensure_ascii=False, separators=(",", ":"))
        sources_json = json.dumps(source_ids, ensure_ascii=False, separators=(",", ":"))
        return (
            "APPLICATION_DATA_V1\n"
            f"AUTHORIZED_SOURCE_IDS_JSON={sources_json}\n"
            f"USER_QUESTION_JSON={question_json}\n"
            f"RETRIEVED_EVIDENCE_JSON={formatted_context}"
        )

    @staticmethod
    def _model_visible_serialization(system: str, user: str, schema: dict) -> str:
        return json.dumps(
            {"response_schema": schema, "system_instruction": system, "user_message": user},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        )

    def _estimate(self, text: str) -> int:
        value = self.estimator.estimate(text)
        if type(value) is not int or value < 0:
            raise ValueError("token estimator must return a non-negative integer")
        return value

    def _validate_context(self, context: ContextResult) -> None:
        if not isinstance(context, ContextResult):
            raise PromptInputError("context must be a ContextResult")
        evidence_ids = tuple(item.source_id for item in context.selected_evidence)
        mapping_ids = tuple(item.source_id for item in context.source_mapping)
        if evidence_ids != mapping_ids or len(set(evidence_ids)) != len(evidence_ids):
            raise PromptInputError("context source mapping is inconsistent")
        if context.selected_evidence_count != len(context.selected_evidence):
            raise PromptInputError("context selected count is inconsistent")
        if context.context_empty != (not context.selected_evidence):
            raise PromptInputError("context empty status is inconsistent")
        for evidence, mapping in zip(context.selected_evidence, context.source_mapping):
            expected = SourceMapping(
                evidence.source_id, evidence.chunk_id, evidence.document_id,
                evidence.source_filename, evidence.page_number, evidence.original_rank,
            )
            if mapping != expected:
                raise PromptInputError("context source mapping does not match selected evidence")
        if context.selected_evidence:
            try:
                parsed = json.loads(context.formatted_context)
                formatted_ids = tuple(item["source_id"] for item in parsed["evidence"])
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise PromptInputError("context formatted evidence is invalid") from exc
            if formatted_ids != evidence_ids:
                raise PromptInputError("formatted context sources are inconsistent")

    def _diagnostics(self, context, source_ids, status, reason, estimated, schema_estimate):
        return PromptDiagnostics(
            template_id=TEMPLATE_ID, template_version=TEMPLATE_VERSION,
            evidence_count=len(source_ids), authorized_source_ids=source_ids,
            estimated_input_tokens=estimated, estimated_context_tokens=context.estimated_context_tokens,
            estimated_schema_tokens=schema_estimate,
            input_token_budget=self.config.application_input_token_budget,
            remaining_estimated_budget=self.config.application_input_token_budget - estimated,
            outcome=status, failure_reason=reason,
        )

    def _outcome(self, context, source_ids, status, reason, *, estimated=0, schema_estimate=0):
        return PromptResult(
            template_id=TEMPLATE_ID, template_version=TEMPLATE_VERSION,
            template_checksum=template_checksum(), schema_id=SCHEMA_ID, schema_version=SCHEMA_VERSION,
            system_instruction=None, user_message=None, generation_request=None,
            included_source_ids=source_ids, source_mapping=tuple(context.source_mapping),
            estimated_input_tokens=estimated, token_estimation_method=self.estimator.method,
            diagnostics=self._diagnostics(context, source_ids, status, reason, estimated, schema_estimate),
            empty_context=context.context_empty, status=status, failure_reason=reason,
        )
