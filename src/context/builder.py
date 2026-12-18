from __future__ import annotations

import math
from collections.abc import Sequence

from src.retrieval.types import RetrievalMode, RetrievalResult

from .config import ContextConfig
from .formatter import JsonContextFormatter
from .token_estimator import TokenEstimator, Utf8ByteTokenEstimator
from .types import (
    ContextDiagnostics, ContextResult, Evidence, EvidenceExclusion, SourceMapping,
    immutable_mapping,
)


class ContextInputError(ValueError):
    pass


class ContextBuilder:
    """Build a deterministic, rank-preserving prefix of supplied retrieval results."""

    def __init__(
        self,
        config: ContextConfig,
        *,
        estimator: TokenEstimator | None = None,
        formatter: JsonContextFormatter | None = None,
    ) -> None:
        self.config = config
        self.estimator = estimator or Utf8ByteTokenEstimator()
        self.formatter = formatter or JsonContextFormatter()

    def build(self, results: Sequence[RetrievalResult]) -> ContextResult:
        if isinstance(results, (str, bytes)) or not isinstance(results, Sequence):
            raise ContextInputError("results must be a sequence of RetrievalResult objects")
        items = tuple(results)
        self._validate_collection(items)
        if not items:
            return self._result(items, (), (), budget_exhausted=False, empty_reason="no_results")

        unique: list[RetrievalResult] = []
        exclusions: list[EvidenceExclusion] = []
        seen: dict[str, RetrievalResult] = {}
        for item in items:
            previous = seen.get(item.chunk_id)
            if previous is None:
                seen[item.chunk_id] = item
                unique.append(item)
            else:
                self._validate_duplicate(previous, item)
                exclusions.append(EvidenceExclusion(item.chunk_id, item.final_rank, "duplicate_chunk_id"))

        selected: list[Evidence] = []
        budget_exhausted = False
        for position, item in enumerate(unique):
            if len(selected) >= self.config.max_evidence_items:
                exclusions.append(EvidenceExclusion(item.chunk_id, item.final_rank, "item_limit"))
                continue
            if budget_exhausted:
                exclusions.append(EvidenceExclusion(item.chunk_id, item.final_rank, "budget_prefix_stopped"))
                continue
            candidate = self._to_evidence(item, len(selected) + 1)
            proposed = (*selected, candidate)
            estimate = self._estimate(self.formatter.format(proposed))
            if estimate > self.config.context_token_budget:
                exclusions.append(EvidenceExclusion(item.chunk_id, item.final_rank, "context_budget_exceeded"))
                budget_exhausted = True
                continue
            selected.append(candidate)

        empty_reason = "all_excluded_by_budget" if not selected and budget_exhausted else None
        return self._result(items, tuple(selected), tuple(exclusions), budget_exhausted, empty_reason)

    def _validate_collection(self, items: tuple[RetrievalResult, ...]) -> None:
        modes: set[RetrievalMode] = set()
        previous_rank = 0
        for index, item in enumerate(items):
            if not isinstance(item, RetrievalResult):
                raise ContextInputError(f"result at index {index} is not a RetrievalResult")
            for name in ("chunk_id", "document_id", "score_type"):
                value = getattr(item, name)
                if not isinstance(value, str) or not value.strip():
                    raise ContextInputError(f"{name} must be a non-empty string at index {index}")
            if not isinstance(item.text, str) or not item.text.strip():
                raise ContextInputError(f"text must be a non-empty string at index {index}")
            if type(item.final_rank) is not int or item.final_rank <= 0:
                raise ContextInputError(f"final_rank must be a positive integer at index {index}")
            if item.final_rank <= previous_rank:
                raise ContextInputError("results must have unique, strictly increasing final ranks")
            previous_rank = item.final_rank
            if not isinstance(item.retrieval_mode, RetrievalMode):
                raise ContextInputError(f"invalid retrieval_mode at index {index}")
            modes.add(item.retrieval_mode)
            if isinstance(item.score, bool) or not isinstance(item.score, (int, float)) or not math.isfinite(item.score):
                raise ContextInputError(f"score must be finite at index {index}")
            if item.source_filename is not None and not isinstance(item.source_filename, str):
                raise ContextInputError(f"source_filename must be a string or None at index {index}")
            if item.page_number is not None and (type(item.page_number) is not int or item.page_number <= 0):
                raise ContextInputError(f"page_number must be a positive integer or None at index {index}")
            if not isinstance(item.metadata, dict):
                raise ContextInputError(f"metadata must be a dictionary at index {index}")
        if len(modes) > 1:
            raise ContextInputError("mixed retrieval modes are not allowed in one context")

    @staticmethod
    def _validate_duplicate(first: RetrievalResult, later: RetrievalResult) -> None:
        identity = ("document_id", "source_filename", "page_number", "text")
        if any(getattr(first, name) != getattr(later, name) for name in identity):
            raise ContextInputError(f"conflicting duplicate chunk_id: {later.chunk_id}")

    @staticmethod
    def _to_evidence(item: RetrievalResult, source_number: int) -> Evidence:
        return Evidence(
            source_id=f"S{source_number}", chunk_id=item.chunk_id,
            document_id=item.document_id, source_filename=item.source_filename,
            page_number=item.page_number, text=item.text, original_rank=item.final_rank,
            retrieval_mode=item.retrieval_mode, score=float(item.score),
            score_type=item.score_type, candidate_sources=tuple(item.candidate_sources),
            metadata=immutable_mapping(item.metadata),
        )

    def _estimate(self, text: str) -> int:
        value = self.estimator.estimate(text)
        if type(value) is not int or value < 0:
            raise ValueError("token estimator must return a non-negative integer")
        return value

    def _result(self, inputs, selected, exclusions, budget_exhausted, empty_reason) -> ContextResult:
        formatted = self.formatter.format(selected)
        estimate = self._estimate(formatted)
        mapping = tuple(SourceMapping(
            e.source_id, e.chunk_id, e.document_id, e.source_filename, e.page_number, e.original_rank
        ) for e in selected)
        reasons = [x.reason for x in exclusions]
        diagnostics = ContextDiagnostics(
            input_count=len(inputs), selected_count=len(selected), excluded_count=len(exclusions),
            duplicate_exclusions=reasons.count("duplicate_chunk_id"), invalid_exclusions=0,
            item_limit_exclusions=reasons.count("item_limit"),
            budget_exclusions=sum(r in {"context_budget_exceeded", "budget_prefix_stopped"} for r in reasons),
            estimated_tokens=estimate,
            remaining_estimated_budget=self.config.context_token_budget - estimate,
            estimation_method=self.estimator.method,
            original_ranks=tuple(x.final_rank for x in inputs),
            selected_ranks=tuple(x.original_rank for x in selected),
        )
        return ContextResult(
            selected_evidence=tuple(selected), source_mapping=mapping, formatted_context=formatted,
            estimated_context_tokens=estimate, token_estimation_method=self.estimator.method,
            token_budget=self.config.context_token_budget, input_result_count=len(inputs),
            selected_evidence_count=len(selected), excluded_evidence_count=len(exclusions),
            exclusions=tuple(exclusions), budget_exhausted=budget_exhausted,
            context_empty=not selected, empty_reason=empty_reason, diagnostics=diagnostics,
        )
