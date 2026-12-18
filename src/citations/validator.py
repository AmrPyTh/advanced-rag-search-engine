from __future__ import annotations
import time
from collections.abc import Mapping, Sequence
from typing import Any

from src.answering.types import AnswerGenerationResult, ExecutionStatus
from .types import (CitationStatus, CitationValidationResult, DuplicateReference,
                    InvalidReference, ResolvedCitation)

class CitationInputError(ValueError): pass

def extract_source_references(result: AnswerGenerationResult) -> tuple[Any, ...]:
    """Strictly extract only the sources collection; this is not schema validation."""
    if not isinstance(result, AnswerGenerationResult):
        raise CitationInputError("result must be an AnswerGenerationResult")
    snapshot = result.provider_response
    if snapshot is None or not isinstance(snapshot.structured_output, Mapping):
        raise CitationInputError("parsed structured output is unavailable")
    if "sources" not in snapshot.structured_output:
        raise CitationInputError("structured output has no sources field")
    sources = snapshot.structured_output["sources"]
    if not isinstance(sources, (list, tuple)):
        raise CitationInputError("sources must be an array")
    return tuple(sources)

class CitationValidator:
    def __init__(self, *, clock=None) -> None:
        self.clock = clock or time.monotonic

    def validate(self, result: AnswerGenerationResult, references: Sequence[Any]) -> CitationValidationResult:
        if not isinstance(result, AnswerGenerationResult):
            raise CitationInputError("result must be an AnswerGenerationResult")
        if isinstance(references, (str, bytes)) or not isinstance(references, Sequence):
            raise CitationInputError("references must be a sequence")
        started = self.clock()
        refs = tuple(references)
        if result.execution_status is not ExecutionStatus.COMPLETED:
            return self._result(result, refs, CitationStatus.NOT_ATTEMPTED, False,
                                "generation_not_completed", started)
        integrity, mapping = self._provenance(result)
        if not integrity:
            return self._result(result, refs, CitationStatus.PROVENANCE_INCONSISTENT, False,
                                "source_mapping_inconsistent", started)
        if not result.authorized_source_ids:
            return self._result(result, refs, CitationStatus.NOT_APPLICABLE, True,
                                "no_authorized_evidence", started)
        if not refs:
            reason = "no_generated_source_references"
            structured = result.provider_response.structured_output
            if isinstance(structured, Mapping) and structured.get("insufficient_evidence") is True:
                reason = "model_reported_insufficient_evidence_without_sources"
            return self._result(result, refs, CitationStatus.NOT_APPLICABLE, True, reason, started)

        invalid=[]; duplicates=[]; unknown=[]; unauthorized=[]; resolved=[]; seen={}
        authorized=set(result.authorized_source_ids)
        for index, ref in enumerate(refs):
            if not isinstance(ref, str):
                invalid.append(InvalidReference(index, type(ref).__name__, "<non-string>", "non_string")); continue
            if not ref or not ref.strip():
                invalid.append(InvalidReference(index, "str", "<empty>" if not ref else "<whitespace>", "empty_identifier")); continue
            if ref in seen:
                duplicates.append(DuplicateReference(ref, seen[ref], index)); continue
            seen[ref]=index
            if ref not in mapping: unknown.append(ref)
            if ref not in authorized: unauthorized.append(ref)
            if ref in mapping and ref in authorized:
                source=mapping[ref]
                resolved.append(ResolvedCitation(ref, source.chunk_id, source.document_id,
                    source.source_filename, source.page_number, source.original_rank, result.retrieval_mode))
        status = CitationStatus.INVALID if invalid or duplicates or unknown or unauthorized else CitationStatus.VALID
        reason = None if status is CitationStatus.VALID else "invalid_citation_references"
        return self._result(result, refs, status, True, reason, started, tuple(resolved),
                            tuple(unknown), tuple(unauthorized), tuple(duplicates), tuple(invalid))

    @staticmethod
    def _provenance(result):
        mapping={}
        for source in result.source_mapping:
            if source.source_id in mapping and mapping[source.source_id] != source: return False, {}
            mapping[source.source_id]=source
        ids=tuple(mapping)
        return (ids == result.authorized_source_ids and len(ids) == result.evidence_count), mapping

    def _result(self, generation, refs, status, integrity, reason, started,
                resolved=(), unknown=(), unauthorized=(), duplicates=(), invalid=()):
        elapsed=round(max(0.0,(self.clock()-started)*1000),3)
        return CitationValidationResult(status, refs, tuple(generation.authorized_source_ids),
            resolved, unknown, unauthorized, duplicates, invalid, integrity, reason, elapsed,
            generation.validation_status.value, False)
