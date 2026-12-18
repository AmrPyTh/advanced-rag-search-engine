from __future__ import annotations

import json
from collections.abc import Sequence

from .types import Evidence


class JsonContextFormatter:
    """Frames untrusted fields as JSON string values, not structural delimiters."""

    format_name = "json_evidence_envelope_v1"

    def format(self, evidence: Sequence[Evidence]) -> str:
        if not evidence:
            return ""
        payload = {
            "evidence": [
                {
                    "source_id": item.source_id,
                    "document_id": item.document_id,
                    "source_filename": item.source_filename,
                    "page_number": item.page_number,
                    "content": item.text,
                }
                for item in evidence
            ],
            "format": self.format_name,
        }
        return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
