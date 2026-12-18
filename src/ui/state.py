from __future__ import annotations

import hashlib
from typing import MutableMapping


def submission_signature(question: str, mode: str) -> str:
    normalized = " ".join(question.split())
    return hashlib.sha256(f"{mode}\0{normalized}".encode("utf-8")).hexdigest()


def accept_submission(state: MutableMapping, question: str, mode: str, submitted: bool) -> bool:
    if not submitted:
        return False
    signature = submission_signature(question, mode)
    if state.get("last_submission_signature") == signature:
        return False
    state["last_submission_signature"] = signature
    return True


def clear_query_state(state: MutableMapping) -> None:
    for key in (
        "question_input", "last_submission_signature", "query_result", "query_error",
    ):
        state.pop(key, None)
