import pytest

from src.retrieval.service import RetrievalService
from src.retrieval.types import RetrievalMode, RetrievalResult


def result(mode):
    return RetrievalResult(
        chunk_id="c", document_id="d", source_filename="f.pdf", page_number=1,
        text="text", final_rank=1, retrieval_mode=mode, score=.5,
        score_type="cosine_similarity" if mode is RetrievalMode.FAST else "cross_encoder_logit",
    )


class FakeFast:
    def __init__(self):
        self.calls = []

    def retrieve(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return [result(RetrievalMode.FAST)]


class FakeQuality:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def retrieve(self, query, **kwargs):
        self.calls.append((query, kwargs))
        if self.fail:
            raise RuntimeError("quality failure")
        return [result(RetrievalMode.QUALITY)]


def test_quality_is_default_and_factory_is_reused():
    fast, quality, factory_calls = FakeFast(), FakeQuality(), []
    service = RetrievalService(fast, lambda: factory_calls.append(True) or quality)
    assert service.quality_initialized is False
    assert service.retrieve("q", result_limit=3)[0].retrieval_mode is RetrievalMode.QUALITY
    service.retrieve("q2", result_limit=2)
    assert len(factory_calls) == 1 and len(quality.calls) == 2 and not fast.calls


def test_explicit_fast_never_initializes_quality_and_preserves_options():
    fast = FakeFast()
    service = RetrievalService(fast, lambda: pytest.fail("quality initialized"))
    rows = service.retrieve(
        "q", mode="fast", result_limit=4, document_id="doc", similarity_threshold=.2
    )
    assert rows[0].retrieval_mode is RetrievalMode.FAST
    assert service.quality_initialized is False
    assert fast.calls[0][1] == {
        "result_limit": 4, "document_id": "doc", "similarity_threshold": .2
    }


def test_quality_rejects_unevaluated_options():
    service = RetrievalService(FakeFast(), FakeQuality)
    with pytest.raises(ValueError, match="unsupported in Quality"):
        service.retrieve("q", result_limit=1, document_id="doc")


@pytest.mark.parametrize("query,limit", [("", 1), ("   ", 1), ("q", 0), ("q", -1), ("q", 1.5)])
def test_invalid_inputs(query, limit):
    service = RetrievalService(FakeFast(), FakeQuality)
    with pytest.raises(ValueError):
        service.retrieve(query, result_limit=limit)


def test_invalid_mode_and_no_silent_fallback():
    fast = FakeFast()
    service = RetrievalService(fast, lambda: FakeQuality(fail=True))
    with pytest.raises(ValueError, match="unsupported retrieval mode"):
        service.retrieve("q", result_limit=1, mode="automatic")
    with pytest.raises(RuntimeError, match="quality failure"):
        service.retrieve("q", result_limit=1)
    assert not fast.calls
