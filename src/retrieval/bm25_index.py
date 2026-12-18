from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
import math
import re
import unicodedata


TOKEN_PATTERN = re.compile(r"[^\W_]+(?:[_./-][^\W_]+)*", re.UNICODE)


def bm25_tokenize(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return TOKEN_PATTERN.findall(unicodedata.normalize("NFKC", text).casefold())


class BM25Index:
    def __init__(self, documents: Sequence[dict], *, k1: float = 1.5, b: float = 0.75):
        if not documents:
            raise ValueError("documents must not be empty")
        if not math.isfinite(k1) or k1 <= 0:
            raise ValueError("k1 must be positive and finite")
        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b must be finite and between 0 and 1")
        self.k1, self.b = float(k1), float(b)
        self.documents, self.term_frequencies = [], []
        seen, document_frequency, total_length = set(), Counter(), 0
        for document in documents:
            if set(document) < {"chunk_id", "text"}:
                raise ValueError("each document needs chunk_id and text")
            chunk_id = document["chunk_id"]
            if not isinstance(chunk_id, str) or not chunk_id:
                raise ValueError("chunk_id must be a non-empty string")
            if chunk_id in seen:
                raise ValueError(f"duplicate chunk ID: {chunk_id}")
            seen.add(chunk_id)
            frequencies = Counter(bm25_tokenize(document["text"]))
            self.documents.append(dict(document))
            self.term_frequencies.append(frequencies)
            total_length += sum(frequencies.values())
            document_frequency.update(frequencies.keys())
        self.document_count = len(self.documents)
        self.document_lengths = [sum(item.values()) for item in self.term_frequencies]
        self.average_document_length = total_length / self.document_count
        self.idf = {
            term: math.log(1.0 + (self.document_count - df + 0.5) / (df + 0.5))
            for term, df in document_frequency.items()
        }

    def search(self, query: str, top_k: int = 30) -> list[dict]:
        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        query_terms = bm25_tokenize(query)
        if not query_terms:
            return []
        query_counts, results = Counter(query_terms), []
        avgdl = self.average_document_length or 1.0
        for document, frequencies, length in zip(
            self.documents, self.term_frequencies, self.document_lengths
        ):
            score = 0.0
            for term, query_frequency in query_counts.items():
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                denominator = frequency + self.k1 * (
                    1.0 - self.b + self.b * length / avgdl
                )
                score += query_frequency * self.idf.get(term, 0.0) * (
                    frequency * (self.k1 + 1.0) / denominator
                )
            results.append({**document, "score": float(score)})
        results.sort(key=lambda item: (-item["score"], item["chunk_id"]))
        return results[:top_k]
