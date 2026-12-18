from __future__ import annotations

from abc import ABC, abstractmethod


class TokenEstimator(ABC):
    @property
    @abstractmethod
    def method(self) -> str: ...

    @abstractmethod
    def estimate(self, text: str) -> int: ...


class Utf8ByteTokenEstimator(TokenEstimator):
    """Offline approximation: ceil(UTF-8 byte length / 4), with empty text = 0."""

    @property
    def method(self) -> str:
        return "utf8_bytes_ceil_div_4_v1"

    def estimate(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError("token estimation input must be a string")
        byte_count = len(text.encode("utf-8"))
        return (byte_count + 3) // 4
