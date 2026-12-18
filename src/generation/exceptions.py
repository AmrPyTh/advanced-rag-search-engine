from __future__ import annotations

from dataclasses import dataclass


@dataclass(eq=False)
class GenerationError(Exception):
    message: str
    http_status: int | None = None
    provider_code: str | None = None
    retry_after_seconds: float | None = None
    request_id: str | None = None
    retryable: bool = False

    def __str__(self) -> str:
        return self.message


class ConfigurationError(GenerationError): pass
class MissingCredentialError(ConfigurationError): pass
class AuthenticationError(GenerationError): pass
class PermissionDeniedError(GenerationError): pass
class InvalidRequestError(GenerationError): pass
class UnsupportedCapabilityError(GenerationError): pass
class ModelUnavailableError(GenerationError): pass
class RateLimitError(GenerationError): pass
class ServiceUnavailableError(GenerationError): pass
class NetworkError(GenerationError): pass
class RequestTimeoutError(NetworkError): pass
class InvalidProviderResponseError(GenerationError): pass
class EmptyResponseError(InvalidProviderResponseError): pass
class SafetyBlockedError(GenerationError): pass
class TruncatedResponseError(GenerationError): pass
class InterruptedStreamError(GenerationError): pass
class UnknownRequestOutcomeError(GenerationError): pass
