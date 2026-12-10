import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

import httpx


class LLMError(Exception):
    """Error común, seguro para mostrar y sin detalles sensibles del SDK."""

    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


def translate_error(error: Exception, sdk) -> LLMError:
    if isinstance(error, (sdk.APITimeoutError, TimeoutError, httpx.TimeoutException)):
        return LLMError("timeout", "Se agotó el tiempo de espera.", True)
    if isinstance(error, (sdk.APIConnectionError, httpx.TransportError)):
        return LLMError("connection", "No se pudo conectar con el proveedor.", True)
    if isinstance(error, sdk.AuthenticationError):
        return LLMError("authentication", "API key inválida. Revisá el archivo .env.")
    if isinstance(error, sdk.RateLimitError):
        if getattr(error, "code", None) == "insufficient_quota":
            return LLMError("quota", "Cuota insuficiente. Revisá el saldo de la API.")
        return LLMError("rate_limit", "Límite de solicitudes o cuota alcanzado.", True)
    if isinstance(error, sdk.APIStatusError):
        status = error.status_code
        if status >= 500 or status in (408, 409):
            return LLMError("unavailable", "El proveedor no está disponible temporalmente.", True)
        return LLMError("request", f"El proveedor rechazó la solicitud (HTTP {status}). Revisá el modelo y los permisos.")
    return LLMError("provider", "El proveedor no pudo procesar la solicitud.")


T = TypeVar("T")


async def with_retry(operation: Callable[[], Awaitable[T]], attempts: int, timeout: float) -> T:
    for attempt in range(1, attempts + 1):
        try:
            async with asyncio.timeout(timeout):
                return await operation()
        except TimeoutError:
            error = LLMError("timeout", "Se agotó el tiempo de espera.", True)
        except LLMError as exc:
            error = exc
        if not error.retryable or attempt == attempts:
            raise error from None
        await asyncio.sleep(2 ** attempt)
    raise RuntimeError("Cantidad de intentos inválida.")
