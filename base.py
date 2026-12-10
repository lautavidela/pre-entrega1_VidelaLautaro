from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from schemas import ChatMessage, ModelConfig, ModelResponse


class BaseLLMClient(ABC):
    @abstractmethod
    async def generate(self, messages: list[ChatMessage], config: ModelConfig) -> ModelResponse:
        """Devuelve la respuesta completa."""
        raise NotImplementedError

    @abstractmethod
    async def stream(self, messages: list[ChatMessage], config: ModelConfig) -> AsyncIterator[str]:
        """Devuelve fragmentos de texto a medida que llegan."""
        raise NotImplementedError
        yield  # define el contrato como generador asíncrono

    async def close(self) -> None:
        """Libera los recursos del proveedor, si los tiene."""

    @staticmethod
    def validate_messages(messages: list[ChatMessage]) -> None:
        if not any(message.role == "user" for message in messages):
            from errors import LLMError

            raise LLMError("invalid_messages", "Debe haber al menos un mensaje de usuario.")
