import asyncio
from collections.abc import AsyncIterator

from base import BaseLLMClient
from schemas import ChatMessage, ModelConfig, ModelResponse


RESPONSE = "La entropía mide la dispersión de la energía y, en teoría de la información, la incertidumbre de una fuente."


class MockClient(BaseLLMClient):
    async def generate(self, messages: list[ChatMessage], config: ModelConfig) -> ModelResponse:
        self.validate_messages(messages)
        await asyncio.sleep(0.1)
        return ModelResponse(provider="mock", content=RESPONSE)

    async def stream(self, messages: list[ChatMessage], config: ModelConfig) -> AsyncIterator[str]:
        self.validate_messages(messages)
        for index, word in enumerate(RESPONSE.split(" ")):
            await asyncio.sleep(0.03)
            yield (" " if index else "") + word
