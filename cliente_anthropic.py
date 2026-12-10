from collections.abc import AsyncIterator

import httpx

from base import BaseLLMClient
from config import Settings
from errors import LLMError, translate_error
from schemas import ChatMessage, ModelConfig, ModelResponse


class AnthropicClient(BaseLLMClient):
    def __init__(self, settings: Settings):
        import anthropic
        from anthropic import AsyncAnthropic

        self.sdk = anthropic
        self.model = settings.anthropic_model
        self.timeout = settings.timeout
        self.client = AsyncAnthropic(
            api_key=settings.anthropic_api_key.get_secret_value(),
            timeout=self.timeout,
            max_retries=0,
        )

    def _request(self, messages: list[ChatMessage], config: ModelConfig) -> dict:
        self.validate_messages(messages)
        system = []
        conversation = []
        for message in messages:
            if message.role == "system":
                system.append(message.content)
            else:
                conversation.append(message.model_dump())
        request = dict(model=self.model, messages=conversation, max_tokens=config.max_tokens)
        if system:
            request["system"] = "\n\n".join(system)
        # Haiku 5.5 no admite temperature: se valida en el contrato, pero no se envía.
        return request

    async def generate(self, messages: list[ChatMessage], config: ModelConfig) -> ModelResponse:
        request = self._request(messages, config)
        try:
            response = await self.client.messages.create(**request)
            content = "".join(block.text for block in response.content if block.type == "text")
            if not content:
                raise LLMError("empty_response", "Anthropic no devolvió texto.")
            return ModelResponse(provider="anthropic", content=content)
        except (self.sdk.APIError, httpx.HTTPError, TimeoutError) as error:
            raise translate_error(error, self.sdk) from None

    async def stream(self, messages: list[ChatMessage], config: ModelConfig) -> AsyncIterator[str]:
        request = self._request(messages, config)
        try:
            received = False
            async with self.client.messages.stream(**request) as stream:
                async for text in stream.text_stream:
                    if text:
                        received = True
                        yield text
            if not received:
                raise LLMError("empty_response", "Anthropic no devolvió texto.")
        except (self.sdk.APIError, httpx.HTTPError, TimeoutError) as error:
            raise translate_error(error, self.sdk) from None

    async def close(self) -> None:
        await self.client.close()
