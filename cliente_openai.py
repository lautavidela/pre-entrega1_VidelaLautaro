from collections.abc import AsyncIterator

import httpx

from base import BaseLLMClient
from config import Settings
from errors import LLMError, translate_error
from schemas import ChatMessage, ModelConfig, ModelResponse


class OpenAIClient(BaseLLMClient):
    def __init__(self, settings: Settings):
        import openai
        from openai import AsyncOpenAI

        self.sdk = openai
        self.model = settings.openai_model
        self.timeout = settings.timeout
        self.client = AsyncOpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            timeout=self.timeout,
            max_retries=0,
        )

    def _request(self, messages: list[ChatMessage], config: ModelConfig) -> dict:
        self.validate_messages(messages)
        request = dict(
            model=self.model,
            messages=[message.model_dump() for message in messages],
            temperature=config.temperature,
            max_completion_tokens=config.max_tokens,
        )
        if self.model.startswith("gpt-6-luna"):
            request["reasoning_effort"] = "none"
        return request

    async def generate(self, messages: list[ChatMessage], config: ModelConfig) -> ModelResponse:
        request = self._request(messages, config)
        try:
            response = await self.client.chat.completions.create(**request)
            content = response.choices[0].message.content if response.choices else None
            if not content:
                raise LLMError("empty_response", "OpenAI no devolvió texto.")
            return ModelResponse(provider="openai", content=content)
        except (self.sdk.APIError, httpx.HTTPError, TimeoutError) as error:
            raise translate_error(error, self.sdk) from None

    async def stream(self, messages: list[ChatMessage], config: ModelConfig) -> AsyncIterator[str]:
        request = self._request(messages, config)
        try:
            stream = await self.client.chat.completions.create(**request, stream=True)
            received = False
            async with stream:
                async for chunk in stream:
                    if chunk.choices:
                        text = chunk.choices[0].delta.content
                        if text:
                            received = True
                            yield text
            if not received:
                raise LLMError("empty_response", "OpenAI no devolvió texto.")
        except (self.sdk.APIError, httpx.HTTPError, TimeoutError) as error:
            raise translate_error(error, self.sdk) from None

    async def close(self) -> None:
        await self.client.close()
