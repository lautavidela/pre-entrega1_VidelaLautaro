from base import BaseLLMClient
from cliente_anthropic import AnthropicClient
from cliente_mock import MockClient
from cliente_openai import OpenAIClient
from config import Settings
from errors import LLMError, with_retry
from schemas import ChatMessage, ModelConfig, ModelResponse


class AsyncLLMManager:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings if settings is not None else Settings.from_env()

    def get_client(self) -> BaseLLMClient:
        provider = self.settings.llm_provider
        if provider == "openai":
            if not self.settings.openai_api_key or not self.settings.openai_api_key.get_secret_value().strip():
                raise LLMError("missing_key", "Falta OPENAI_API_KEY en el .env.")
            return OpenAIClient(self.settings)
        if provider == "anthropic":
            if not self.settings.anthropic_api_key or not self.settings.anthropic_api_key.get_secret_value().strip():
                raise LLMError("missing_key", "Falta ANTHROPIC_API_KEY en el .env.")
            return AnthropicClient(self.settings)
        if provider == "mock":
            return MockClient()
        raise LLMError("invalid_provider", "Proveedor desconocido.")

    async def generate_with_retry(self, client: BaseLLMClient, messages: list[ChatMessage], config: ModelConfig) -> ModelResponse:
        return await with_retry(
            lambda: client.generate(messages, config),
            attempts=self.settings.max_attempts,
            timeout=self.settings.timeout,
        )
