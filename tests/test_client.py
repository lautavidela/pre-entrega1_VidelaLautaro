import asyncio
import io
import os
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from pydantic import ValidationError

from base import BaseLLMClient
from cliente_mock import MockClient, RESPONSE
from config import Settings
from errors import LLMError, with_retry
from fabrica import AsyncLLMManager
from main import main
from schemas import ChatMessage, ModelConfig


MESSAGES = [ChatMessage(role="system", content="Profesor"), ChatMessage(role="user", content="¿Qué es la entropía?")]
CONFIG = ModelConfig()


class FakeSDK:
    class APIError(Exception):
        pass

    class APIConnectionError(APIError):
        pass

    class APITimeoutError(APIConnectionError):
        pass

    class APIStatusError(APIError):
        pass

    class AuthenticationError(APIStatusError):
        pass

    class RateLimitError(APIStatusError):
        pass


async def chunks(*items):
    for item in items:
        if isinstance(item, Exception):
            raise item
        yield item


class FakeStream:
    def __init__(self, *items):
        self.items = items
        self.closed = False

    def __aiter__(self):
        return chunks(*self.items)

    @property
    def text_stream(self):
        return chunks(*self.items)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        self.closed = True


def fake_openai_chunk(text):
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text))])


def make_client(provider):
    create = AsyncMock()
    close = AsyncMock()
    stream = MagicMock()
    sdk = FakeSDK()
    if provider == "openai":
        sdk.AsyncOpenAI = MagicMock(return_value=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), close=close))
    else:
        sdk.AsyncAnthropic = MagicMock(return_value=SimpleNamespace(messages=SimpleNamespace(create=create, stream=stream), close=close))
    settings = Settings(llm_provider=provider, openai_api_key="fake-test-key", anthropic_api_key="fake-test-key")
    with patch.dict(sys.modules, {provider: sdk}):
        client = AsyncLLMManager(settings).get_client()
    return client, create, stream, close


class SchemaTests(unittest.TestCase):
    def test_valid_boundaries(self):
        for temperature in (0, 2):
            self.assertEqual(ModelConfig(temperature=temperature, max_tokens=1).temperature, temperature)

    def test_invalid_temperature(self):
        for value in (-0.1, 2.1, float("nan")):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                ModelConfig(temperature=value)

    def test_invalid_max_tokens(self):
        for value in (0, -1, 1.5, True):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                ModelConfig(max_tokens=value)

    def test_invalid_messages(self):
        for role, content in [("unknown", "hi"), ("user", ""), ("user", "   ")]:
            with self.subTest(role=role, content=content), self.assertRaises(ValidationError):
                ChatMessage(role=role, content=content)

    def test_abstract_contract(self):
        with self.assertRaises(TypeError):
            BaseLLMClient()

    def test_invalid_provider(self):
        with self.assertRaises(ValidationError):
            Settings(llm_provider="other")

    def test_missing_keys(self):
        for provider in ("openai", "anthropic"):
            with self.subTest(provider=provider), self.assertRaises(LLMError) as ctx:
                AsyncLLMManager(Settings(llm_provider=provider)).get_client()
            self.assertEqual(ctx.exception.code, "missing_key")

    def test_secret_masked(self):
        settings = Settings(openai_api_key="secret-test-key")
        self.assertNotIn("secret-test-key", repr(settings))


class AsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_mock(self):
        client = AsyncLLMManager(Settings()).get_client()
        self.assertIsInstance(client, MockClient)
        response = await client.generate(MESSAGES, CONFIG)
        parts = [part async for part in client.stream(MESSAGES, CONFIG)]
        self.assertEqual(response.content, RESPONSE)
        self.assertEqual("".join(parts), response.content)
        self.assertGreater(len(parts), 1)

    async def test_openai_normal_and_stream(self):
        client, create, _, close = make_client("openai")
        self.assertIsInstance(client, BaseLLMClient)
        create.return_value = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Hola mundo"))])
        self.assertEqual((await client.generate(MESSAGES, CONFIG)).content, "Hola mundo")
        args = create.call_args.kwargs
        self.assertEqual(args["messages"][0]["role"], "system")
        self.assertEqual(args["temperature"], CONFIG.temperature)
        self.assertEqual(args["max_completion_tokens"], CONFIG.max_tokens)
        self.assertEqual(args["reasoning_effort"], "none")
        fake_stream = FakeStream(SimpleNamespace(choices=[]), fake_openai_chunk(None), fake_openai_chunk("Hola"), fake_openai_chunk(" mundo"))
        create.return_value = fake_stream
        self.assertEqual([p async for p in client.stream(MESSAGES, CONFIG)], ["Hola", " mundo"])
        self.assertTrue(create.call_args.kwargs["stream"])
        self.assertTrue(fake_stream.closed)
        await client.close()
        close.assert_awaited_once()

    async def test_anthropic_normal_and_stream(self):
        client, create, stream, close = make_client("anthropic")
        create.return_value = SimpleNamespace(content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text="Hola"), SimpleNamespace(type="text", text=" mundo")])
        self.assertEqual((await client.generate(MESSAGES, CONFIG)).content, "Hola mundo")
        args = create.call_args.kwargs
        self.assertEqual(args["system"], "Profesor")
        self.assertEqual(args["messages"], [MESSAGES[1].model_dump()])
        self.assertEqual(args["max_tokens"], CONFIG.max_tokens)
        self.assertNotIn("temperature", args)
        fake_stream = FakeStream("Hola", " mundo")
        stream.return_value = fake_stream
        self.assertEqual([p async for p in client.stream(MESSAGES, CONFIG)], ["Hola", " mundo"])
        self.assertTrue(fake_stream.closed)
        await client.close()
        close.assert_awaited_once()

    async def test_provider_errors(self):
        for provider in ("openai", "anthropic"):
            client, create, _, _ = make_client(provider)
            for failure, code, retryable in [(FakeSDK.AuthenticationError("secret"), "authentication", False), (FakeSDK.RateLimitError(), "rate_limit", True), (FakeSDK.APIConnectionError(), "connection", True), (FakeSDK.APITimeoutError(), "timeout", True)]:
                with self.subTest(provider=provider, code=code):
                    create.side_effect = failure
                    with self.assertRaises(LLMError) as ctx:
                        await client.generate(MESSAGES, CONFIG)
                    self.assertEqual(ctx.exception.code, code)
                    self.assertEqual(ctx.exception.retryable, retryable)
                    self.assertNotIn("secret", str(ctx.exception))

    async def test_stream_interruption(self):
        for provider in ("openai", "anthropic"):
            client, create, stream, _ = make_client(provider)
            first = fake_openai_chunk("Hola") if provider == "openai" else "Hola"
            fake_stream = FakeStream(first, httpx.ReadError("network"))
            create.return_value = fake_stream
            stream.return_value = fake_stream
            parts = []
            with self.assertRaises(LLMError) as ctx:
                async for part in client.stream(MESSAGES, CONFIG):
                    parts.append(part)
            self.assertEqual(parts, ["Hola"])
            self.assertEqual(ctx.exception.code, "connection")
            self.assertTrue(fake_stream.closed)

    async def test_retry_then_success(self):
        operation = AsyncMock(side_effect=[LLMError("rate_limit", "limit", True), LLMError("connection", "red", True), "ok"])
        with patch("errors.asyncio.sleep", new_callable=AsyncMock) as sleep:
            self.assertEqual(await with_retry(operation, 3, 1), "ok")
        self.assertEqual(operation.await_count, 3)
        self.assertEqual([c.args[0] for c in sleep.await_args_list], [2, 4])

    async def test_no_retry_authentication(self):
        operation = AsyncMock(side_effect=LLMError("authentication", "key"))
        with self.assertRaises(LLMError):
            await with_retry(operation, 3, 1)
        operation.assert_awaited_once()

    async def test_retry_exhaustion(self):
        operation = AsyncMock(side_effect=LLMError("connection", "red", True))
        with patch("errors.asyncio.sleep", new_callable=AsyncMock), self.assertRaises(LLMError):
            await with_retry(operation, 3, 1)
        self.assertEqual(operation.await_count, 3)

    async def test_timeout(self):
        async def slow():
            await asyncio.sleep(1)
        with self.assertRaises(LLMError) as ctx:
            await with_retry(slow, 1, 0.01)
        self.assertEqual(ctx.exception.code, "timeout")

    async def test_main_bad_key_controlled(self):
        client, create, _, close = make_client("openai")
        create.side_effect = FakeSDK.AuthenticationError("private detail")
        manager = AsyncLLMManager(Settings(llm_provider="openai", openai_api_key="fake"))
        output = io.StringIO()
        with patch("main.AsyncLLMManager", return_value=manager), patch.object(manager, "get_client", return_value=client), redirect_stdout(output):
            await main()
        self.assertIn("Error [authentication]", output.getvalue())
        self.assertNotIn("private detail", output.getvalue())
        create.assert_awaited_once()
        close.assert_awaited_once()

    async def test_main_mock(self):
        output = io.StringIO()
        with patch.dict(os.environ, {"LLM_PROVIDER": "mock"}), redirect_stdout(output):
            await main()
        self.assertIn("Respuesta en streaming:", output.getvalue())
        self.assertEqual(output.getvalue().count(RESPONSE), 2)


if __name__ == "__main__":
    unittest.main()
