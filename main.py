import asyncio
from contextlib import aclosing

from pydantic import ValidationError

from errors import LLMError
from fabrica import AsyncLLMManager
from schemas import ChatMessage, ModelConfig


def show_error(error: LLMError) -> None:
    print(f"Error [{error.code}]: {error}")


async def main() -> None:
    try:
        manager = AsyncLLMManager()
        client = manager.get_client()
    except LLMError as error:
        show_error(error)
        return
    except ValidationError:
        print("Error de configuración. Revisá las variables del .env.")
        return
    except ImportError:
        print("Faltan dependencias. Ejecutá pip install -r requirements.txt.")
        return

    messages = [
        ChatMessage(role="system", content="Sos un profesor de física. Respondé brevemente en español."),
        ChatMessage(role="user", content="¿Qué es la entropía?"),
    ]
    config = ModelConfig(temperature=0.5, max_tokens=200)
    print(f"Proveedor: {manager.settings.llm_provider}")
    print(f"Pregunta: {messages[-1].content}\n")
    try:
        print("Respuesta normal:")
        try:
            response = await manager.generate_with_retry(client, messages, config)
            print(response.content)
        except LLMError as error:
            show_error(error)
            if not error.retryable:
                return  # no repetir una solicitud inválida o sin autorización

        print("\nRespuesta en streaming:")
        try:
            async with asyncio.timeout(manager.settings.timeout):
                async with aclosing(client.stream(messages, config)) as stream:
                    async for text in stream:
                        print(text, end="", flush=True)
            print()
        except LLMError as error:
            print()
            show_error(error)
        except TimeoutError:
            print("\nError [timeout]: Se agotó el tiempo de espera del streaming.")
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
