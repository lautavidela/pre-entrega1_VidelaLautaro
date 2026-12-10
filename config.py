import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, SecretStr


class Settings(BaseModel):
    llm_provider: Literal["openai", "anthropic", "mock"] = "mock"
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    openai_model: str = Field(default="gpt-6-luna", min_length=1)
    anthropic_model: str = Field(default="claude-haiku-5-5", min_length=1)
    timeout: float = Field(default=30, gt=0, allow_inf_nan=False)
    max_attempts: int = Field(default=3, ge=1, le=5)

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv(Path(__file__).with_name(".env"), override=False)
        return cls(
            llm_provider=os.getenv("LLM_PROVIDER", "mock").strip().lower(),
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
            openai_model=os.getenv("OPENAI_MODEL", "gpt-6-luna").strip(),
            anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5").strip(),
            timeout=os.getenv("LLM_TIMEOUT", "30"),
            max_attempts=os.getenv("LLM_MAX_ATTEMPTS", "3"),
        )
