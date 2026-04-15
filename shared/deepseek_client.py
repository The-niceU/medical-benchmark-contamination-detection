import os
import time
from dataclasses import dataclass
from typing import Iterable, Optional

from openai import APIError, APITimeoutError, OpenAI, RateLimitError
from dotenv import load_dotenv


load_dotenv()


DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
DEFAULT_MODEL = "deepseek-chat"


@dataclass(frozen=True)
class LLMSettings:
    api_key: str
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    timeout_seconds: int = 60
    max_retries: int = 3
    retry_delay_seconds: float = 2.0

    @classmethod
    def from_env(cls) -> "LLMSettings":
        api_key = (
            os.getenv("DEEPSEEK_API_KEY")
            or os.getenv("OPENAI_COMPATIBLE_API_KEY")
            or os.getenv("LLM_API_KEY")
        )
        if not api_key:
            raise RuntimeError(
                "Missing API key. Set DEEPSEEK_API_KEY, OPENAI_COMPATIBLE_API_KEY, or LLM_API_KEY."
            )

        base_url = (
            os.getenv("DEEPSEEK_BASE_URL")
            or os.getenv("OPENAI_COMPATIBLE_BASE_URL")
            or os.getenv("LLM_BASE_URL")
            or DEFAULT_BASE_URL
        )
        model = (
            os.getenv("DEEPSEEK_MODEL")
            or os.getenv("OPENAI_COMPATIBLE_MODEL")
            or os.getenv("LLM_MODEL")
            or DEFAULT_MODEL
        )
        timeout_seconds = int(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
        max_retries = int(os.getenv("LLM_MAX_RETRIES", "3"))
        retry_delay_seconds = float(os.getenv("LLM_RETRY_DELAY_SECONDS", "2"))
        return cls(
            api_key=api_key,
            base_url=base_url.rstrip("/"),
            model=model,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_delay_seconds=retry_delay_seconds,
        )


class DeepSeekChatClient:
    def __init__(self, settings: Optional[LLMSettings] = None):
        self.settings = settings or LLMSettings.from_env()
        self.client = OpenAI(
            api_key=self.settings.api_key,
            base_url=self.settings.base_url,
            timeout=self.settings.timeout_seconds,
        )

    def complete(
        self,
        *,
        messages: Iterable[dict],
        temperature: float = 0.0,
        max_tokens: int = 256,
        model: Optional[str] = None,
    ) -> str:
        last_error: Optional[Exception] = None
        for attempt in range(1, self.settings.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=model or self.settings.model,
                    messages=list(messages),
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                content = response.choices[0].message.content
                if isinstance(content, str):
                    return content.strip()
                if isinstance(content, list):
                    text_fragments = [
                        part.text for part in content if getattr(part, "type", None) == "text"
                    ]
                    return "".join(text_fragments).strip()
                return str(content).strip()
            except (APIError, APITimeoutError, RateLimitError) as exc:
                last_error = exc
                if attempt >= self.settings.max_retries:
                    break
                time.sleep(self.settings.retry_delay_seconds)

        raise RuntimeError(f"LLM request failed after retries: {last_error}") from last_error
