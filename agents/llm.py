"""Shared LLM configuration — uses api.z.ai proxy (Anthropic protocol) -> GLM backend."""
import os
import time
from langchain_anthropic import ChatAnthropic

MODEL = "glm-5-turbo"
BASE_URL = "https://api.z.ai/api/anthropic"
API_KEY = os.environ.get("GLM_API_KEY", "")
MAX_RETRIES = 5
RETRY_DELAY = 5


def get_llm(temperature: float = 0.3) -> ChatAnthropic:
    return ChatAnthropic(
        model=MODEL,
        api_key=API_KEY,
        base_url=BASE_URL,
        temperature=temperature,
    )


def llm_invoke(llm, messages, temperature: float | None = None):
    """Invoke LLM with rate-limit retry."""
    if temperature is not None:
        llm = ChatAnthropic(
            model=MODEL, api_key=API_KEY, base_url=BASE_URL, temperature=temperature,
        )
    for attempt in range(MAX_RETRIES):
        try:
            return llm.invoke(messages)
        except Exception as e:
            err = str(e)
            if "429" in err or "rate_limit" in err.lower() or "RESOURCE_EXHAUSTED" in err:
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_DELAY * (attempt + 1))
                    continue
            raise
