"""Application configuration loaded from environment variables.

The LLM is configured through environment variables only; no secrets are
committed. Both DeepSeek (``DEEPSEEK_*``) and OpenAI-style (``OPENAI_*``)
variables are supported because DeepSeek exposes an OpenAI-compatible API.
``DEEPSEEK_*`` takes precedence when both are set.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# Load local .env when running from repository root.
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

DEEPSEEK_DEFAULT_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_DEFAULT_MODEL = "deepseek-chat"  # supports function calling + JSON output
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


def get_llm_api_key() -> str | None:
    """API key for the OpenAI-compatible LLM endpoint."""
    return os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY") or None


def get_llm_model() -> str:
    """Model name; defaults differ by provider so a bare key just works."""
    model = os.getenv("DEEPSEEK_MODEL") or os.getenv("OPENAI_MODEL")
    if model:
        return model
    if os.getenv("DEEPSEEK_API_KEY"):
        return DEEPSEEK_DEFAULT_MODEL
    return DEFAULT_OPENAI_MODEL


def get_llm_base_url() -> str | None:
    """Base URL; auto-fills DeepSeek's endpoint when the effective key is DeepSeek's."""
    base = os.getenv("DEEPSEEK_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    if base:
        return base
    if os.getenv("DEEPSEEK_API_KEY"):
        # The effective API key is DeepSeek's (it takes precedence), so point
        # the endpoint at DeepSeek unless the user explicitly set a base URL.
        return DEEPSEEK_DEFAULT_BASE_URL
    return None


# Backwards-compatible aliases (prefer get_llm_*).
def get_openai_api_key() -> str | None:
    return get_llm_api_key()


def get_openai_model() -> str:
    return get_llm_model()


def get_openai_base_url() -> str | None:
    return get_llm_base_url()


def get_max_revisions() -> int:
    try:
        return int(os.getenv("DATAPILOT_MAX_REVISIONS", "2"))
    except ValueError:
        return 2


def get_max_tool_calls() -> int:
    """Hard cap on tool executions per analysis run (anti-infinite-loop guard)."""
    try:
        return int(os.getenv("DATAPILOT_MAX_TOOL_CALLS", "20"))
    except ValueError:
        return 20


def get_max_iterations() -> int:
    """LangGraph recursion limit (super-steps) per invocation; hard backstop."""
    try:
        return int(os.getenv("DATAPILOT_MAX_ITERATIONS", "50"))
    except ValueError:
        return 50


def get_mock_llm_enabled() -> bool:
    """Whether to use the deterministic mock LLM (demo/CI mode)."""
    return os.getenv("DATAPILOT_MOCK_LLM", "").strip().lower() in {"1", "true", "yes", "on"}


def get_cors_origins() -> list[str]:
    raw = os.getenv("DATAPILOT_CORS_ORIGINS", "http://localhost:3000")
    return [origin.strip() for origin in raw.split(",") if origin.strip()]
