"""
Configuration and cost tracking for ResearchBot demo.

Centralizes API keys, model selection, pricing, retry settings,
and session-level cost thresholds used across all phases.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, Optional

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "gpt-4o-mini")
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "gpt-3.5-turbo")
ROUTER_MODEL = os.getenv("ROUTER_MODEL", "gpt-3.5-turbo")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# Token pricing per 1M tokens (USD) — update when OpenAI changes rates
TOKEN_PRICING: Dict[str, Dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},
    "text-embedding-3-small": {"input": 0.02, "output": 0.0},
}

# Max context window limits per model
CONTEXT_LIMITS: Dict[str, int] = {
    "gpt-4o-mini": 128_000,
    "gpt-3.5-turbo": 16_385,
    "text-embedding-3-small": 8_191,
}

# Retry configuration for API calls and tool execution
MAX_RETRIES = 3
BACKOFF_FACTOR = 2
RETRY_EXCEPTIONS = (Exception,)  # Narrowed per-tool in validators

# Cost alert threshold — warn when session spend exceeds this
COST_ALERT_THRESHOLD = float(os.getenv("COST_ALERT_THRESHOLD", "0.50"))

# OpenAI API key
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# LangSmith tracing — only enable when a real API key is configured
LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY", "")
_tracing_requested = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"
LANGCHAIN_TRACING_V2 = (
    _tracing_requested
    and bool(LANGCHAIN_API_KEY)
    and not LANGCHAIN_API_KEY.startswith("ls-your")
)
LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "research-bot-demo")

# Ensure LangChain picks up the resolved tracing flag before any imports use it
os.environ["LANGCHAIN_TRACING_V2"] = "true" if LANGCHAIN_TRACING_V2 else "false"
if LANGCHAIN_API_KEY:
    os.environ["LANGCHAIN_API_KEY"] = LANGCHAIN_API_KEY
if LANGCHAIN_PROJECT:
    os.environ["LANGCHAIN_PROJECT"] = LANGCHAIN_PROJECT

# Vector store persistence path
VECTOR_STORE_PATH = os.path.join(os.path.dirname(__file__), "data", "faiss_index")

# Rate limits (requests per minute)
WIKIPEDIA_RATE_LIMIT = 10
WEB_SEARCH_RATE_LIMIT = 5

# Tool timeouts (seconds)
ARXIV_TIMEOUT = 10
TOOL_TIMEOUT = 15


@dataclass
class ModelConfig:
    """Resolved model settings for a given component."""

    primary: str = DEFAULT_MODEL
    fallback: str = FALLBACK_MODEL
    router: str = ROUTER_MODEL
    embedding: str = EMBEDDING_MODEL


@dataclass
class SessionConfig:
    """Per-session settings that can be toggled from the UI."""

    phase: int = 3
    simulate_failure: bool = False
    failure_tool: str = "arxiv"  # Which tool to fail when simulating
    enable_langsmith: bool = LANGCHAIN_TRACING_V2
    cost_alert_threshold: float = COST_ALERT_THRESHOLD


def get_openai_api_key() -> str:
    """Return OpenAI API key or raise a helpful error."""
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY not set. Copy .env.example to .env and add your key."
        )
    return OPENAI_API_KEY


def calculate_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Calculate USD cost for a single LLM call."""
    pricing = TOKEN_PRICING.get(model, TOKEN_PRICING[DEFAULT_MODEL])
    input_cost = (prompt_tokens / 1_000_000) * pricing["input"]
    output_cost = (completion_tokens / 1_000_000) * pricing["output"]
    return round(input_cost + output_cost, 6)


def get_model_config() -> ModelConfig:
    """Return current model configuration."""
    return ModelConfig()


# Demo scenario presets shown in the Streamlit UI
DEMO_SCENARIOS = {
    "Simple Research": "What is transformer architecture in AI?",
    "Multi-Step Research": "Compare gradient descent and Adam optimizer",
    "Tool Failure Test": "Find recent papers on reinforcement learning",
    "Cost Optimization": "What is transformer architecture in AI?",  # Ask twice
    "Math Calculation": "calculate 25 * sqrt(144)",
    "Quantum Computing": "Tell me about quantum computing",
}
