"""
Phase 1: Simple Chatbot — demonstrates context overload failure.

Single LLM call with entire conversation history. No tools, no memory
optimization. Token count and cost rise with each turn.
"""

import time
from typing import Any, Dict, List, Optional

from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import config
from memory.state_manager import get_state_manager
from utils.cost_tracker import get_cost_tracker
from utils.logger import logger

SYSTEM_PROMPT = """You are a helpful research assistant. Answer questions clearly and thoroughly.
You do not have access to external tools — rely on your training knowledge only."""


class Phase1SimpleChatbot:
    """
    Naive chatbot that sends full conversation history on every turn.

    Workshop demo: ask 5 follow-up questions and watch tokens/latency climb.
    """

    def __init__(self):
        self.state = get_state_manager()
        self.cost_tracker = get_cost_tracker()

    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimate (~4 chars per token) for demo display."""
        return max(len(text) // 4, 1)

    def chat(self, user_message: str) -> Dict[str, Any]:
        self.state.add_message("user", user_message)
        messages = self.state.get_messages()

        # Build full context — this is the anti-pattern we're demonstrating
        lc_messages = [SystemMessage(content=SYSTEM_PROMPT)]
        for msg in messages:
            if msg["role"] == "user":
                lc_messages.append(HumanMessage(content=msg["content"]))
            else:
                lc_messages.append(AIMessage(content=msg["content"]))

        # Estimate context size before call (grows every turn)
        context_text = " ".join(m.content for m in lc_messages if hasattr(m, "content"))
        estimated_context_tokens = self._estimate_tokens(context_text)

        start = time.time()
        try:
            llm = ChatOpenAI(
                model=config.DEFAULT_MODEL,
                temperature=0.7,
                openai_api_key=config.get_openai_api_key(),
            )
            response = llm.invoke(lc_messages)
            latency_ms = (time.time() - start) * 1000

            usage = getattr(response, "usage_metadata", None) or {}
            prompt_tokens = usage.get("input_tokens", estimated_context_tokens)
            completion_tokens = usage.get("output_tokens", self._estimate_tokens(response.content))

            cost = self.cost_tracker.record(
                config.DEFAULT_MODEL,
                "phase1_chat",
                prompt_tokens,
                completion_tokens,
                latency_ms,
            )

            answer = response.content
            self.state.add_message("assistant", answer)

            logger.info(
                "phase1",
                f"Turn complete — {prompt_tokens} prompt tokens (context growing!)",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=latency_ms,
                cost_usd=cost,
            )

            return {
                "answer": answer,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "latency_ms": latency_ms,
                "cost_usd": cost,
                "context_warning": prompt_tokens > 1500,
                "phase": 1,
            }

        except Exception as e:
            logger.error("phase1", f"LLM call failed: {e}")
            return {
                "answer": f"Error: {e}",
                "error": str(e),
                "phase": 1,
            }

    def get_metrics(self) -> Dict[str, Any]:
        """Return metrics for UI charts."""
        return {
            "tokens_per_turn": self.cost_tracker.tokens_per_turn(),
            "cost_per_turn": self.cost_tracker.cost_per_turn(),
            "total_cost": self.cost_tracker.total_cost,
            "turn_count": self.cost_tracker.call_count,
        }
