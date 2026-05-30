"""
Phase 2: Tools Added — demonstrates brittle tool calling.

LLM + function calling with all 4 tools. No retry logic, no input validation.
Failures crash or return gibberish — contrast with Phase 3 recovery.
"""

import json
import time
from typing import Any, Dict, List, Optional

from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

import config
from memory.state_manager import get_state_manager
from tools.arxiv_tool import search_arxiv, set_simulate_failure, arxiv_tool_schema
from tools.calculator_tool import calculate, calculator_tool_schema
from tools.web_search_tool import search_web, web_search_tool_schema
from tools.wikipedia_tool import search_wikipedia, wikipedia_tool_schema
from utils.cost_tracker import get_cost_tracker
from utils.logger import logger

SYSTEM_PROMPT = """You are a research assistant with access to tools.
Use tools when needed to answer questions. Always call the appropriate tool
for research queries rather than guessing."""

TOOLS = [
    wikipedia_tool_schema(),
    arxiv_tool_schema(),
    calculator_tool_schema(),
    web_search_tool_schema(),
]

TOOL_FUNCTIONS = {
    "search_wikipedia": lambda args: search_wikipedia(args["query"], use_retry=False),
    "search_arxiv": lambda args: search_arxiv(args["query"], use_retry=False),
    "calculate": lambda args: calculate(args["expression"], validate=False),
    "search_web": lambda args: search_web(args["query"], use_retry=False),
}


class Phase2ToolsChatbot:
    """
    Tool-enabled chatbot WITHOUT production safeguards.

    Demonstrates: unvalidated inputs, no retries, crashes on API failure.
    """

    def __init__(self):
        self.state = get_state_manager()
        self.cost_tracker = get_cost_tracker()
        self._messages: List = []

    def chat(self, user_message: str) -> Dict[str, Any]:
        self.state.add_message("user", user_message)
        set_simulate_failure(self.state.simulate_failure)

        if not self._messages:
            self._messages = [SystemMessage(content=SYSTEM_PROMPT)]
        self._messages.append(HumanMessage(content=user_message))

        start = time.time()
        tool_calls_made = []

        try:
            llm = ChatOpenAI(
                model=config.DEFAULT_MODEL,
                temperature=0,
                openai_api_key=config.get_openai_api_key(),
            ).bind_tools(TOOLS)

            response = llm.invoke(self._messages)
            latency_ms = (time.time() - start) * 1000

            usage = getattr(response, "usage_metadata", None) or {}
            self.cost_tracker.record(
                config.DEFAULT_MODEL,
                "phase2_routing",
                usage.get("input_tokens", 300),
                usage.get("output_tokens", 100),
                latency_ms,
            )

            self._messages.append(response)

            # Execute tool calls WITHOUT retry or validation (brittle!)
            if response.tool_calls:
                for tool_call in response.tool_calls:
                    tool_name = tool_call["name"]
                    tool_args = tool_call["args"]
                    tool_calls_made.append({"tool": tool_name, "args": tool_args})

                    logger.info("phase2", f"Calling tool: {tool_name}", args=tool_args)

                    fn = TOOL_FUNCTIONS.get(tool_name)
                    if not fn:
                        raise ValueError(f"Unknown tool: {tool_name}")

                    # No try/except recovery — let failures propagate (demo point!)
                    result = fn(tool_args)
                    self.state.record_tool_use(tool_name.replace("search_", ""))

                    if not result.get("success", True):
                        # Phase 2: return raw error, no fallback
                        error_msg = result.get("error", "Tool failed")
                        self.state.record_failure(tool_name, error_msg)
                        raise RuntimeError(f"Tool '{tool_name}' failed: {error_msg}")

                    self._messages.append(
                        ToolMessage(
                            content=json.dumps(result, default=str)[:4000],
                            tool_call_id=tool_call["id"],
                        )
                    )

                # Get final answer after tool results
                final = llm.invoke(self._messages)
                answer = final.content
                self._messages.append(final)
            else:
                answer = response.content

            self.state.add_message("assistant", answer)

            return {
                "answer": answer,
                "tool_calls": tool_calls_made,
                "latency_ms": latency_ms,
                "phase": 2,
                "success": True,
            }

        except Exception as e:
            logger.error("phase2", f"System crashed: {e}", error_type=type(e).__name__)
            error_answer = (
                f"**System Error (Phase 2 — no recovery)**\n\n"
                f"```{type(e).__name__}: {e}```\n\n"
                f"Phase 2 has no retry logic or fallback. "
                f"Switch to Phase 3 to see production-grade error handling."
            )
            self.state.add_message("assistant", error_answer)
            return {
                "answer": error_answer,
                "error": str(e),
                "error_type": type(e).__name__,
                "tool_calls": tool_calls_made,
                "phase": 2,
                "success": False,
                "crashed": True,
            }
