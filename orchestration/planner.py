"""
Task decomposition planner node.

Breaks complex research queries into executable steps shown in the UI
before tool execution begins.
"""

import json
import time
from typing import Any, Dict, List

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

import config
from memory.state_manager import get_state_manager
from utils.cost_tracker import get_cost_tracker
from utils.logger import logger

PLANNER_SYSTEM_PROMPT = """You are a research task planner. Decompose the user's research query
into 3-5 clear, actionable steps that can be executed with these tools:
- Wikipedia (definitions, background)
- arXiv (academic papers)
- Web search (current info, benchmarks)

Return JSON only:
{"steps": ["step 1 description", "step 2 description", ...]}

Each step should be specific and mention which tool to use when relevant.
Keep steps concise (under 15 words each)."""


def _fallback_plan(query: str, suggested_tools: List[str]) -> List[str]:
    """Generate a basic plan without LLM."""
    steps = [f"Search Wikipedia for background on: {query[:50]}"]
    if "arxiv" in suggested_tools:
        steps.append(f"Search arXiv for recent papers on: {query[:50]}")
    if "web_search" in suggested_tools:
        steps.append(f"Web search for current information on: {query[:50]}")
    steps.append("Synthesize findings into a coherent answer with citations")
    return steps


def create_plan(query: str, suggested_tools: List[str] = None) -> Dict[str, Any]:
    """
    Decompose research query into execution steps.

    Returns: {steps: List[str], raw_plan: str}
    """
    state = get_state_manager()
    state.set_stage("planning", node="planner")
    logger.node_transition("router", "planner", reason="research query needs decomposition")

    suggested_tools = suggested_tools or ["wikipedia", "arxiv"]
    start = time.time()

    try:
        llm = ChatOpenAI(
            model=config.DEFAULT_MODEL,
            temperature=0.3,
            openai_api_key=config.get_openai_api_key(),
        )
        response = llm.invoke([
            SystemMessage(content=PLANNER_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Query: {query}\n"
                f"Suggested tools: {', '.join(suggested_tools)}"
            )),
        ])
        latency = (time.time() - start) * 1000
        content = response.content.strip()
        if "```" in content:
            content = content.split("```")[1].replace("json", "").strip()

        parsed = json.loads(content)
        steps = parsed.get("steps", [])

        usage = getattr(response, "usage_metadata", None) or {}
        get_cost_tracker().record(
            config.DEFAULT_MODEL,
            "planning",
            usage.get("input_tokens", 200),
            usage.get("output_tokens", 100),
            latency,
        )

    except Exception as e:
        logger.warning("planner", f"LLM planning failed, using fallback: {e}")
        steps = _fallback_plan(query, suggested_tools)

    state.set_plan(steps)
    state.add_trace("plan", steps=steps)
    logger.info("planner", f"Created {len(steps)}-step plan", steps=steps)

    return {"steps": steps, "step_count": len(steps)}
