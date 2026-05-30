"""
Tool execution node with validation, retry, and fallback.

Runs each planned step using appropriate tools. On failure: retry up to 3 times,
then fall back to alternative tools, then continue with partial results.
"""

import re
import time
from typing import Any, Callable, Dict, List, Optional

import config
from memory.state_manager import get_state_manager
from memory.vector_store import get_vector_store
from tools.arxiv_tool import search_arxiv, set_simulate_failure
from tools.calculator_tool import calculate
from tools.web_search_tool import search_web
from tools.wikipedia_tool import search_wikipedia
from utils.logger import logger

# Tool registry mapping names to callables
TOOL_REGISTRY: Dict[str, Callable] = {
    "wikipedia": lambda q, **kw: search_wikipedia(q, use_retry=kw.get("use_retry", True)),
    "arxiv": lambda q, **kw: search_arxiv(q, use_retry=kw.get("use_retry", True)),
    "web_search": lambda q, **kw: search_web(q, use_retry=kw.get("use_retry", True)),
    "calculator": lambda q, **kw: calculate(q, validate=kw.get("validate", True)),
}


def _infer_tool_from_step(step: str) -> str:
    """Map a plan step description to a tool name."""
    step_lower = step.lower()
    if "arxiv" in step_lower or "paper" in step_lower:
        return "arxiv"
    if "wikipedia" in step_lower or "define" in step_lower or "background" in step_lower:
        return "wikipedia"
    if "web" in step_lower or "search" in step_lower or "benchmark" in step_lower:
        return "web_search"
    if "calculat" in step_lower or "compute" in step_lower:
        return "calculator"
    if "synthes" in step_lower:
        return "synthesizer"
    return "wikipedia"


def _extract_query_from_step(step: str, original_query: str) -> str:
    """Extract search query from step text or fall back to original query."""
    # Try to extract text after colon
    if ":" in step:
        return step.split(":", 1)[1].strip()
    # Remove tool references
    cleaned = re.sub(
        r"(search|find|look up|get)\s+(wikipedia|arxiv|web)\s+(for|about)?",
        "",
        step,
        flags=re.I,
    ).strip()
    return cleaned if len(cleaned) > 5 else original_query


def execute_step(
    step: str,
    original_query: str,
    use_retry: bool = True,
    validate: bool = True,
) -> Dict[str, Any]:
    """Execute a single plan step with failure handling."""
    state = get_state_manager()
    tool_name = _infer_tool_from_step(step)

    if tool_name == "synthesizer":
        state.complete_step(step)
        return {"tool": "synthesizer", "skipped": True, "success": True}

    query = _extract_query_from_step(step, original_query)
    state.task_status.current_step = step
    state.add_trace("execute_start", step=step, tool=tool_name, query=query)

    logger.info("executor", f"Executing: {step[:60]}...", tool=tool_name)

    tool_fn = TOOL_REGISTRY.get(tool_name)
    if not tool_fn:
        return {"error": f"Unknown tool: {tool_name}", "success": False}

    result = tool_fn(query, use_retry=use_retry, validate=validate)
    state.record_tool_use(tool_name)

    # Fallback chain: arxiv → web_search
    if not result.get("success") and tool_name == "arxiv":
        logger.warning("executor", "arXiv failed, falling back to web search")
        fallback_query = query + " academic papers"
        result = search_web(fallback_query, use_retry=use_retry)
        result["fallback_from"] = "arxiv"
        state.record_tool_use("web_search")

    if not result.get("success"):
        state.record_failure(tool_name, result.get("error", "Unknown error"), {"step": step})
        logger.warning("executor", f"Step failed but continuing: {step[:40]}")

    state.complete_step(step)
    state.add_trace("execute_done", step=step, tool=tool_name, success=result.get("success"))
    return {"tool": tool_name, "query": query, "result": result, "success": result.get("success", False)}


def execute_plan(
    steps: List[str],
    original_query: str,
    use_retry: bool = True,
    validate: bool = True,
    check_memory: bool = True,
) -> Dict[str, Any]:
    """
    Execute all plan steps and collect results.

    Checks vector store first if check_memory=True (Phase 3 cost optimization).
    """
    state = get_state_manager()
    state.set_stage("executing", node="executor")
    logger.node_transition("planner", "executor", reason="run planned steps")

    # Memory check before expensive tool calls
    if check_memory:
        cached = get_vector_store().get_cached_answer(original_query)
        if cached:
            answer, similarity = cached
            return {
                "cached": True,
                "answer": answer,
                "similarity": similarity,
                "step_results": [],
                "sources": ["vector_memory"],
            }

    # Apply failure simulation if enabled
    set_simulate_failure(state.simulate_failure)

    step_results = []
    for i, step in enumerate(steps):
        if "synthes" in step.lower():
            continue  # Synthesis handled by synthesizer node

        logger.info("executor", f"Step {i + 1}/{len(steps)}: {step[:50]}...")
        result = execute_step(step, original_query, use_retry=use_retry, validate=validate)
        step_results.append(result)

    return {
        "cached": False,
        "step_results": step_results,
        "completed": len(state.task_status.completed_steps),
        "total": len(steps),
    }


def execute_calculation(expression: str, validate: bool = True) -> Dict[str, Any]:
    """Direct calculator execution for calculation intent."""
    state = get_state_manager()
    state.set_stage("executing", node="executor")
    logger.node_transition("router", "executor", reason="calculation — skip planner")
    result = calculate(expression, validate=validate)
    state.record_tool_use("calculator")
    return result


def execute_direct_tool(
    tool_name: str,
    query: str,
    use_retry: bool = True,
) -> Dict[str, Any]:
    """Execute a single tool directly (Phase 2 style)."""
    tool_fn = TOOL_REGISTRY.get(tool_name)
    if not tool_fn:
        return {"error": f"Unknown tool: {tool_name}", "success": False}
    return tool_fn(query, use_retry=use_retry, validate=False)
