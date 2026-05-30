"""
Answer synthesis node.

Combines tool outputs into a coherent, cited response.
Handles partial results gracefully when some tools fail.
"""

import json
import time
from typing import Any, Dict, List, Optional

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

import config
from memory.state_manager import get_state_manager
from memory.vector_store import get_vector_store
from utils.cost_tracker import get_cost_tracker
from utils.logger import logger

SYNTHESIZER_SYSTEM_PROMPT = """You are a research assistant synthesizing information from multiple sources.
Write a clear, well-structured answer that:
1. Directly addresses the user's question
2. Cites sources inline using [Wikipedia], [arXiv:ID], or [Web Search]
3. Acknowledges any gaps if sources failed or returned partial data
4. Uses markdown formatting for readability

Keep the answer concise but informative (200-400 words)."""


def _format_step_results(step_results: List[Dict[str, Any]]) -> str:
    """Format raw tool outputs for the synthesizer prompt."""
    sections = []
    for i, sr in enumerate(step_results, 1):
        tool = sr.get("tool", "unknown")
        result = sr.get("result", {})
        if not result.get("success"):
            sections.append(f"### Step {i} ({tool}) — FAILED\nError: {result.get('error', 'unknown')}")
            continue

        if tool == "wikipedia":
            sections.append(
                f"### Wikipedia: {result.get('title', '')}\n"
                f"{result.get('summary', '')[:800]}\n"
                f"URL: {result.get('url', '')}"
            )
        elif tool == "arxiv":
            papers = result.get("papers", [])
            for p in papers[:3]:
                sections.append(
                    f"### arXiv: {p.get('arxiv_id', '')}\n"
                    f"Title: {p.get('title', '')}\n"
                    f"Authors: {', '.join(p.get('authors', []))}\n"
                    f"Abstract: {p.get('abstract', '')[:400]}"
                )
        elif tool == "web_search":
            for r in result.get("results", [])[:3]:
                sections.append(
                    f"### Web: {r.get('title', '')}\n"
                    f"{r.get('snippet', '')}\n"
                    f"URL: {r.get('url', '')}"
                )
        elif tool == "calculator":
            sections.append(
                f"### Calculation\n"
                f"{result.get('expression', '')} = {result.get('result', '')}"
            )
    return "\n\n".join(sections) if sections else "No tool results available."


def _extract_sources(step_results: List[Dict[str, Any]]) -> List[str]:
    sources = []
    for sr in step_results:
        result = sr.get("result", {})
        tool = sr.get("tool", "")
        if not result.get("success"):
            continue
        if tool == "wikipedia":
            sources.append(f"Wikipedia: {result.get('title', '')}")
        elif tool == "arxiv":
            for p in result.get("papers", [])[:3]:
                sources.append(f"arXiv:{p.get('arxiv_id', '')}")
        elif tool == "web_search":
            for r in result.get("results", [])[:2]:
                sources.append(f"Web: {r.get('title', '')}")
    return sources


def synthesize_answer(
    query: str,
    step_results: Optional[List[Dict[str, Any]]] = None,
    cached_answer: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Synthesize final answer from tool outputs or return cached result.

    Returns: {answer, sources, partial, cost_saved}
    """
    state = get_state_manager()
    state.set_stage("synthesizing", node="synthesizer")
    logger.node_transition("executor", "synthesizer", reason="combine results")

    if cached_answer:
        state.set_stage("done", node="synthesizer")
        return {
            "answer": cached_answer + "\n\n*(Retrieved from memory — near-zero cost)*",
            "sources": ["vector_memory"],
            "partial": False,
            "cached": True,
        }

    step_results = step_results or []
    sources = _extract_sources(step_results)
    partial = any(not sr.get("success") for sr in step_results)
    formatted = _format_step_results(step_results)

    start = time.time()
    try:
        llm = ChatOpenAI(
            model=config.DEFAULT_MODEL,
            temperature=0.4,
            openai_api_key=config.get_openai_api_key(),
        )
        response = llm.invoke([
            SystemMessage(content=SYNTHESIZER_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"User question: {query}\n\n"
                f"Research findings:\n{formatted}\n\n"
                f"Available sources: {', '.join(sources) if sources else 'none'}"
                f"{' Note: Some sources failed — acknowledge gaps.' if partial else ''}"
            )),
        ])
        latency = (time.time() - start) * 1000
        answer = response.content

        usage = getattr(response, "usage_metadata", None) or {}
        get_cost_tracker().record(
            config.DEFAULT_MODEL,
            "synthesis",
            usage.get("input_tokens", 500),
            usage.get("output_tokens", 300),
            latency,
        )

    except Exception as e:
        logger.error("synthesizer", f"Synthesis failed: {e}")
        # Graceful degradation: return raw formatted results
        answer = f"## Research Results\n\n{formatted}\n\n*Note: Full synthesis unavailable.*"

    # Store successful research in vector memory for future cache hits
    if step_results and any(sr.get("success") for sr in step_results):
        try:
            get_vector_store().add(query=query, answer=answer, sources=sources)
        except Exception as e:
            logger.warning("synthesizer", f"Could not store in vector memory: {e}")

    state.set_stage("done", node="synthesizer")
    state.add_trace("synthesize", sources=sources, partial=partial)
    logger.info("synthesizer", "Answer synthesized", source_count=len(sources), partial=partial)

    return {
        "answer": answer,
        "sources": sources,
        "partial": partial,
        "cached": False,
    }


def synthesize_conversation(query: str) -> str:
    """Simple conversational response without tools."""
    state = get_state_manager()
    state.set_stage("done", node="synthesizer")

    greetings = ["hello", "hi", "hey", "thanks", "thank you"]
    if any(g in query.lower() for g in greetings):
        return (
            "Hello! I'm ResearchBot, your agentic research assistant. "
            "Ask me to research topics, find academic papers, or calculate math expressions. "
            "Try selecting a demo scenario from the sidebar!"
        )
    return (
        "I'm here to help with research questions, calculations, and general conversation. "
        "For the best demo experience, try Phase 3 with a research query!"
    )
