"""
Intent classification router node.

Uses gpt-3.5-turbo for fast, cheap routing to research / calculation / conversation.
Caches common queries to reduce repeated routing costs.
"""

import json
import time
from typing import Any, Dict, List, Optional

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

import config
from memory.state_manager import get_state_manager
from utils.cost_tracker import get_cost_tracker
from utils.logger import logger

# Simple in-memory cache for common demo queries
_intent_cache: Dict[str, Dict[str, Any]] = {}


ROUTER_SYSTEM_PROMPT = """You are an intent classifier for a research assistant.
Classify the user query into exactly one category:
- "research": Questions requiring web/Wikipedia/arXiv lookup, comparisons, explanations of topics
- "calculation": Math expressions, numerical computations, formulas
- "conversation": Greetings, chitchat, meta questions about the bot

Respond with JSON only:
{"intent": "research|calculation|conversation", "confidence": 0.0-1.0, "suggested_tools": ["tool1", "tool2"]}

Suggested tools options: wikipedia, arxiv, web_search, calculator, none
For research: suggest wikipedia and/or arxiv. For calculation: calculator. For conversation: none."""


def _keyword_fallback(query: str) -> Dict[str, Any]:
    """Fast keyword-based routing when LLM unavailable."""
    q = query.lower()
    calc_keywords = ["calculate", "compute", "sqrt", "log", "*", "+", "-", "/", "**"]
    if any(k in q for k in calc_keywords) and any(c.isdigit() for c in q):
        return {
            "intent": "calculation",
            "confidence": 0.85,
            "suggested_tools": ["calculator"],
        }
    chat_keywords = ["hello", "hi", "thanks", "who are you", "help"]
    if any(k in q for k in chat_keywords) and len(q.split()) < 6:
        return {
            "intent": "conversation",
            "confidence": 0.8,
            "suggested_tools": [],
        }
    tools = ["wikipedia"]
    if any(k in q for k in ["paper", "arxiv", "research", "study", "recent"]):
        tools.append("arxiv")
    return {
        "intent": "research",
        "confidence": 0.75,
        "suggested_tools": tools,
    }


def route_intent(query: str, use_cache: bool = True) -> Dict[str, Any]:
    """
    Classify user intent and suggest tools.

    Returns: {intent, confidence, suggested_tools}
    """
    state = get_state_manager()
    state.set_stage("routing", node="router")
    logger.node_transition("start", "router", reason="classify intent")

    cache_key = query.strip().lower()
    if use_cache and cache_key in _intent_cache:
        result = _intent_cache[cache_key]
        logger.info("router", f"Cache hit for intent: {result['intent']}")
        state.last_intent = result["intent"]
        return result

    start = time.time()
    try:
        llm = ChatOpenAI(
            model=config.ROUTER_MODEL,
            temperature=0,
            openai_api_key=config.get_openai_api_key(),
        )
        response = llm.invoke([
            SystemMessage(content=ROUTER_SYSTEM_PROMPT),
            HumanMessage(content=f"Query: {query}"),
        ])
        latency = (time.time() - start) * 1000

        # Parse JSON from response
        content = response.content.strip()
        if "```" in content:
            content = content.split("```")[1].replace("json", "").strip()

        result = json.loads(content)
        result.setdefault("suggested_tools", [])

        # Track cost via usage metadata if available
        usage = getattr(response, "usage_metadata", None) or {}
        prompt_tokens = usage.get("input_tokens", len(query.split()) * 4)
        completion_tokens = usage.get("output_tokens", 50)
        get_cost_tracker().record(
            config.ROUTER_MODEL, "routing", prompt_tokens, completion_tokens, latency
        )

    except Exception as e:
        logger.warning("router", f"LLM routing failed, using keyword fallback: {e}")
        result = _keyword_fallback(query)

    if use_cache:
        _intent_cache[cache_key] = result

    state.last_intent = result.get("intent", "research")
    state.add_trace("route", intent=state.last_intent, confidence=result.get("confidence"))
    logger.info(
        "router",
        f"Intent: {result['intent']} (confidence={result.get('confidence', 0):.2f})",
        suggested_tools=result.get("suggested_tools"),
    )
    return result


def should_skip_planner(intent: str) -> bool:
    """Simple math and chat skip the planner node."""
    return intent in ("calculation", "conversation")
