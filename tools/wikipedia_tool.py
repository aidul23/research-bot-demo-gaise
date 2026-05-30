"""
Wikipedia search tool with retry logic and rate limiting.

Demonstrates production patterns: input validation, exponential backoff,
and graceful degradation when the API is unavailable.
"""

import time
from collections import deque
from typing import Any, Dict, List

import wikipedia
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

import config
from utils.logger import logger
from utils.validators import validate_wikipedia_query

# Rate limiting: track request timestamps in a sliding window
_request_times: deque = deque(maxlen=config.WIKIPEDIA_RATE_LIMIT)


class RateLimitError(Exception):
    pass


def _check_rate_limit() -> None:
    """Enforce max requests per minute."""
    now = time.time()
    # Remove timestamps older than 60 seconds
    while _request_times and now - _request_times[0] > 60:
        _request_times.popleft()
    if len(_request_times) >= config.WIKIPEDIA_RATE_LIMIT:
        raise RateLimitError(
            f"Wikipedia rate limit exceeded ({config.WIKIPEDIA_RATE_LIMIT}/min)"
        )
    _request_times.append(now)


def _compute_quality_score(summary: str, title: str) -> float:
    """Heuristic source quality score based on content length and title match."""
    score = 0.5
    if len(summary) > 200:
        score += 0.2
    if len(summary) > 500:
        score += 0.15
    if title and len(title) > 3:
        score += 0.15
    return min(score, 1.0)


@retry(
    stop=stop_after_attempt(config.MAX_RETRIES),
    wait=wait_exponential(multiplier=config.BACKOFF_FACTOR, min=1, max=10),
    retry=retry_if_exception_type((wikipedia.exceptions.HTTPTimeoutError, ConnectionError)),
    reraise=True,
)
def _fetch_wikipedia_page(query: str) -> wikipedia.WikipediaPage:
    """Internal fetch with retry — used by Phase 3."""
    _check_rate_limit()
    wikipedia.set_lang("en")
    return wikipedia.page(query, auto_suggest=True)


def search_wikipedia(query: str, use_retry: bool = True) -> Dict[str, Any]:
    """
    Search Wikipedia and return structured result.

    Args:
        query: Search term (2-100 chars)
        use_retry: If False, skip retry logic (Phase 2 brittleness demo)

    Returns:
        Dict with title, summary, url, source_quality_score
    """
    start = time.time()
    valid, msg = validate_wikipedia_query(query)
    if not valid:
        logger.warning("wikipedia", f"Validation failed: {msg}", query=query)
        return {"error": msg, "success": False}

    try:
        if use_retry:
            page = _fetch_wikipedia_page(query)
        else:
            _check_rate_limit()
            wikipedia.set_lang("en")
            page = wikipedia.page(query, auto_suggest=True)

        summary = page.summary[:1500] if page.summary else "No summary available."
        result = {
            "title": page.title,
            "summary": summary,
            "url": page.url,
            "source_quality_score": _compute_quality_score(summary, page.title),
            "success": True,
        }
        latency = (time.time() - start) * 1000
        logger.tool_call("wikipedia", query, result["title"], latency, success=True)
        return result

    except RateLimitError as e:
        logger.failure("wikipedia", "RateLimitError", str(e))
        return {"error": str(e), "success": False, "title": "Rate Limited"}

    except Exception as e:
        latency = (time.time() - start) * 1000
        logger.tool_call("wikipedia", query, str(e), latency, success=False)
        if use_retry:
            logger.failure("wikipedia", type(e).__name__, str(e), final_outcome="unavailable")
        return {
            "error": "Wikipedia unavailable",
            "detail": str(e),
            "success": False,
            "title": "Wikipedia unavailable",
        }


def wikipedia_tool_schema() -> Dict[str, Any]:
    """OpenAI function-calling schema for Wikipedia tool."""
    return {
        "type": "function",
        "function": {
            "name": "search_wikipedia",
            "description": "Search Wikipedia for information on a topic",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Topic to search on Wikipedia (2-100 chars)",
                    }
                },
                "required": ["query"],
            },
        },
    }
