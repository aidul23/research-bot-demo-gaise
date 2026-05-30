"""
DuckDuckGo web search tool with rate limiting.

Used as fallback when arXiv or Wikipedia fail in Phase 3.
Returns top 3 results with snippets.
"""

import time
from collections import deque
from typing import Any, Dict, List

import config
from utils.logger import logger
from utils.validators import validate_web_search_query

_request_times: deque = deque(maxlen=config.WEB_SEARCH_RATE_LIMIT)


def _check_rate_limit() -> None:
    now = time.time()
    while _request_times and now - _request_times[0] > 60:
        _request_times.popleft()
    if len(_request_times) >= config.WEB_SEARCH_RATE_LIMIT:
        raise Exception(f"Web search rate limit exceeded ({config.WEB_SEARCH_RATE_LIMIT}/min)")
    _request_times.append(now)


def search_web(query: str, max_results: int = 3, use_retry: bool = True) -> Dict[str, Any]:
    """
    Search the web via DuckDuckGo instant answers / text search.

    Returns top results with title, snippet, and URL.
    """
    start = time.time()
    valid, msg = validate_web_search_query(query)
    if not valid:
        return {"error": msg, "success": False, "results": []}

    attempts = config.MAX_RETRIES if use_retry else 1
    last_error: Exception = Exception("Unknown error")

    for attempt in range(1, attempts + 1):
        try:
            _check_rate_limit()
            # Import here to avoid hard dependency at module load
            from duckduckgo_search import DDGS

            results: List[Dict[str, str]] = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=max_results):
                    results.append({
                        "title": r.get("title", ""),
                        "snippet": r.get("body", "")[:300],
                        "url": r.get("href", ""),
                    })

            latency = (time.time() - start) * 1000
            if not results:
                logger.info("web_search", f"No results for: {query}")
                return {
                    "results": [],
                    "message": "No results found",
                    "success": True,
                }

            logger.tool_call(
                "web_search", query, f"{len(results)} results", latency,
                success=True, retry_attempt=attempt - 1,
            )
            return {"results": results, "count": len(results), "success": True}

        except Exception as e:
            last_error = e
            if attempt < attempts:
                wait = config.BACKOFF_FACTOR ** attempt
                logger.warning("web_search", f"Attempt {attempt} failed, retry in {wait}s")
                time.sleep(wait)

    latency = (time.time() - start) * 1000
    logger.tool_call("web_search", query, str(last_error), latency, success=False)
    logger.failure("web_search", type(last_error).__name__, str(last_error))
    return {
        "error": "No results found",
        "detail": str(last_error),
        "results": [],
        "success": False,
    }


def web_search_tool_schema() -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for current information",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Web search query",
                    }
                },
                "required": ["query"],
            },
        },
    }
