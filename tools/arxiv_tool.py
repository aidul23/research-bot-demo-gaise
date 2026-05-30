"""
arXiv paper search tool.

Searches by keyword or arXiv ID, returns top 5 papers with metadata.
Includes timeout handling and graceful empty-result responses.
"""

import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from typing import Any, Dict, List, Optional

import arxiv

import config
from utils.logger import logger
from utils.validators import validate_arxiv_query

# Module-level flag for demo failure simulation
_simulate_failure: bool = False

# arXiv ID patterns — avoid treating keyword queries like "machine learning" as IDs
_ARXIV_ID_PATTERNS = (
    re.compile(r"^\d{4}\.\d{4,5}(v\d+)?$"),          # 1706.03762, 1706.03762v2
    re.compile(r"^[a-z\-]+/\d{7}(v\d+)?$", re.I),    # cs/0601001
)


def set_simulate_failure(enabled: bool) -> None:
    """Toggle simulated API failure for workshop demo."""
    global _simulate_failure
    _simulate_failure = enabled


def _looks_like_arxiv_id(query: str) -> bool:
    """Return True only for valid arXiv ID formats, not keyword searches."""
    q = query.strip().replace("arXiv:", "").replace("arxiv:", "")
    if not q or " " in q:
        return False
    return any(p.match(q) for p in _ARXIV_ID_PATTERNS)


def _format_paper(paper: arxiv.Result) -> Dict[str, Any]:
    return {
        "title": paper.title,
        "authors": [a.name for a in paper.authors[:5]],
        "abstract": paper.summary[:500] + "..." if len(paper.summary) > 500 else paper.summary,
        "pdf_url": paper.pdf_url,
        "published_date": paper.published.strftime("%Y-%m-%d") if paper.published else "",
        "arxiv_id": paper.entry_id.split("/")[-1],
    }


def _search_arxiv_internal(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    """Run arXiv search — may raise on network/API errors."""
    if _simulate_failure:
        raise ConnectionError("Simulated arXiv API failure for demo")

    # Only attempt ID lookup for strings that match arXiv ID format
    if _looks_like_arxiv_id(query):
        arxiv_id = query.strip().replace("arXiv:", "").replace("arxiv:", "")
        try:
            paper = next(arxiv.Client().results(arxiv.Search(id_list=[arxiv_id])))
            return [_format_paper(paper)]
        except StopIteration:
            pass  # Fall through to keyword search

    client = arxiv.Client()
    search = arxiv.Search(query=query, max_results=max_results, sort_by=arxiv.SortCriterion.Relevance)
    papers = list(client.results(search))
    return [_format_paper(p) for p in papers]


def search_arxiv(
    query: str,
    max_results: int = 5,
    use_retry: bool = True,
    timeout: int = config.ARXIV_TIMEOUT,
) -> Dict[str, Any]:
    """
    Search arXiv for academic papers.

    Args:
        query: Keyword or arXiv ID
        max_results: Number of papers to return (default 5)
        use_retry: Enable retry with backoff (Phase 3)
        timeout: Request timeout in seconds
    """
    start = time.time()
    valid, msg = validate_arxiv_query(query)
    if not valid:
        return {"error": msg, "success": False, "papers": []}

    attempts = config.MAX_RETRIES if use_retry else 1
    last_error: Optional[Exception] = None

    for attempt in range(1, attempts + 1):
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_search_arxiv_internal, query, max_results)
                papers = future.result(timeout=timeout)

            latency = (time.time() - start) * 1000
            if not papers:
                logger.info("arxiv", f"No results for query: {query}")
                return {
                    "papers": [],
                    "count": 0,
                    "message": "No papers found for this query",
                    "success": True,
                }

            result = {"papers": papers, "count": len(papers), "success": True}
            logger.tool_call(
                "arxiv", query, f"{len(papers)} papers", latency,
                success=True, retry_attempt=attempt - 1,
            )
            return result

        except (FuturesTimeout, ConnectionError, Exception) as e:
            last_error = e
            latency = (time.time() - start) * 1000
            logger.tool_call(
                "arxiv", query, str(e), latency,
                success=False, retry_attempt=attempt,
            )
            if attempt < attempts:
                wait_time = config.BACKOFF_FACTOR ** attempt
                logger.warning(
                    "arxiv",
                    f"Attempt {attempt} failed, retrying in {wait_time}s",
                    error=str(e),
                )
                time.sleep(wait_time)

    logger.failure(
        "arxiv",
        type(last_error).__name__ if last_error else "Unknown",
        str(last_error),
        retry_attempts=attempts,
        final_outcome="failed",
    )
    return {
        "error": f"arXiv search failed after {attempts} attempts",
        "detail": str(last_error),
        "papers": [],
        "success": False,
    }


def arxiv_tool_schema() -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "search_arxiv",
            "description": "Search arXiv for academic papers by keyword or arXiv ID",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search keywords or arXiv paper ID",
                    }
                },
                "required": ["query"],
            },
        },
    }
