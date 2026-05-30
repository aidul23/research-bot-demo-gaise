"""
Tool input validation for ResearchBot demo.

Phase 3 uses these validators before every tool call; Phase 2 skips them
to demonstrate brittle behavior.
"""

import re
from typing import Tuple


def validate_wikipedia_query(query: str) -> Tuple[bool, str]:
    """Validate Wikipedia search query length."""
    if not query or not query.strip():
        return False, "Query cannot be empty"
    if len(query) < 2:
        return False, "Query too short (minimum 2 characters)"
    if len(query) > 100:
        return False, "Query too long (maximum 100 characters)"
    return True, "Valid"


def validate_arxiv_query(query: str) -> Tuple[bool, str]:
    """Validate arXiv search query or arXiv ID."""
    if not query or not query.strip():
        return False, "Query cannot be empty"
    if len(query) > 200:
        return False, "Query too long (maximum 200 characters)"
    return True, "Valid"


def validate_web_search_query(query: str) -> Tuple[bool, str]:
    if not query or not query.strip():
        return False, "Query cannot be empty"
    if len(query) > 150:
        return False, "Query too long (maximum 150 characters)"
    return True, "Valid"


def validate_calculator_expression(expression: str) -> Tuple[bool, str]:
    """
    Validate calculator input before safe evaluation.

    Allows digits, basic operators, parentheses, and named functions.
    """
    if not expression or not expression.strip():
        return False, "Expression cannot be empty"

    # Strip common prefixes like "calculate" or "="
    cleaned = re.sub(r"^(calculate|compute|eval(uate)?)\s*", "", expression.strip(), flags=re.I)
    cleaned = cleaned.strip("= ")

    if not cleaned:
        return False, "No mathematical expression found"

    # Allow only safe characters: digits, operators, parens, dots, spaces, func names
    allowed = re.compile(r"^[\d\s+\-*/().^a-zA-Z,]+$")
    if not allowed.match(cleaned):
        return False, "Expression contains invalid characters"

    return True, cleaned


VALIDATORS = {
    "wikipedia": validate_wikipedia_query,
    "arxiv": validate_arxiv_query,
    "web_search": validate_web_search_query,
    "calculator": validate_calculator_expression,
}
