"""
Structured observability logger for ResearchBot demo.

Captures node transitions, tool calls, LLM usage, and failures in JSON format.
Supports real-time Streamlit display and CSV export for post-demo analysis.
"""

import csv
import io
import json
import logging
import threading
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional


class LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


# Color mapping for Streamlit sidebar display
LEVEL_COLORS = {
    LogLevel.DEBUG: "#888888",
    LogLevel.INFO: "#1E90FF",
    LogLevel.WARNING: "#FFA500",
    LogLevel.ERROR: "#FF4444",
}


class DemoLogger:
    """
    Thread-safe structured logger that stores entries in memory for UI display.

    Each entry is a JSON-serializable dict with timestamp, level, event type,
    and component-specific metadata.
    """

    _instance: Optional["DemoLogger"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "DemoLogger":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._entries: List[Dict[str, Any]] = []
        self._max_entries = 500
        self._std_logger = logging.getLogger("research-bot")
        self._std_logger.setLevel(logging.DEBUG)
        if not self._std_logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
            self._std_logger.addHandler(handler)
        self._initialized = True

    def _log(
        self,
        level: LogLevel,
        event: str,
        component: str,
        message: str,
        **metadata: Any,
    ) -> Dict[str, Any]:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": level.value,
            "event": event,
            "component": component,
            "message": message,
            **metadata,
        }
        with self._lock:
            self._entries.append(entry)
            if len(self._entries) > self._max_entries:
                self._entries = self._entries[-self._max_entries :]

        log_fn = getattr(self._std_logger, level.value.lower())
        log_fn(f"[{component}] {event}: {message} | {json.dumps(metadata, default=str)}")
        return entry

    # ------------------------------------------------------------------
    # Convenience methods for common demo events
    # ------------------------------------------------------------------

    def debug(self, component: str, message: str, **metadata: Any) -> Dict[str, Any]:
        event_type = metadata.pop("event", "debug")
        return self._log(LogLevel.DEBUG, event_type, component, message, **metadata)

    def info(self, component: str, message: str, **metadata: Any) -> Dict[str, Any]:
        event_type = metadata.pop("event", "info")
        return self._log(LogLevel.INFO, event_type, component, message, **metadata)

    def warning(self, component: str, message: str, **metadata: Any) -> Dict[str, Any]:
        event_type = metadata.pop("event", "warning")
        return self._log(LogLevel.WARNING, event_type, component, message, **metadata)

    def error(self, component: str, message: str, **metadata: Any) -> Dict[str, Any]:
        event_type = metadata.pop("event", "error")
        return self._log(LogLevel.ERROR, event_type, component, message, **metadata)

    def node_transition(
        self, from_node: str, to_node: str, reason: str = ""
    ) -> Dict[str, Any]:
        """Log LangGraph node transitions (router → planner → executor)."""
        return self.info(
            "orchestration",
            f"Transition: {from_node} → {to_node}",
            event="node_transition",
            from_node=from_node,
            to_node=to_node,
            reason=reason,
        )

    def tool_call(
        self,
        tool_name: str,
        tool_input: Any,
        output: Any,
        latency_ms: float,
        success: bool = True,
        retry_attempt: int = 0,
    ) -> Dict[str, Any]:
        """Log tool invocation with input, output, and latency."""
        level = LogLevel.INFO if success else LogLevel.WARNING
        return self._log(
            level,
            "tool_call",
            tool_name,
            f"{'Success' if success else 'Failed'} in {latency_ms:.0f}ms",
            tool_input=str(tool_input)[:200],
            output=str(output)[:500],
            latency_ms=latency_ms,
            success=success,
            retry_attempt=retry_attempt,
        )

    def llm_call(
        self,
        model: str,
        component: str,
        prompt_tokens: int,
        completion_tokens: int,
        cost_usd: float,
        latency_ms: float,
    ) -> Dict[str, Any]:
        """Log LLM API call with token counts and cost."""
        return self.info(
            component,
            f"LLM call: {prompt_tokens}+{completion_tokens} tokens, ${cost_usd:.4f}",
            event="llm_call",
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cost_usd=cost_usd,
            latency_ms=latency_ms,
        )

    def failure(
        self,
        component: str,
        error_type: str,
        message: str,
        retry_attempts: int = 0,
        final_outcome: str = "failed",
    ) -> Dict[str, Any]:
        """Log failure with retry info and final outcome."""
        return self.error(
            component,
            message,
            event="failure",
            error_type=error_type,
            retry_attempts=retry_attempts,
            final_outcome=final_outcome,
        )

    def memory_hit(self, query: str, similarity: float, cost_saved: float) -> Dict[str, Any]:
        """Log vector store cache hit."""
        return self.info(
            "memory",
            f"Cache hit (similarity={similarity:.2f}, saved ${cost_saved:.4f})",
            event="memory_hit",
            query=query[:100],
            similarity=similarity,
            cost_saved=cost_saved,
        )

    # ------------------------------------------------------------------
    # Retrieval and export
    # ------------------------------------------------------------------

    def get_recent(self, n: int = 10) -> List[Dict[str, Any]]:
        """Return last N log entries for Streamlit sidebar."""
        with self._lock:
            return list(self._entries[-n:])

    def get_all(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def export_csv(self) -> str:
        """Export all log entries as CSV string for download."""
        entries = self.get_all()
        if not entries:
            return "timestamp,level,event,component,message\n"

        # Collect all unique keys across entries for columns
        all_keys: List[str] = []
        seen = set()
        for entry in entries:
            for key in entry:
                if key not in seen:
                    all_keys.append(key)
                    seen.add(key)

        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=all_keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(entries)
        return output.getvalue()


# Module-level singleton
logger = DemoLogger()
