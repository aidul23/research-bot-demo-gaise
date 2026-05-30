"""
Token and cost tracking for ResearchBot demo sessions.

Tracks per-call costs, cumulative session spend, and breakdown by
orchestration component (routing, planning, execution, synthesis).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import config
from utils.logger import logger


@dataclass
class LLMCallRecord:
    """Single LLM API call record."""

    model: str
    component: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: float = 0.0


@dataclass
class CostTracker:
    """
    Session-level cost tracker with component breakdown.

    Used by all three phases; Phase 1 demonstrates rising per-turn cost,
    Phase 3 shows optimization via caching and cheaper routing model.
    """

    calls: List[LLMCallRecord] = field(default_factory=list)
    alert_threshold: float = config.COST_ALERT_THRESHOLD
    _alert_triggered: bool = False

    def record(
        self,
        model: str,
        component: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float = 0.0,
    ) -> float:
        """Record an LLM call and return its cost in USD."""
        cost = config.calculate_cost(model, prompt_tokens, completion_tokens)
        record = LLMCallRecord(
            model=model,
            component=component,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost,
            latency_ms=latency_ms,
        )
        self.calls.append(record)

        logger.llm_call(
            model=model,
            component=component,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost,
            latency_ms=latency_ms,
        )

        if self.total_cost >= self.alert_threshold and not self._alert_triggered:
            self._alert_triggered = True
            logger.warning(
                "cost_tracker",
                f"Cost alert: session spend ${self.total_cost:.4f} exceeds "
                f"threshold ${self.alert_threshold:.2f}",
                event="cost_alert",
                total_cost=self.total_cost,
                threshold=self.alert_threshold,
            )

        return cost

    @property
    def total_cost(self) -> float:
        return round(sum(c.cost_usd for c in self.calls), 6)

    @property
    def total_tokens(self) -> int:
        return sum(c.prompt_tokens + c.completion_tokens for c in self.calls)

    @property
    def call_count(self) -> int:
        return len(self.calls)

    def breakdown_by_component(self) -> Dict[str, float]:
        """Return cost breakdown keyed by orchestration component."""
        breakdown: Dict[str, float] = {}
        for call in self.calls:
            breakdown[call.component] = breakdown.get(call.component, 0.0) + call.cost_usd
        return {k: round(v, 6) for k, v in breakdown.items()}

    def breakdown_by_model(self) -> Dict[str, float]:
        breakdown: Dict[str, float] = {}
        for call in self.calls:
            breakdown[call.model] = breakdown.get(call.model, 0.0) + call.cost_usd
        return {k: round(v, 6) for k, v in breakdown.items()}

    def tokens_per_turn(self) -> List[int]:
        """Return token count per LLM call — useful for Phase 1 demo chart."""
        return [c.prompt_tokens + c.completion_tokens for c in self.calls]

    def cost_per_turn(self) -> List[float]:
        return [c.cost_usd for c in self.calls]

    def is_near_threshold(self, pct: float = 0.8) -> bool:
        """True when session cost exceeds pct of alert threshold."""
        return self.total_cost >= self.alert_threshold * pct

    def reset(self) -> None:
        self.calls.clear()
        self._alert_triggered = False

    def export_summary(self) -> List[Dict]:
        """Export call records as list of dicts for CSV."""
        return [
            {
                "model": c.model,
                "component": c.component,
                "prompt_tokens": c.prompt_tokens,
                "completion_tokens": c.completion_tokens,
                "total_tokens": c.prompt_tokens + c.completion_tokens,
                "cost_usd": c.cost_usd,
                "latency_ms": c.latency_ms,
            }
            for c in self.calls
        ]


# Session singleton — reset when user starts new demo session
_session_tracker: Optional[CostTracker] = None


def get_cost_tracker() -> CostTracker:
    global _session_tracker
    if _session_tracker is None:
        _session_tracker = CostTracker()
    return _session_tracker


def reset_cost_tracker() -> CostTracker:
    global _session_tracker
    _session_tracker = CostTracker()
    return _session_tracker
