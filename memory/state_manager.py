"""
Conversation state management for ResearchBot demo.

Tracks short-term context, task progress, tool usage, and failure logs
across a single demo session.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TaskStatus:
    """Current multi-step task progress."""

    stage: str = "idle"  # idle | routing | planning | executing | synthesizing | done
    completed_steps: List[str] = field(default_factory=list)
    pending_steps: List[str] = field(default_factory=list)
    current_step: str = ""
    current_node: str = ""


@dataclass
class StateManager:
    """
    In-memory session state for orchestration and UI display.

    Keeps last 10 messages to avoid context bloat (contrast with Phase 1).
    """

    conversation_history: List[Dict[str, str]] = field(default_factory=list)
    max_history: int = 10
    task_status: TaskStatus = field(default_factory=TaskStatus)
    tool_usage: Dict[str, int] = field(default_factory=dict)
    failed_operations: List[Dict[str, Any]] = field(default_factory=list)
    execution_trace: List[Dict[str, Any]] = field(default_factory=list)
    last_intent: str = ""
    last_plan: List[str] = field(default_factory=list)
    simulate_failure: bool = False

    def add_message(self, role: str, content: str) -> None:
        self.conversation_history.append({"role": role, "content": content})
        if len(self.conversation_history) > self.max_history:
            self.conversation_history = self.conversation_history[-self.max_history :]

    def get_messages(self) -> List[Dict[str, str]]:
        return list(self.conversation_history)

    def record_tool_use(self, tool_name: str) -> None:
        self.tool_usage[tool_name] = self.tool_usage.get(tool_name, 0) + 1

    def record_failure(self, component: str, error: str, context: Optional[Dict] = None) -> None:
        self.failed_operations.append({
            "component": component,
            "error": error,
            "context": context or {},
        })

    def set_stage(self, stage: str, node: str = "") -> None:
        self.task_status.stage = stage
        if node:
            self.task_status.current_node = node

    def set_plan(self, steps: List[str]) -> None:
        self.last_plan = steps
        self.task_status.pending_steps = list(steps)
        self.task_status.completed_steps = []

    def complete_step(self, step: str) -> None:
        if step in self.task_status.pending_steps:
            self.task_status.pending_steps.remove(step)
        self.task_status.completed_steps.append(step)
        self.task_status.current_step = step

    def add_trace(self, event: str, **data: Any) -> None:
        self.execution_trace.append({"event": event, **data})

    def reset(self) -> None:
        self.conversation_history.clear()
        self.task_status = TaskStatus()
        self.tool_usage.clear()
        self.failed_operations.clear()
        self.execution_trace.clear()
        self.last_intent = ""
        self.last_plan.clear()
        self.simulate_failure = False

    def stats(self) -> Dict[str, Any]:
        return {
            "message_count": len(self.conversation_history),
            "tool_usage": dict(self.tool_usage),
            "failure_count": len(self.failed_operations),
            "stage": self.task_status.stage,
            "current_node": self.task_status.current_node,
        }


_state_manager: Optional[StateManager] = None


def get_state_manager() -> StateManager:
    global _state_manager
    if _state_manager is None:
        _state_manager = StateManager()
    return _state_manager


def reset_state_manager() -> StateManager:
    global _state_manager
    _state_manager = StateManager()
    return _state_manager
