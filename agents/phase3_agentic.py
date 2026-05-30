"""
Phase 3: Full Agentic System — production-ready LangGraph orchestration.

Router → Planner → Executor → Synthesizer with memory, retries, and fallbacks.
"""

from typing import Any, Dict, List, Literal, Optional, TypedDict, Annotated

import operator

from langgraph.graph import END, StateGraph

import config
from memory.state_manager import get_state_manager
from orchestration.executor import execute_calculation, execute_plan
from orchestration.planner import create_plan
from orchestration.router import route_intent, should_skip_planner
from orchestration.synthesizer import synthesize_answer, synthesize_conversation
from utils.logger import logger


class AgentState(TypedDict):
    """LangGraph state passed between orchestration nodes."""

    query: str
    intent: str
    confidence: float
    suggested_tools: List[str]
    plan_steps: List[str]
    step_results: List[Dict[str, Any]]
    answer: str
    sources: List[str]
    cached: bool
    partial: bool
    error: Optional[str]
    execution_path: Annotated[List[str], operator.add]


def router_node(state: AgentState) -> AgentState:
    """Classify intent and determine routing path."""
    result = route_intent(state["query"])
    path = ["router"]
    return {
        **state,
        "intent": result["intent"],
        "confidence": result.get("confidence", 0.0),
        "suggested_tools": result.get("suggested_tools", []),
        "execution_path": path,
    }


def planner_node(state: AgentState) -> AgentState:
    """Decompose research query into steps."""
    plan = create_plan(state["query"], state.get("suggested_tools", []))
    return {
        **state,
        "plan_steps": plan["steps"],
        "execution_path": ["planner"],
    }


def executor_node(state: AgentState) -> AgentState:
    """Execute tools with retry, validation, and memory check."""
    intent = state.get("intent", "research")

    if intent == "calculation":
        result = execute_calculation(state["query"])
        step_results = [{
            "tool": "calculator",
            "result": result,
            "success": result.get("success", False),
        }]
        if result.get("success"):
            answer = f"**Result:** `{result['expression']}` = **{result['result']}**"
            return {
                **state,
                "step_results": step_results,
                "answer": answer,
                "sources": ["calculator"],
                "execution_path": ["executor"],
            }
        return {
            **state,
            "step_results": step_results,
            "error": result.get("error"),
            "execution_path": ["executor"],
        }

    exec_result = execute_plan(
        state.get("plan_steps", []),
        state["query"],
        use_retry=True,
        validate=True,
        check_memory=True,
    )

    if exec_result.get("cached"):
        return {
            **state,
            "answer": exec_result["answer"],
            "cached": True,
            "sources": exec_result.get("sources", []),
            "execution_path": ["executor (cache hit)"],
        }

    return {
        **state,
        "step_results": exec_result.get("step_results", []),
        "cached": False,
        "execution_path": ["executor"],
    }


def synthesizer_node(state: AgentState) -> AgentState:
    """Combine results into final cited answer."""
    if state.get("answer") and state.get("cached"):
        return {**state, "execution_path": ["synthesizer (cached)"]}

    if state.get("intent") == "conversation":
        answer = synthesize_conversation(state["query"])
        return {
            **state,
            "answer": answer,
            "sources": [],
            "execution_path": ["synthesizer"],
        }

    if state.get("intent") == "calculation" and state.get("answer"):
        return {**state, "execution_path": ["synthesizer"]}

    result = synthesize_answer(
        state["query"],
        step_results=state.get("step_results", []),
        cached_answer=state.get("answer") if state.get("cached") else None,
    )

    return {
        **state,
        "answer": result["answer"],
        "sources": result.get("sources", []),
        "partial": result.get("partial", False),
        "cached": result.get("cached", False),
        "execution_path": ["synthesizer"],
    }


def route_after_router(state: AgentState) -> Literal["planner", "executor", "synthesizer"]:
    """Conditional edge: skip planner for simple math/chat."""
    intent = state.get("intent", "research")
    if intent == "conversation":
        return "synthesizer"
    if should_skip_planner(intent):
        return "executor"
    return "planner"


def route_after_executor(state: AgentState) -> Literal["synthesizer", "end"]:
    """Skip synthesizer if we already have a cached answer."""
    if state.get("cached") and state.get("answer"):
        return "end"
    return "synthesizer"


def build_agent_graph():
    """Construct the Phase 3 LangGraph StateGraph."""
    graph = StateGraph(AgentState)

    graph.add_node("router", router_node)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("synthesizer", synthesizer_node)

    graph.set_entry_point("router")

    graph.add_conditional_edges(
        "router",
        route_after_router,
        {
            "planner": "planner",
            "executor": "executor",
            "synthesizer": "synthesizer",
        },
    )
    graph.add_edge("planner", "executor")
    graph.add_conditional_edges(
        "executor",
        route_after_executor,
        {
            "synthesizer": "synthesizer",
            "end": END,
        },
    )
    graph.add_edge("synthesizer", END)

    return graph.compile()


# Compiled graph singleton
_compiled_graph = None


def get_agent_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_agent_graph()
    return _compiled_graph


class Phase3AgenticSystem:
    """
    Full agentic research assistant with LangGraph orchestration.

    Features: routing, planning, retry/fallback execution, memory cache,
    synthesis with citations, and full observability.
    """

    def __init__(self):
        self.state = get_state_manager()
        self.graph = get_agent_graph()

    def chat(self, user_message: str) -> Dict[str, Any]:
        self.state.add_message("user", user_message)

        initial_state: AgentState = {
            "query": user_message,
            "intent": "",
            "confidence": 0.0,
            "suggested_tools": [],
            "plan_steps": [],
            "step_results": [],
            "answer": "",
            "sources": [],
            "cached": False,
            "partial": False,
            "error": None,
            "execution_path": [],
        }

        logger.info("phase3", f"Starting agentic pipeline for: {user_message[:60]}")

        try:
            final_state = self.graph.invoke(initial_state)
            answer = final_state.get("answer", "No answer generated.")
            self.state.add_message("assistant", answer)

            return {
                "answer": answer,
                "intent": final_state.get("intent"),
                "confidence": final_state.get("confidence"),
                "plan_steps": final_state.get("plan_steps", []),
                "step_results": final_state.get("step_results", []),
                "sources": final_state.get("sources", []),
                "cached": final_state.get("cached", False),
                "partial": final_state.get("partial", False),
                "execution_path": final_state.get("execution_path", []),
                "current_node": self.state.task_status.current_node,
                "phase": 3,
                "success": True,
            }

        except Exception as e:
            logger.error("phase3", f"Pipeline error: {e}")
            error_answer = (
                f"I encountered an error but attempted recovery.\n\n"
                f"Error: {e}\n\n"
                f"Check the observability panel for details."
            )
            return {
                "answer": error_answer,
                "error": str(e),
                "phase": 3,
                "success": False,
            }

    @staticmethod
    def get_mermaid_graph() -> str:
        """Return Mermaid diagram for UI visualization."""
        return """```mermaid
graph TD
    START([User Query]) --> router[Router<br/>gpt-3.5-turbo]
    router -->|research| planner[Planner<br/>Task Decomposition]
    router -->|calculation| executor[Executor<br/>Tools + Retry]
    router -->|conversation| synthesizer[Synthesizer<br/>Final Answer]
    planner --> executor
    executor -->|cache hit| END_NODE([Response])
    executor -->|needs synthesis| synthesizer
    synthesizer --> END_NODE

    subgraph Memory
        VS[(Vector Store<br/>FAISS)]
    end
    executor -.->|check cache| VS
    synthesizer -.->|store result| VS

    style router fill:#e1f5fe
    style planner fill:#fff3e0
    style executor fill:#e8f5e9
    style synthesizer fill:#f3e5f5
```"""
