"""
ResearchBot — Agentic AI Workshop Demo UI

Streamlit interface with phase selector, cost tracking, observability panel,
execution visualizer, and demo controls.
"""

import io
import json
from datetime import datetime

import pandas as pd
import streamlit as st

import config
from agents.phase1_simple import Phase1SimpleChatbot
from agents.phase2_tools import Phase2ToolsChatbot
from agents.phase3_agentic import Phase3AgenticSystem
from memory.state_manager import get_state_manager, reset_state_manager
from memory.vector_store import get_vector_store
from utils.cost_tracker import get_cost_tracker, reset_cost_tracker
from utils.logger import LogLevel, LEVEL_COLORS, logger

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ResearchBot Demo",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "phase" not in st.session_state:
    st.session_state.phase = 3
if "simulate_failure" not in st.session_state:
    st.session_state.simulate_failure = False
if "agents" not in st.session_state:
    st.session_state.agents = {
        1: Phase1SimpleChatbot(),
        2: Phase2ToolsChatbot(),
        3: Phase3AgenticSystem(),
    }


def reset_session():
    """Reset chat, cost tracker, and state for a fresh demo."""
    st.session_state.messages = []
    reset_cost_tracker()
    reset_state_manager()
    logger.clear()
    st.session_state.agents = {
        1: Phase1SimpleChatbot(),
        2: Phase2ToolsChatbot(),
        3: Phase3AgenticSystem(),
    }


def get_agent(phase: int):
    return st.session_state.agents.get(phase)


def render_log_entry(entry: dict):
    """Render a single log entry with color coding."""
    level = entry.get("level", "INFO")
    color = LEVEL_COLORS.get(LogLevel(level), "#888888")
    ts = entry.get("timestamp", "")[:19].replace("T", " ")
    component = entry.get("component", "")
    message = entry.get("message", "")
    st.markdown(
        f'<div style="font-size:0.8em; margin-bottom:4px; padding:4px 8px; '
        f'border-left:3px solid {color}; background:#f8f9fa;">'
        f'<span style="color:#666;">{ts}</span> '
        f'<strong style="color:{color};">[{level}]</strong> '
        f'<em>{component}</em>: {message}</div>',
        unsafe_allow_html=True,
    )


def render_execution_path(result: dict):
    """Show LangGraph node execution path."""
    path = result.get("execution_path", [])
    if not path:
        state = get_state_manager()
        node = state.task_status.current_node or "—"
        st.info(f"Current node: **{node}**")
        return

    nodes = ["router", "planner", "executor", "synthesizer"]
    cols = st.columns(len(nodes))
    for i, node in enumerate(nodes):
        active = any(node in p for p in path)
        style = "🟢" if active else "⚪"
        with cols[i]:
            st.markdown(f"{style} **{node.title()}**")


def export_session_data() -> str:
    """Combine logs and cost data into CSV."""
    cost_data = get_cost_tracker().export_summary()
    logs = logger.get_all()

    output = io.StringIO()
    output.write("=== COST BREAKDOWN ===\n")
    if cost_data:
        df_cost = pd.DataFrame(cost_data)
        df_cost.to_csv(output, index=False)
    else:
        output.write("No cost data recorded\n")

    output.write("\n=== OBSERVABILITY LOG ===\n")
    if logs:
        df_logs = pd.DataFrame(logs)
        df_logs.to_csv(output, index=False)
    else:
        output.write("No log entries\n")

    return output.getvalue()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🔬 ResearchBot")
    st.caption("Agentic AI Workshop Demo")

    st.divider()

    # Phase selector
    phase = st.radio(
        "Demo Phase",
        options=[1, 2, 3],
        format_func=lambda x: {
            1: "Phase 1 — Simple Chat",
            2: "Phase 2 — Tools (Brittle)",
            3: "Phase 3 — Agentic System",
        }[x],
        index=st.session_state.phase - 1,
        key="phase_selector",
    )
    st.session_state.phase = phase

    # Phase warnings
    phase_warnings = {
        1: ("⚠️ Watch token count increase!", "warning"),
        2: ("⚠️ No failure handling — errors likely!", "error"),
        3: ("✅ Production-ready with recovery", "success"),
    }
    msg, level = phase_warnings[phase]
    if level == "warning":
        st.warning(msg)
    elif level == "error":
        st.error(msg)
    else:
        st.success(msg)

    st.divider()

    # Cost tracker
    st.subheader("💰 Cost Tracker")
    tracker = get_cost_tracker()
    col1, col2 = st.columns(2)
    col1.metric("Session Cost", f"${tracker.total_cost:.4f}")
    col2.metric("LLM Calls", tracker.call_count)

    if tracker.is_near_threshold():
        st.warning(f"⚠️ Approaching ${config.COST_ALERT_THRESHOLD:.2f} threshold!")
    if tracker.total_cost >= config.COST_ALERT_THRESHOLD:
        st.error("🚨 Cost threshold exceeded!")

    # Cost breakdown (dataframe avoids altair/Python 3.14 chart incompatibility)
    breakdown = tracker.breakdown_by_component()
    if breakdown:
        st.dataframe(
            pd.DataFrame(
                {"Component": list(breakdown.keys()), "Cost ($)": list(breakdown.values())}
            ),
            hide_index=True,
            use_container_width=True,
        )

    st.divider()

    # Memory stats
    st.subheader("🧠 Memory")
    try:
        vs = get_vector_store()
        vs_stats = vs.stats()
        st.metric("Stored Results", vs_stats["size"])
        st.metric("Cache Hit Rate", f"{vs_stats['cache_hit_rate_pct']}%")
    except Exception as e:
        st.caption(f"Memory unavailable: {e}")

    st.divider()

    # Observability panel
    st.subheader("📋 Observability")
    recent_logs = logger.get_recent(10)
    log_container = st.container(height=300)
    with log_container:
        if recent_logs:
            for entry in reversed(recent_logs):
                render_log_entry(entry)
        else:
            st.caption("No log entries yet. Send a message to start.")

    st.divider()

    # Demo controls
    st.subheader("🎮 Demo Controls")

    simulate = st.toggle(
        "Simulate Failure",
        value=st.session_state.simulate_failure,
        help="Force arXiv API failure to compare Phase 2 vs 3 handling",
    )
    st.session_state.simulate_failure = simulate
    get_state_manager().simulate_failure = simulate

    if st.button("🔄 Reset Session", use_container_width=True):
        reset_session()
        st.rerun()

    # Demo scenario presets
    st.subheader("📝 Demo Scenarios")
    for name, query in config.DEMO_SCENARIOS.items():
        if st.button(name, key=f"scenario_{name}", use_container_width=True):
            st.session_state.pending_query = query
            st.rerun()

    # Export
    st.divider()
    export_data = export_session_data()
    st.download_button(
        "📥 Export Session Data",
        data=export_data,
        file_name=f"researchbot_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ---------------------------------------------------------------------------
# Main panel
# ---------------------------------------------------------------------------
st.title("Research Assistant Demo")
st.markdown(
    f"**Active Phase:** {phase} — "
    + {1: "Simple chatbot (context overload demo)", 2: "Tool calling (brittle)", 3: "Full agentic system"}[phase]
)

# Show graph button for Phase 3
if phase == 3:
    if st.button("📊 Show LangGraph Architecture"):
        st.markdown(Phase3AgenticSystem.get_mermaid_graph())

# Phase 1 token growth table
if phase == 1 and tracker.call_count > 1:
    st.subheader("📈 Context Growth (Phase 1 Anti-Pattern)")
    tokens = tracker.tokens_per_turn()
    chart_data = pd.DataFrame({
        "Turn": list(range(1, len(tokens) + 1)),
        "Tokens": tokens,
        "Cost ($)": tracker.cost_per_turn(),
    })
    st.dataframe(chart_data, hide_index=True, use_container_width=True)

# Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("metadata"):
            with st.expander("Details"):
                st.json(msg["metadata"])

# Handle pending scenario query
if "pending_query" in st.session_state:
    user_input = st.session_state.pop("pending_query")
else:
    user_input = st.chat_input("Ask a research question...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Processing..."):
            agent = get_agent(phase)
            result = agent.chat(user_input)

        answer = result.get("answer", "No response.")
        st.markdown(answer)

        metadata = {k: v for k, v in result.items() if k != "answer"}

        # Phase-specific visualizations
        if phase == 1:
            tokens = result.get("total_tokens", 0)
            latency = result.get("latency_ms", 0)
            c1, c2, c3 = st.columns(3)
            c1.metric("Prompt Tokens", result.get("prompt_tokens", 0))
            c2.metric("Latency", f"{latency:.0f}ms")
            c3.metric("Turn Cost", f"${result.get('cost_usd', 0):.4f}")
            if result.get("context_warning"):
                st.warning("⚠️ Context exceeding 1500 tokens — cost and latency rising!")

        elif phase == 2:
            if result.get("crashed"):
                st.error(f"💥 Crash: {result.get('error_type', 'Error')}")
            tool_calls = result.get("tool_calls", [])
            if tool_calls:
                st.code(json.dumps(tool_calls, indent=2), language="json")

        elif phase == 3:
            # Execution visualizer
            st.subheader("🔄 Execution Pipeline")
            render_execution_path(result)

            if result.get("plan_steps"):
                st.subheader("📋 Plan")
                for i, step in enumerate(result["plan_steps"], 1):
                    st.markdown(f"{i}. {step}")

            if result.get("cached"):
                st.success("💾 Cache hit — retrieved from vector memory (near-zero cost)")

            if result.get("partial"):
                st.warning("⚠️ Partial results — some tools failed but answer synthesized")

            if result.get("sources"):
                st.caption(f"Sources: {', '.join(result['sources'])}")

            c1, c2, c3 = st.columns(3)
            c1.metric("Intent", result.get("intent", "—"))
            c2.metric("Confidence", f"{result.get('confidence', 0):.0%}")
            c3.metric("Cached", "Yes" if result.get("cached") else "No")

        if metadata:
            with st.expander("Response metadata"):
                # Make step_results JSON-serializable
                safe_meta = json.loads(json.dumps(metadata, default=str))
                st.json(safe_meta)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "metadata": metadata,
    })
    st.rerun()

# Footer comparison table
with st.expander("📊 Architecture Comparison"):
    comparison = pd.DataFrame({
        "Aspect": ["Orchestration", "Memory", "Failure Handling", "Observability", "Cost per query"],
        "Phase 1": ["None", "Context only", "None", "Basic", "~$0.05"],
        "Phase 2": ["Function calling", "Context only", "None", "Basic errors", "$0.03–0.15"],
        "Phase 3": ["LangGraph", "Context + Vector + State", "Retry + Fallback", "Full tracing", "$0.01–0.02"],
    })
    st.table(comparison)
