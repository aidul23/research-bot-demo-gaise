# ResearchBot — Agentic AI Workshop Demo

A progressive, live-demo-ready research assistant that demonstrates architecture evolution from a simple chatbot to a production-grade agentic system.

## Quick Start

### 1. Install dependencies

```bash
cd research-bot
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

Optional: Enable [LangSmith](https://smith.langchain.com/) tracing by setting `LANGCHAIN_API_KEY` and `LANGCHAIN_TRACING_V2=true`.

### 3. Run the demo

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## Demo Guide

### Phase 1: Simple Chatbot (3 min)

**What to show:** Context overload failure mode.

1. Select **Phase 1** in the sidebar
2. Ask: *"Tell me about quantum computing"*
3. Ask 4–5 follow-up questions on the same topic
4. Point to the **token counter climbing** (500 → 3000+)
5. Show latency and cost per turn increasing

**Talking point:** *"Every turn resends the entire history. This doesn't scale."*

### Phase 2: Tools Added (3 min)

**What to show:** Brittle tool calling without recovery.

1. Select **Phase 2**
2. Ask: *"Search arXiv for machine learning papers"*
3. Toggle **Simulate Failure** in the sidebar
4. Ask: *"Find recent papers on reinforcement learning"*
5. Show the system **crash** with no retry or fallback

**Talking point:** *"Tools alone aren't enough — you need validation, retries, and fallbacks."*

### Phase 3: Full Agentic System (7 min)

**What to show:** Production-ready orchestration.

1. Select **Phase 3**
2. Click **Show LangGraph Architecture** to display the pipeline
3. Ask: *"Compare gradient descent and Adam optimizer"*
4. Watch the execution visualizer: Router → Planner → Executor → Synthesizer
5. Ask the **same question again** — show cache hit from vector memory
6. Toggle **Simulate Failure** — show retry → web search fallback → partial answer

**Talking point:** *"Router decides, planner decomposes, executor retries on failure, synthesizer cites sources. Second query: near-zero cost from memory."*

---

## Architecture

### Phase 3 LangGraph Pipeline

```
User Query
    │
    ▼
┌─────────┐     research      ┌─────────┐
│ Router  │ ─────────────────►│ Planner │
│ (fast)  │                     └────┬────┘
└────┬────┘                          │
     │ calculation                   ▼
     │ conversation            ┌───────────┐
     └────────────────────────►│ Executor  │◄── Vector Store (cache check)
                               │ + retry   │
                               └─────┬─────┘
                                     │
                                     ▼
                               ┌─────────────┐
                               │ Synthesizer │
                               └──────┬──────┘
                                      ▼
                                   Response
```

### Memory Boundaries

| Layer | Component | Purpose |
|-------|-----------|---------|
| Short-term | StateManager (last 10 msgs) | Conversation context without bloat |
| Long-term | FAISS Vector Store | Cached research results |
| Session | CostTracker + Logger | Observability and spend control |

---

## Customization

### Adding a New Tool

1. Create `tools/my_tool.py` with a `search_*()` function and `*_tool_schema()`
2. Register in `orchestration/executor.py` → `TOOL_REGISTRY`
3. Add validator in `utils/validators.py`
4. Update router prompt to suggest the new tool

### Modifying Orchestration

Edit nodes in `orchestration/` and update the graph in `agents/phase3_agentic.py`:

```python
graph.add_node("my_node", my_node_function)
graph.add_edge("executor", "my_node")
```

### Changing Models

Edit `.env` or `config.py`:

```python
DEFAULT_MODEL = "gpt-4o-mini"
ROUTER_MODEL = "gpt-3.5-turbo"  # Cheaper for classification
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `OPENAI_API_KEY not set` | Copy `.env.example` to `.env` and add your key |
| Wikipedia rate limit | Wait 60 seconds; limit is 10 req/min |
| arXiv timeout | Check internet; increase `ARXIV_TIMEOUT` in config.py |
| FAISS import error | Run `pip install faiss-cpu` (use `faiss-gpu` on CUDA systems) |
| Empty vector store on first run | Sample data is seeded automatically; first embedding call needs API key |
| Streamlit slow start | Pre-load vector store by running one Phase 3 query before demo |
| DuckDuckGo blocked | Web search may fail on restricted networks; Wikipedia/arXiv still work |

---

## Project Structure

```
research-bot/
├── app.py                   # Streamlit UI
├── config.py                # Configuration and pricing
├── agents/
│   ├── phase1_simple.py     # Context overload demo
│   ├── phase2_tools.py      # Brittle tools demo
│   └── phase3_agentic.py    # LangGraph agentic system
├── orchestration/
│   ├── router.py            # Intent classification
│   ├── planner.py           # Task decomposition
│   ├── executor.py          # Tool execution + recovery
│   └── synthesizer.py       # Answer synthesis
├── tools/                   # Wikipedia, arXiv, calculator, web search
├── memory/                  # FAISS vector store + state manager
├── utils/                   # Logger, cost tracker, validators
├── DEMO_SCRIPT.md           # Presenter talking points
└── sample_session_export.csv
```

---

## License

MIT — use freely for workshops and training.
