# ResearchBot — Live Demo Script

Step-by-step talking points for workshop presenters. Practice each phase at least 3 times before going live.

---

## Opening (2 min)

> "I'm going to show you three versions of the same AI research assistant.
> Watch how the architecture evolves to handle real-world problems —
> not through slides, but through a live system you can interact with."

**Setup check:**
- [ ] Streamlit running at localhost:8501
- [ ] Phase 3 selected, one warm-up query completed (vector store seeded)
- [ ] Sidebar cost tracker showing $0.00
- [ ] Backup slides ready if network fails

---

## Phase 1 Demo (3 min)

### Setup
1. Click **Reset Session** in sidebar
2. Select **Phase 1 — Simple Chat**
3. Point to warning: *"Watch token count increase!"*

### Script

**Turn 1:**
> "Let's ask about quantum computing."

Type: `Tell me about quantum computing`

Point to response metrics: ~500 prompt tokens, ~1s latency.

**Turns 2–5:** Ask follow-ups:
- `What are qubits?`
- `How does superposition work?`
- `What companies are building quantum computers?`
- `What problems can quantum computers solve?`
- `How does error correction work?`

**Highlight after turn 5:**
> "See the problem? Prompt tokens went from 500 to 3000+. Latency doubled. Cost per turn keeps rising. Every message resends the entire conversation. This is the context window trap — it doesn't scale."

Point to the **line chart** showing token growth.

---

## Phase 2 Demo (3 min)

### Setup
1. Click **Reset Session**
2. Select **Phase 2 — Tools (Brittle)**
3. Point to error warning: *"No failure handling!"*

### Script

**Success case first:**
> "Now we add tools — Wikipedia, arXiv, calculator, web search."

Type: `Search arXiv for machine learning papers`

Show tool call in expander. Works when APIs are healthy.

**Failure case:**
> "But what happens when an API fails? Real systems fail constantly."

1. Toggle **Simulate Failure** ON
2. Type: `Find recent papers on reinforcement learning`

**Highlight the crash:**
> "API failed. System crashed. No retry. No fallback. No partial answer. This is what brittle tool calling looks like in production."

Point to red error in observability panel.

---

## Phase 3 Demo (7 min)

### Setup
1. Click **Reset Session**
2. Select **Phase 3 — Agentic System**
3. Toggle **Simulate Failure** OFF initially

### Script

**Architecture overview:**
> "This is production-ready. Let me show you the graph."

Click **Show LangGraph Architecture**.

> "Router classifies intent cheaply with gpt-3.5-turbo. Planner decomposes complex queries. Executor runs tools with retry and validation. Synthesizer combines results with citations."

**Multi-step research:**
Type: `Compare gradient descent and Adam optimizer`

Watch execution pipeline light up: Router → Planner → Executor → Synthesizer.

> "The planner broke this into 4 steps. Executor ran Wikipedia and arXiv. Synthesizer combined with citations."

Point to plan steps and sources in response.

**Failure recovery:**
1. Toggle **Simulate Failure** ON
2. Type: `Find recent papers on reinforcement learning`

> "arXiv failed — watch the logs. Retry 1... Retry 2... Retry 3... Fallback to web search... Partial answer synthesized."

Point to WARNING entries in observability panel, then successful partial response.

**Cost optimization:**
1. Toggle **Simulate Failure** OFF
2. Click **Reset Session** (optional — or just ask again)
3. Type: `What is transformer architecture in AI?` (wait for full response)
4. Type the **same question again**

> "Second time: cache hit from vector memory. Near-zero cost. This is how you optimize production AI spend."

Point to cache hit rate in sidebar and green "Cache hit" banner.

**Export for analysis:**
Click **Export Session Data** — show CSV with cost breakdown and logs.

---

## Closing (2 min)

Show architecture comparison table in the app footer:

| | Phase 1 | Phase 2 | Phase 3 |
|---|---------|---------|---------|
| Orchestration | None | Function calling | LangGraph |
| Failure handling | None | None | Retry + Fallback |
| Cost per query | ~$0.05 | Variable | ~$0.01–0.02 |

> "Phase 1 taught us context doesn't scale. Phase 2 taught us tools need guardrails. Phase 3 is what you'd ship: orchestrated, observable, resilient, and cost-aware."

---

## Backup Scenarios

If live demo fails:

| Failure | Backup |
|---------|--------|
| OpenAI API down | Walk through code in `orchestration/` and show pre-exported CSV |
| Internet down | Phase 1 still works; show architecture diagram and sample export |
| Streamlit crash | `streamlit run app.py` — pre-seeded vector store loads from disk |
| Rate limited | Use demo scenario presets; explain rate limiting in `tools/` |

---

## Pre-Demo Checklist

- [ ] All tools work with real APIs
- [ ] Failure simulation triggers correctly
- [ ] Cost tracking displays accurate numbers
- [ ] Vector store persists between runs (`data/faiss_index`)
- [ ] UI loads in under 3 seconds
- [ ] LangGraph visualization renders
- [ ] Export generates valid CSV
- [ ] Practiced full script 3 times
- [ ] Backup API key ready
- [ ] Slides with architecture diagram as fallback
