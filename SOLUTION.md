# Designing a Scalable Agentic System for 100s–1000s of Tools

**Solution document — Datazoic AI Engineer assignment**

---

## 1. The problem, stated precisely

An LLM agent picks tools by reading their descriptions **in its context window**.
As you attach more tools, three things degrade at once:

1. **Selection accuracy falls.** With 500 tool schemas in context the model must
   discriminate between many near-duplicates ("get_invoice" vs "list_invoices" vs
   "search_invoices"). Attention spreads thin; it picks plausible-but-wrong tools.
2. **Parameter hallucination rises.** More surface area → more chances to invent a
   field that doesn't exist or misplace a value.
3. **Cost and latency explode.** 500 JSON schemas can be 50k–150k tokens of prompt
   *on every turn*, before the user's question is even considered.

The naïve architecture — *bind all tools to one LLM* — fails on all three. The
design below removes the tool count from the LLM's context entirely.

> **Core idea:** the number of tools the system *has* and the number of tools the
> LLM *sees per turn* must be decoupled. The registry can hold thousands; the LLM
> should never see more than ~8. Everything else follows from this.

---

## 2. Architecture at a glance

```
                          ┌─────────────────────────────────────────────┐
   user chat  ─────────▶  │                 AGENT GRAPH (LangGraph)       │
                          │                                               │
                          │   plan ─▶ retrieve ─▶ choose ─▶ execute       │
                          │              ▲           │          │         │
                          │              │           │  (retry) │         │
                          │              └───────────┴──────────┘         │
                          │                          │                    │
                          │                   more steps? ── yes ─┐       │
                          │                          │ no         │       │
                          │                       finalize ◀──────┘       │
                          └───────┬──────────────┬───────────────┬────────┘
                                  │              │               │
                       ┌──────────▼───┐  ┌───────▼───────┐  ┌────▼─────────┐
                       │ Tool Registry│  │ Tool Retriever│  │  Executor    │
                       │  (all N tools│  │  vector index │  │  dispatch    │
                       │   + schemas) │  │  top-k funnel │  │              │
                       └──────────────┘  └───────────────┘  └──┬────┬──────┘
                                                               │    │
                               ┌───────────────────────────────┘    │
                               ▼                                     ▼
               native tools: RAG · System Search        mocked PayPal REST APIs
```

The LLM appears at exactly two points — **plan** and **choose/finalize** — and at
`choose` it is handed only the retrieved shortlist. It never receives the registry.

Code map: `graph.py` (the state machine), `registry.py` (all tools),
`retriever.py` (the funnel), `llm.py` (provider + stub), `tools/` (RAG, System
Search), `mock_paypal.py` (execution).

---

## 3. The pointers from the brief

### 3.1 Tool Selection & Routing — *the crux*

**Dynamic tool retrieval (tool RAG).** Every tool is indexed once by its name,
summary, description, tags and parameter names (`Tool.searchable_text()`). Per
user step, we embed the request and retrieve the **top-k (default 8)** tools by
cosine similarity. The LLM chooses from those 8, not from 500.

**Two-stage hierarchical funnel** (`retriever.py`):

1. **Domain routing** — tools are grouped by domain (invoicing, disputes,
   payouts, …). We first score the request against per-domain aggregate documents
   and keep the top-3 domains. This shrinks the candidate pool *before* per-tool
   ranking, which is what keeps retrieval sublinear as N → thousands.
2. **Tool ranking** — rank individual tools within those domains, plus a small
   "global best" safety net so a strong single hit outside the top domains is
   never lost (guards against a domain-routing mistake).

**Why this is the right layer to solve it.** The LLM is excellent at picking the
right tool from a *small, relevant* set and terrible at it from a large one.
Retrieval is excellent at cheaply reducing a large set to a small relevant one.
We give each component the job it is good at.

**Measured result** (`scripts/demo.py`, reproducible offline):

| Catalog                | Tools | recall@8 | avg rank of correct tool | shortlist to LLM |
|------------------------|------:|:--------:|:------------------------:|:----------------:|
| PayPal only            |    52 |   6/6    |           1.2            |     8 (const)    |
| + stripe, square       |   156 |   6/6    |           1.3            |     8 (const)    |
| + 8 payment services   |   468 |   6/6    |           1.3            |     8 (const)    |

The catalog grows **9×** but the correct tool stays in the shortlist at ~rank 1,
and the LLM's context is **constant**. That is the property that keeps accuracy
flat at scale.

**Retrieval backend is pluggable** (`EmbeddingBackend`):
- **TF-IDF + cosine** (default) — no model download, deterministic, runs offline
  and behind a corporate TLS proxy. For short, keyword-rich API descriptions this
  is a strong, honest baseline.
- **Dense embeddings** (sentence-transformers, or a hosted embedding API) — one
  env var (`RETRIEVER_BACKEND=dense`), no other change. Better paraphrase
  matching ("money back" → refund). In production I'd use a dense model behind a
  real vector DB (see §3.4).

### 3.2 Agent Structure

A **planner → retriever → executor** loop, expressed as a LangGraph state machine:

- **Planner** decomposes a request into the minimum ordered steps. Most requests
  are one step; "create *and send* an invoice" is two. Each step gets its **own**
  retrieval, so a multi-tool sequence never needs all tools in context at once.
- **Retriever** produces the per-step shortlist (§3.1).
- **Executor** dispatches the chosen tool: native tools (RAG, System Search) go to
  Python handlers; everything else goes to the (mock) PayPal client. It harvests
  ids from results into shared `context` so step 2 can consume step 1's output.

Why a graph and not a single ReAct agent: the retry loop, the per-step advance and
the conditional finalize are **explicit, inspectable edges** rather than behaviour
buried in an agent's scratchpad. At 500 tools, debuggability is a feature.

### 3.3 State Management

- **Within a request:** `AgentState` (a typed dict) flows through every node.
  `context` carries values learned mid-run (ids, statuses) so later steps stay
  coherent; `transcript` records every step for the final answer.
- **Across turns:** conversational `history` is passed to the planner, so
  "cancel it" resolves against the previously discussed subscription.
- **Production evolution:** swap the in-process state for a LangGraph checkpointer
  (Postgres/Redis) to get durable, resumable threads and human-in-the-loop pauses
  with no change to node logic.

### 3.4 Scalability

- **Constant LLM context** regardless of N — the whole point (§3.1).
- **Retrieval scales sublinearly.** TF-IDF/dense + ANN index (FAISS/pgvector/
  Qdrant) is milliseconds at 10⁴–10⁶ tools. Domain routing narrows the search
  space first.
- **Multi-service by construction.** The Postman parser (`postman.py`) ingests any
  collection from any service into the same schema; `clone_synthetic_services()`
  demonstrates 468 tools across 9 providers today. Namespacing by `service.domain`
  keeps ids unique and lets us shard the index per service.
- **Registry is the single source of truth**, decoupled from the model. Adding
  tools = re-indexing, not prompt surgery. Hot-reload via `retriever.reindex()`.
- **Cost:** ~8 schemas/turn instead of 500 is a ~50–100× prompt-token reduction,
  which is also the dominant latency and $ win.

### 3.5 Error Handling

- **Schema validation before/at execution** (`ToolValidationError`) mirrors a real
  HTTP 400 and catches the #1 failure mode: hallucinated / missing parameters.
- **Self-repair retry loop:** on a validation error the graph routes back to
  `choose` with a corrective hint ("fill missing params X") up to `MAX_RETRIES`,
  then records the failure and advances instead of crashing (test:
  `test_error_handling_retry_then_advance`).
- **Graceful degradation:** unexpected exceptions are caught, logged, and turned
  into an honest "step failed" in the answer — the agent never hard-crashes a
  chat turn.
- **Abstention:** if no shortlisted tool fits, the LLM returns `tool_id: null` and
  we say so rather than forcing a wrong call.
- **Retrieval safety net:** the global-best fallback (§3.1) prevents a single
  domain-routing miss from hiding the only correct tool.

---

## 4. The two required extra tools

Both are registered as **ordinary tools** (`core.py::_register_special_tools`), so
the *same* retriever surfaces them next to the API tools — no special-casing in
the router. That is the scalable way to add capabilities.

- **RAG Pipeline Tool** (`tools/rag_tool.py`, id `knowledge.rag_search`) — chunks a
  markdown knowledge base, retrieves relevant passages (same backend as tool
  retrieval), and grounds an answer. Fires on explanatory questions ("how do
  refunds on invoices work?").
- **System Search Tool** (`tools/system_search.py`, id `system.system_search`) —
  introspects the system itself: *capabilities* ("what tools are available for
  invoices?" → searches the registry) and *status* ("what's the status of my last
  request?" → reads the run log). This discovery capability is what makes a
  thousand-tool system usable by humans and by the agent.

---

## 5. Framework choice and trade-offs

I picked **LangGraph** for orchestration + a **pluggable retriever/vector index**
for tool selection + **Groq** for the LLM + **LangSmith** (optional) for tracing.
Reasoning:

| Option | Strengths | Why not the primary choice here |
|---|---|---|
| **LangGraph** ✅ | Explicit stateful graph; conditional edges model plan/retry/advance cleanly; checkpointers for durable state; native LangSmith tracing. | Chosen. Slight boilerplate vs a one-liner agent, worth it for control & debuggability. |
| LangChain (AgentExecutor) | Fast to prototype; huge tool ecosystem. | Control flow hidden in the executor; retries/branching harder to shape and inspect; the classic "bind all tools" pattern is exactly the anti-pattern we're avoiding. |
| LlamaIndex | Best-in-class RAG & retrieval primitives; **its `ObjectIndex`/tool-retriever is essentially the pattern I built.** | Great for the *retrieval* half; less natural as the top-level multi-step control plane. I'd happily use it *for the retriever* behind the same interface. |
| CrewAI | Ergonomic multi-agent role abstractions. | Opinionated role/agent model; the hard problem here is single-agent tool routing at scale, not agent-to-agent collaboration. Less control over the retrieval funnel. |
| DSPy | Optimizes prompts/pipelines from data; could tune the selector automatically. | Powerful but adds a compile/optimize loop and a training-signal requirement that's premature for a design prototype. A strong *later* optimization for the choose step. |
| From scratch | Zero deps, total control. | Re-implements graph state, tracing, checkpointing. Only worth it at extreme scale or hard constraints. |

**Why Groq:** OpenAI-compatible, very low latency on strong open models
(Llama 3.3 70B), cheap for a high-volume routing agent. The LLM sits behind
`BaseAgentLLM`, so switching to OpenAI/Anthropic/local is a one-class change.

**Observability:** LangGraph emits LangSmith traces automatically when
`LANGCHAIN_TRACING_V2=true`; independently we keep a local structured run log
(`observability.py`) that also powers the System Search "status" query. In
production I'd add tool-level success-rate and retrieval-recall dashboards.

---

## 6. Honest limitations & what I'd do next

- **Retrieval backend:** the shipped default is TF-IDF (offline-friendly for this
  environment). Production should use dense embeddings + a real vector DB; the
  interface already supports it.
- **Offline LLM:** development ran behind a TLS-inspecting proxy with no Groq key,
  so a deterministic `StubLLM` implements the same interface to exercise the full
  graph. Set `GROQ_API_KEY` to switch to real reasoning — nothing else changes.
- **Next steps:** (1) dense retrieval + FAISS/pgvector; (2) LangGraph Postgres
  checkpointer for durable threads; (3) DSPy to auto-optimize the `choose` prompt
  from logged successes; (4) per-tool auth/rate-limit policies at the executor;
  (5) evaluation harness measuring end-to-end task success, not just recall@k.

---

## 7. How to run

```bash
pip install -r requirements.txt
python scripts/demo.py        # scenarios + the scalability proof (offline)
python -m pytest -q           # 14 tests, no key/network needed
python app.py                 # interactive chat  (add GROQ_API_KEY for real LLM)
python app.py --scale stripe,square,adyen   # simulate a multi-service catalog
```

See `README.md` for details.
