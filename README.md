# Scalable Tool-Selection Agent

A robust agentic system that stays accurate with **100s–1000s of tools** by never
putting all of them in the LLM's context. Instead of binding every tool to the
model, it **semantically retrieves a small shortlist (top-8) per turn** and lets
the LLM choose from that. The tool catalog can grow 10× while the LLM's context —
and its accuracy — stay constant.

Built for the Datazoic AI Engineer assignment. The concrete scenario is a **PayPal
API collection (52 tools across 9 domains)**, scalable to 500+ tools across many
services. Full design rationale and trade-offs are in **[SOLUTION.md](SOLUTION.md)**.

```
user chat ─▶ plan ─▶ retrieve(top-k) ─▶ choose ─▶ execute ─(retry)─▶ finalize
                          │
             Tool Registry (all N tools)  ·  RAG tool  ·  System Search tool
```

## Why it scales (the one-line version)

The number of tools the system **has** is decoupled from the number the LLM
**sees**. Registry: thousands. LLM per turn: ~8. Retrieval does recall; the LLM
does final precision.

## Graceful handling of general messages

The agent gracefully handles off-topic, greeting, and general messages:

- **Greetings** ("hi", "hello") → routed to universal fallback (RAG search)
- **Meta queries** ("What tools exist?") → routed to System Search
- **Documentation questions** ("How do refunds work?") → routed to RAG search
- **Off-topic messages** → automatically route to the most relevant fallback tool

This is achieved through two mechanisms:
1. **Retrieval fallback** — when semantic matching finds no strong candidates, the
   system automatically includes System Search and RAG tools as fallback options
2. **Choose fallback** — if the LLM can't decide among candidates, it automatically
   picks the best available tool, ensuring no query goes unhandled

## Quickstart

```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt

python scripts/demo.py     # runs the 3 scenarios + the scalability proof (offline)
python -m pytest -q        # 14 tests, no API key or network required
python app.py              # interactive chat
```

No `GROQ_API_KEY`? It runs a deterministic **StubLLM** so you can see the whole
architecture work offline. To use a real LLM:

```bash
cp .env.example .env       # add GROQ_API_KEY=...   (Groq, OpenAI-compatible)
python app.py
```



## Testing


```bash
python -m pytest -q            # 14 automated tests  (expected: 14 passed)
python -m pytest -q -v         # verbose: see each test name
python scripts/demo.py         # manual end-to-end: 3 scenarios + scalability benchmark
```

`tests/test_agent.py` covers:

- **catalog & parser** — the 52-tool catalog loads; the Postman parser flattens a
  real collection into tool specs
- **retrieval** — the correct tool lands in the top-8 shortlist (`recall@8`), and
  that still holds after the catalog is scaled ~9× (468 tools)
- **hierarchical routing** — a query routes to the right domain
- **execution** — mocked PayPal happy paths and missing-parameter validation
- **all 3 scenarios** — invoice / sales volume / dispute resolve to the right tool
- **special tools** — RAG and System Search (capabilities + status) fire correctly
- **error handling** — a bad tool choice retries, then fails gracefully without
  crashing the graph

## Try it

```
you> Send an invoice for $50 to bob@acme.com
you> What was my total sales volume last month?
you> Is there a dispute open from user_123?
you> What tools are available for managing invoices?   # System Search
you> How do refunds on invoices work?                  # RAG
you> What is the status of my last request?            # System Search
you> Hi!                                               # Graceful fallback (off-topic)
you> Hello there                                       # Graceful fallback (greeting)

# CLI helpers:
you> :tools refund a payment     # inspect what the retriever shortlists
you> :trace                      # toggle the internal plan/retrieve/choose trace
```

Simulate a large multi-service catalog:

```bash
python app.py --scale stripe,square,adyen,braintree   # ~260 tools
```

## Scalability proof (from `scripts/demo.py`)

| Catalog              | Tools | recall@8 | avg rank | shortlist to LLM |
|----------------------|------:|:--------:|:--------:|:----------------:|
| PayPal only          |    52 |   6/6    |   1.2    |    8 (constant)  |
| + stripe, square     |   156 |   6/6    |   1.3    |    8 (constant)  |
| + 8 services         |   468 |   6/6    |   1.3    |    8 (constant)  |

## Project layout

```
scalable-tool-agent/
├── SOLUTION.md              # design doc: architecture, trade-offs, all pointers
├── app.py                   # interactive chat CLI
├── data/
│   ├── paypal_tools.json    # 52-tool PayPal catalog (generated)
│   └── knowledge_base/      # markdown docs for the RAG tool
├── scripts/
│   ├── gen_catalog.py       # builds the PayPal tool catalog
│   └── demo.py              # scenarios + scalability benchmark
├── src/agent/
│   ├── config.py            # env-driven settings
│   ├── registry.py          # ToolRegistry — the single source of truth
│   ├── postman.py           # ingest ANY real Postman collection → tool specs
│   ├── retriever.py         # semantic tool retrieval (pluggable backend)  ← core
│   ├── llm.py               # Groq provider + deterministic StubLLM
│   ├── graph.py             # LangGraph plan→retrieve→choose→execute→finalize
│   ├── mock_paypal.py       # mocked PayPal REST responses + validation
│   ├── observability.py     # run log (also powers System Search "status")
│   ├── core.py              # assembles everything into `Agent`
│   └── tools/
│       ├── rag_tool.py      # RAG pipeline tool
│       └── system_search.py # System Search tool
└── tests/test_agent.py      # 14 offline tests
```

## Ingesting the real PayPal collection

The bundled catalog is modeled on PayPal's public REST APIs. To use the genuine
[PayPal Postman collection](https://github.com/paypal/postman-collections) instead:

```python
from agent.core import Agent
agent = Agent(extra_collections=["PayPal.postman_collection.json"])
```

`postman.py` flattens any Postman v2.1 collection (any service) into the same tool
schema — nothing else changes.

## Configuration (`.env`)

| Var | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | *(empty → StubLLM)* | Enables real LLM reasoning |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model id |
| `RETRIEVER_BACKEND` | `tfidf` | `tfidf` (offline) or `dense` (embeddings) |
| `TOP_K_TOOLS` | `8` | Tools the LLM sees per step |
| `TOP_K_DOMAINS` | `3` | Hierarchical domain pre-filter width |
| `MAX_RETRIES` | `2` | Self-repair retries per step |
| `LANGCHAIN_TRACING_V2` | *(off)* | Set `true` for LangSmith traces |
```
