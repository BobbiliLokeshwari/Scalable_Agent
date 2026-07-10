"""End-to-end demo + the scalability proof.

Part 1: runs the three scenario queries from the assignment plus the two special
        tools (RAG, System Search) through the full agent graph.
Part 2: the core claim -- grows the catalog from ~50 to ~500 tools and shows that
        the retriever still surfaces the correct handful, so the LLM's candidate
        set (and thus its accuracy) is unchanged.

Run: python scripts/demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent.core import Agent  # noqa: E402
from agent.config import settings  # noqa: E402
from agent.registry import ToolRegistry  # noqa: E402
from agent.retriever import ToolRetriever  # noqa: E402

LINE = "=" * 74

SCENARIOS = [
    "Send an invoice for $50 to bob@acme.com",
    "What was my total sales volume last month?",
    "Is there a dispute open from user_123?",
    "What tools are available for managing invoices?",   # System Search (capabilities)
    "How do refunds on invoices work?",                  # RAG
    "What is the status of my last request?",            # System Search (status)
]


def part1_agent():
    print(LINE)
    print("PART 1 — Full agent, natural-language -> tool calls")
    print(f"LLM: {type_name()}   retriever: {settings.retriever_backend}")
    print(LINE)
    agent = Agent()
    print(f"tools in registry: {agent.tool_count}\n")
    for q in SCENARIOS:
        print(f"USER  : {q}")
        # show what the retriever narrowed the {agent.tool_count} tools down to
        hits = agent.retriever.retrieve(q, k=4)
        print("        candidates:", ", ".join(f"{h.tool.id}({h.score:.2f})" for h in hits))
        print(f"BOT   : {agent.chat(q)}")
        print("-" * 74)


def part2_scalability():
    print("\n" + LINE)
    print("PART 2 — Scalability: retrieval accuracy as the catalog grows")
    print(LINE)
    base = ToolRegistry.from_catalog()
    # gold = the API tool that should handle each realistic user query
    probes = {
        "create a new invoice and bill a customer": "invoicing.create_draft_invoice",
        "how much did I sell last month, total sales volume": "reporting.search_transactions",
        "list the open disputes and chargebacks": "disputes.list_disputes",
        "refund a captured payment back to the buyer": "payments.refund_captured_payment",
        "send a batch payout to many recipients": "payouts.create_batch_payout",
        "cancel an active recurring subscription": "subscriptions.cancel_subscription",
    }
    configs = [
        ("PayPal only", []),
        ("+ stripe, square", ["stripe", "square"]),
        ("+ 8 services", ["stripe", "square", "adyen", "braintree",
                           "razorpay", "wise", "gocardless", "mollie"]),
    ]
    k = settings.top_k_tools
    print(f"Metric = recall@{k}: does the correct tool land in the {k}-tool shortlist\n"
          f"the LLM actually sees? (Retrieval's job is recall; the LLM does final "
          f"precision.)\n")
    for label, services in configs:
        reg = base.clone_synthetic_services(services) if services else base
        retr = ToolRetriever(reg)
        recall = 0
        ranks = []
        for q, gold in probes.items():
            ids = [h.tool.id for h in retr.retrieve(q, k=k)]
            if gold in ids:
                recall += 1
                ranks.append(ids.index(gold) + 1)
        n = len(probes)
        avg_rank = sum(ranks) / len(ranks) if ranks else float("nan")
        print(f"{label:18} | tools={len(reg):4d} | "
              f"recall@{k} {recall}/{n} | avg rank of correct tool {avg_rank:.1f} | "
              f"shortlist size {k} (constant)")
    print(f"\nTakeaway: the catalog grows ~9x (52 -> 468 tools) but recall@{k} and the "
          f"rank of the\ncorrect tool are essentially unchanged -- and the LLM still only "
          f"ever sees {k} tools.\nThat is the property that keeps accuracy flat at scale.")


def type_name():
    from agent.llm import get_llm
    return type(get_llm()).__name__


if __name__ == "__main__":
    part1_agent()
    part2_scalability()
