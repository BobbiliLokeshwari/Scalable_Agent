"""Offline test suite -- runs with the StubLLM, no API key or network needed."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent.core import Agent  # noqa: E402
from agent.registry import ToolRegistry  # noqa: E402
from agent.retriever import ToolRetriever  # noqa: E402
from agent.mock_paypal import MockPayPalAPI, ToolValidationError  # noqa: E402
from agent.postman import parse_collection  # noqa: E402
from agent.llm import StubLLM  # noqa: E402


# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def registry():
    return ToolRegistry.from_catalog()


def test_catalog_loads(registry):
    assert len(registry) >= 50
    assert "invoicing" in registry.domains()
    assert registry.get("invoicing.send_invoice") is not None


def test_retriever_recall_at_k(registry):
    """The correct tool must appear in the shortlist for each scenario."""
    retr = ToolRetriever(registry)
    cases = {
        "create a new invoice for a customer": "invoicing.create_draft_invoice",
        "total sales volume last month": "reporting.search_transactions",
        "list open disputes": "disputes.list_disputes",
        "refund a captured payment": "payments.refund_captured_payment",
    }
    for query, gold in cases.items():
        ids = [h.tool.id for h in retr.retrieve(query, k=8)]
        assert gold in ids, f"{gold} missing from shortlist for {query!r}: {ids}"


def test_retrieval_scales(registry):
    """recall@8 must not collapse when the catalog grows ~9x."""
    big = registry.clone_synthetic_services(["stripe", "square", "adyen", "braintree",
                                             "razorpay", "wise", "gocardless", "mollie"])
    assert len(big) > 400
    retr = ToolRetriever(big)
    ids = [h.tool.id for h in retr.retrieve("total sales volume last month", k=8)]
    assert "reporting.search_transactions" in ids


def test_hierarchical_routing(registry):
    retr = ToolRetriever(registry)
    domains = retr.route_domains("refund a captured payment")
    assert "payments" in domains


# --------------------------------------------------------------------------- #
def test_mock_validation_error(registry):
    api = MockPayPalAPI()
    tool = registry.get("invoicing.send_invoice")  # requires invoice_id
    with pytest.raises(ToolValidationError):
        api.execute(tool, {})


def test_mock_happy_path(registry):
    api = MockPayPalAPI()
    tool = registry.get("invoicing.create_draft_invoice")
    res = api.execute(tool, {"recipient_email": "a@b.com", "currency_code": "USD", "amount": 50})
    assert res["status"] == "DRAFT"
    assert res["recipient"] == "a@b.com"


# --------------------------------------------------------------------------- #
def test_postman_parser(tmp_path):
    collection = {
        "info": {"name": "Demo Service"},
        "item": [{
            "name": "Invoices",
            "item": [{
                "name": "Create Invoice",
                "request": {
                    "method": "POST",
                    "url": {"raw": "{{baseUrl}}/v2/invoicing/invoices/{invoice_id}",
                            "variable": [{"key": "invoice_id", "description": "id"}]},
                    "body": {"mode": "raw", "raw": json.dumps({"amount": 5, "currency": "USD"})},
                },
            }],
        }],
    }
    f = tmp_path / "c.json"
    f.write_text(json.dumps(collection), encoding="utf-8")
    tools = parse_collection(f)
    assert len(tools) == 1
    t = tools[0]
    assert t["method"] == "POST"
    assert t["domain"] == "invoices"
    assert t["path"] == "/v2/invoicing/invoices/{invoice_id}"
    names = {p["name"] for p in t["parameters"]}
    assert {"invoice_id", "amount", "currency"} <= names


# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def agent():
    return Agent(llm=StubLLM())


def test_agent_invoice_scenario(agent):
    ans = agent.chat("Send an invoice for $50 to bob@acme.com")
    assert "create_draft_invoice" in ans and "bob@acme.com" in ans


def test_agent_sales_scenario(agent):
    ans = agent.chat("What was my total sales volume last month?")
    assert "search_transactions" in ans


def test_agent_dispute_scenario(agent):
    ans = agent.chat("Is there a dispute open from user_123?")
    assert "list_disputes" in ans


def test_agent_rag_tool(agent):
    ans = agent.chat("How do refunds on invoices work?")
    assert "rag_search" in ans


def test_agent_system_search_capabilities(agent):
    ans = agent.chat("What tools are available for managing invoices?")
    assert "system_search" in ans


def test_agent_system_search_status(agent):
    agent.chat("Is there a dispute open from user_123?")
    ans = agent.chat("What is the status of my last request?")
    assert "system_search" in ans


def test_error_handling_retry_then_advance():
    """A tool whose required params can't be filled should retry then fail
    gracefully without crashing the graph."""
    from agent.llm import BaseAgentLLM

    class AlwaysBadLLM(BaseAgentLLM):
        def plan(self, query, history):
            return [query]

        def choose(self, step, candidates, context):
            # deliberately choose a tool needing invoice_id, never provide it
            return {"tool_id": "invoicing.send_invoice", "arguments": {}, "reasoning": "bad"}

        def finalize(self, query, transcript):
            return json.dumps(transcript)

    agent = Agent(llm=AlwaysBadLLM())
    ans = agent.chat("send the invoice")
    assert "error" in ans.lower()
    # verify the run log recorded retries
    errors = [r for r in agent.run_log.records() if r.kind == "error"]
    assert len(errors) >= 2  # retried before giving up
