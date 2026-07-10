"""System Search tool.

Registered as a normal tool (id `system.system_search`). It answers questions
about the system ITSELF rather than about PayPal data:

  * "What tools are available for managing invoices?"  -> searches the registry
    (via the same semantic retriever) and lists matching capabilities.
  * "What's the status of my last request?"            -> reads the run log.

This is the introspection capability the assignment asks for, and it is what
makes a thousand-tool system usable: users (and the agent) can *discover*
capabilities instead of needing to know them up front.
"""
from __future__ import annotations

import re

from ..observability import RunLog
from ..registry import ToolRegistry
from ..retriever import ToolRetriever

_STATUS_PAT = re.compile(r"\b(status|last request|previous|history|what did|recent|log)\b", re.I)


def _is_greeting(query: str) -> bool:
    """Detect if the query is primarily a greeting or pleasantry."""
    return bool(re.search(
        r"\b(hi|hello|hey|greetings|good morning|good afternoon|good evening|howdy|"
        r"thanks|thank you|goodbye|bye|farewell|what'?s up|sup)\b",
        query, re.I
    ))


class SystemSearchTool:
    id = "system.system_search"

    def __init__(self, registry: ToolRegistry, retriever: ToolRetriever, run_log: RunLog):
        self.registry = registry
        self.retriever = retriever
        self.run_log = run_log

    def search(self, query: str, k: int = 5) -> dict:
        # Detect greetings and provide a friendly response
        if _is_greeting(query):
            return self._greeting(query)
        if _STATUS_PAT.search(query):
            return self._status()
        return self._capabilities(query, k)

    def _capabilities(self, query: str, k: int) -> dict:
        hits = self.retriever.retrieve(query, k=k, hierarchical=False)
        return {
            "kind": "capabilities",
            "total_tools_in_system": len(self.registry),
            "matches": [
                {"id": h.tool.id, "summary": h.tool.summary, "domain": h.tool.domain,
                 "relevance": h.score}
                for h in hits
            ],
        }

    def _greeting(self, query: str) -> dict:
        """Provide a friendly greeting response with system info."""
        return {
            "kind": "greeting",
            "message": f"Hello! I'm the PayPal Operations Agent. I have access to {len(self.registry)} tools across 9 domains to help you with invoicing, payments, disputes, subscriptions, payouts, and more. What can I help you with today?",
            "available_domains": self.registry.domains(),
        }

    def _status(self) -> dict:
        last = self.run_log.last_execution()
        return {
            "kind": "status",
            "actions_taken": len(self.run_log.executions()),
            "last_action": None if not last else {
                "tool_id": last.detail.get("tool_id"),
                "arguments": last.detail.get("arguments"),
                "result": last.detail.get("result"),
                "ok": last.detail.get("ok", True),
            },
            "activity_log": self.run_log.summary(),
        }
