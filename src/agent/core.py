"""Assembly: wire the registry, retriever, LLM, special tools and graph into one
`Agent` object. This is the single entry point the CLI and demo import."""
from __future__ import annotations

from pathlib import Path

from .config import settings
from .graph import AgentGraph
from .llm import BaseAgentLLM, get_llm
from .observability import RunLog
from .registry import Tool, ToolRegistry
from .retriever import ToolRetriever
from .tools.rag_tool import RAGTool
from .tools.system_search import SystemSearchTool


def _register_special_tools(registry: ToolRegistry) -> None:
    """The RAG and System Search tools are treated as ordinary tools so the
    retriever can surface them alongside the API tools (per the assignment)."""
    registry.add(Tool(
        id=RAGTool.id, name="rag_search", domain="knowledge", service="internal",
        method="POST", path="/internal/rag/search",
        summary="Answer questions from the product knowledge base / documentation",
        description="Retrieval-augmented search over product docs, guides and how-to "
                    "content. Use for 'how does X work', policy, or explanatory questions "
                    "that documentation -- not a live API call -- should answer.",
        parameters=[{"name": "query", "in": "body", "type": "string", "required": True,
                     "description": "The natural-language question to answer from docs"}],
        returns="Relevant documentation passages with sources",
        tags=["rag", "knowledge", "docs", "help", "how-to", "explain", "guide"],
    ))
    registry.add(Tool(
        id=SystemSearchTool.id, name="system_search", domain="system", service="internal",
        method="POST", path="/internal/system/search",
        summary="Search the system's own capabilities and request history",
        description="Introspect the agent itself: discover what tools/capabilities exist "
                    "('what can you do for invoices?') or report the status/result of the "
                    "user's last or previous requests.",
        parameters=[{"name": "query", "in": "body", "type": "string", "required": True,
                     "description": "What to look up about the system or past requests"}],
        returns="Matching capabilities or recent request status",
        tags=["system", "capabilities", "status", "history", "what tools", "meta", "self"],
    ))


class Agent:
    def __init__(self, llm: BaseAgentLLM | None = None,
                 extra_collections: list[str | Path] | None = None,
                 synthetic_services: list[str] | None = None):
        self.registry = ToolRegistry.from_catalog()

        # optionally ingest real Postman collections (any service)
        for coll in extra_collections or []:
            n = self.registry.add_postman_collection(coll)
            print(f"[agent] ingested {n} tools from {coll}")

        # optionally simulate hundreds of tools for the scalability demo
        if synthetic_services:
            self.registry = self.registry.clone_synthetic_services(synthetic_services)

        _register_special_tools(self.registry)

        self.run_log = RunLog()
        self.retriever = ToolRetriever(self.registry)
        self.rag = RAGTool()
        self.system = SystemSearchTool(self.registry, self.retriever, self.run_log)
        self.llm = llm or get_llm()
        self.graph = AgentGraph(self.llm, self.registry, self.retriever,
                                self.rag, self.system, self.run_log)
        self.history: list[dict] = []

    @property
    def tool_count(self) -> int:
        return len(self.registry)

    def chat(self, message: str) -> str:
        state = self.graph.run(message, history=self.history)
        answer = state.get("answer", "")
        self.history.append({"role": "user", "content": message})
        self.history.append({"role": "assistant", "content": answer})
        return answer

    def last_run(self):
        return self.run_log.records()
