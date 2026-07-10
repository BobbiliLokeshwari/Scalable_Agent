"""ToolRegistry: the single source of truth for every tool the agent can use.

Two responsibilities:
  1. Load tool specs (from the bundled catalog and/or a real Postman collection).
  2. Expose them for retrieval, for the executor, and for the System Search tool.

The registry is intentionally the *only* place that knows the full tool set. The
LLM never receives this whole list -- that is exactly the failure mode the task
describes. Everything downstream works with small retrieved subsets.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .config import CATALOG_PATH
from .postman import parse_collection


@dataclass
class Tool:
    id: str
    name: str
    domain: str
    service: str
    method: str
    path: str
    summary: str
    description: str
    parameters: list[dict] = field(default_factory=list)
    returns: str = ""
    tags: list[str] = field(default_factory=list)

    def searchable_text(self) -> str:
        """The text that gets embedded/indexed for semantic retrieval."""
        param_names = " ".join(p.get("name", "") for p in self.parameters)
        return " ".join([
            self.name.replace("_", " "),
            self.summary,
            self.description,
            self.domain,
            " ".join(self.tags),
            param_names,
        ])

    def signature(self) -> dict:
        """Compact schema handed to the LLM once this tool is a candidate."""
        return {
            "id": self.id,
            "summary": self.summary,
            "method": self.method,
            "path": self.path,
            "parameters": [
                {"name": p["name"], "required": p.get("required", False),
                 "type": p.get("type", "string"),
                 "in": p.get("in", "body"),
                 "description": p.get("description", "")}
                for p in self.parameters
            ],
        }


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        if tools:
            for t in tools:
                self._tools[t.id] = t

    # ---- loading -------------------------------------------------------
    @classmethod
    def from_catalog(cls, path: str | Path = CATALOG_PATH) -> "ToolRegistry":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        reg = cls()
        for spec in data.get("tools", []):
            reg.add(Tool(**spec))
        return reg

    def add_postman_collection(self, path: str | Path, service: str | None = None) -> int:
        specs = parse_collection(path, service=service)
        for spec in specs:
            self.add(Tool(**spec))
        return len(specs)

    def add(self, tool: Tool) -> None:
        self._tools[tool.id] = tool

    def clone_synthetic_services(self, services: list[str]) -> "ToolRegistry":
        """Scalability demo helper: replicate the PayPal tool surface under other
        service names (stripe, square, ...) to simulate hundreds of tools without
        hand-authoring them. Returns a NEW registry (originals preserved)."""
        reg = ToolRegistry(self.all())
        for svc in services:
            for t in self.all():
                reg.add(Tool(
                    id=f"{svc}.{t.domain}.{t.name}",
                    name=t.name, domain=f"{svc}_{t.domain}", service=svc,
                    method=t.method, path=t.path, summary=f"[{svc}] {t.summary}",
                    description=f"({svc}) {t.description}", parameters=t.parameters,
                    returns=t.returns, tags=t.tags + [svc],
                ))
        return reg

    # ---- access --------------------------------------------------------
    def all(self) -> list[Tool]:
        return list(self._tools.values())

    def get(self, tool_id: str) -> Tool | None:
        return self._tools.get(tool_id)

    def domains(self) -> list[str]:
        return sorted({t.domain for t in self._tools.values()})

    def by_domain(self, domain: str) -> list[Tool]:
        return [t for t in self._tools.values() if t.domain == domain]

    def __len__(self) -> int:
        return len(self._tools)
