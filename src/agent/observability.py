"""Lightweight run log + tracing.

Two purposes:
  1. Observability. Every step (plan, retrieve, choose, execute) is recorded. If
     LangSmith is configured (LANGCHAIN_TRACING_V2=true) LangChain/LangGraph also
     emit full traces automatically; this local log guarantees we always have an
     inspectable record even offline.
  2. It IS the data source for the System Search tool's "what's the status of my
     last request?" capability -- the agent introspects its own history.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import LOG_DIR


@dataclass
class RunRecord:
    seq: int
    kind: str            # plan | retrieve | choose | execute | finalize | error
    detail: dict = field(default_factory=dict)


class RunLog:
    def __init__(self, persist: bool = True):
        self._records: list[RunRecord] = []
        self._persist = persist
        self._seq = 0

    def add(self, kind: str, **detail) -> None:
        self._seq += 1
        rec = RunRecord(seq=self._seq, kind=kind, detail=detail)
        self._records.append(rec)
        if self._persist:
            self._write(rec)

    def _write(self, rec: RunRecord) -> None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with (LOG_DIR / "runlog.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(rec)) + "\n")

    def records(self) -> list[RunRecord]:
        return list(self._records)

    def executions(self) -> list[RunRecord]:
        return [r for r in self._records if r.kind == "execute"]

    def last_execution(self) -> RunRecord | None:
        execs = self.executions()
        return execs[-1] if execs else None

    def summary(self) -> str:
        parts = [f"#{r.seq} {r.kind}: {json.dumps(r.detail)[:120]}" for r in self._records]
        return "\n".join(parts) if parts else "(no activity yet)"
