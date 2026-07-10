"""Shared agent state for the LangGraph run.

Kept as a single TypedDict that flows through every node. `context` carries values
learned mid-run (e.g. an invoice_id produced by step 1 and consumed by step 2),
which is how multi-call sequences stay coherent. `history` is the cross-turn
conversational memory."""
from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    query: str
    history: list[dict]          # prior turns: [{role, content}, ...]

    steps: list[str]             # plan output
    step_index: int              # which step we're on

    candidates: list[dict]       # retrieved tool signatures for the current step
    current_tool: str            # chosen tool id
    current_args: dict           # chosen arguments
    retries: int                 # retries used on the current step
    error_hint: str              # corrective hint fed back to the LLM on retry

    context: dict[str, Any]      # values learned during the run (ids, etc.)
    transcript: list[dict]       # per-step record of what happened

    answer: str                  # final natural-language response
