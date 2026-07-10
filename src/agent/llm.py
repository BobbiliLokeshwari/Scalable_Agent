"""LLM layer.

We isolate every model interaction behind `BaseAgentLLM` with three structured
methods -- plan / choose / finalize -- rather than scattering raw prompts through
the graph. Benefits:
  * The graph logic is provider-agnostic and unit-testable.
  * A deterministic `StubLLM` implements the same interface, so the *entire*
    agent (planner, routing, executor, error handling) runs offline with no API
    key -- essential here since the target machine sits behind a TLS proxy and
    no GROQ_API_KEY was provided during development.
  * Swapping Groq for OpenAI/Anthropic/local is a one-class change.

`GroqLLM` uses Groq's OpenAI-compatible chat API via langchain-groq, forcing JSON
output for the structured steps. `truststore` is injected so TLS verification uses
the OS trust store (fixes CERTIFICATE_VERIFY_FAILED behind corporate proxies).
"""
from __future__ import annotations

import json
import re
from typing import Any

from .config import settings


class BaseAgentLLM:
    def plan(self, query: str, history: list[dict]) -> list[str]:
        """Decompose a request into ordered natural-language steps."""
        raise NotImplementedError

    def choose(self, step: str, candidates: list[dict], context: dict) -> dict:
        """Pick a tool from the candidate shortlist and fill its arguments.
        Returns {tool_id, arguments, reasoning} or {tool_id: None} to abstain."""
        raise NotImplementedError

    def finalize(self, query: str, transcript: list[dict]) -> str:
        """Write the natural-language answer from the executed steps."""
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# Groq (real LLM)
# --------------------------------------------------------------------------- #
PLAN_SYS = (
    "You are the planner for a PayPal operations agent. Break the user's request "
    "into the minimum ordered list of steps. Most requests are a single step.\n"
    "Rules:\n"
    "- Each step MUST be a short natural-language description of the task, phrased "
    "from the user's point of view. NEVER output an API name, tool id, or code-like "
    "token (e.g. 'invoicing.refund_invoice') as a step.\n"
    "- Preserve the user's intent. If the request is a question (how/what/why), keep "
    "the step as that question -- do NOT turn it into an action.\n"
    "- Do not invent actions the user did not ask for. When unsure, return the "
    "request unchanged as a single step.\n"
    "Return STRICT JSON: {\"steps\": [\"...\"]}."
)

CHOOSE_SYS = (
    "You select exactly one tool to accomplish a step, from the provided shortlist "
    "ONLY. The tool_id you return MUST be copied verbatim from the shortlist -- "
    "never invent a tool id or a parameter that is not listed. "
    "Fill parameters from the user request and prior results; leave unknown "
    "optional params out. If no shortlisted tool fits, return tool_id null.\n"
    "Routing guidance:\n"
    "- For greetings, pleasantries, or off-topic messages (e.g. 'hi', 'hello', "
    "'thanks', 'goodbye'), prefer 'system.system_search' if available -- it can "
    "intro the system or provide general help.\n"
    "- If the user is asking about the system itself -- what tools/capabilities "
    "exist, or the status/history of their requests -- and a system-search tool "
    "(id like 'system.system_search') is on the shortlist, choose THAT tool.\n"
    "- If the user is asking a general, explanatory, how-to or policy question "
    "(e.g. 'how do refunds work?') rather than requesting a concrete action, and "
    "a knowledge/RAG tool (id like 'knowledge.rag_search') is on the shortlist, "
    "choose THAT tool -- do NOT call an action API.\n"
    "Return STRICT JSON: {\"tool_id\": \"...\", \"arguments\": {..}, \"reasoning\": \"..\"}."
)

FINAL_SYS = (
    "You are a helpful PayPal assistant. Using the executed tool results, answer "
    "the user's original request in 1-3 concise sentences. State concrete values "
    "(ids, amounts, statuses). If a step failed, say so plainly."
)


class GroqLLM(BaseAgentLLM):
    def __init__(self):
        try:  # make Python trust the OS/corporate CA store for TLS
            import truststore

            truststore.inject_into_ssl()
        except Exception:  # pragma: no cover
            pass
        from langchain_groq import ChatGroq

        self._llm = ChatGroq(
            model=settings.groq_model,
            temperature=settings.temperature,
            api_key=settings.groq_api_key,
        )

    def _json(self, system: str, user: str) -> dict:
        from langchain_core.messages import HumanMessage, SystemMessage

        resp = self._llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        return _extract_json(resp.content)

    def plan(self, query: str, history: list[dict]) -> list[str]:
        hist = _format_history(history)
        data = self._json(PLAN_SYS, f"Conversation so far:\n{hist}\n\nRequest: {query}")
        steps = data.get("steps") or [query]
        return [s for s in steps if isinstance(s, str)] or [query]

    def choose(self, step: str, candidates: list[dict], context: dict) -> dict:
        payload = {
            "step": step,
            "known_context": context,
            "available_tools": candidates,
        }
        data = self._json(CHOOSE_SYS, json.dumps(payload, indent=2))
        return {
            "tool_id": data.get("tool_id"),
            "arguments": data.get("arguments") or {},
            "reasoning": data.get("reasoning", ""),
        }

    def finalize(self, query: str, transcript: list[dict]) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        user = f"Original request: {query}\n\nExecuted steps:\n{json.dumps(transcript, indent=2)}"
        resp = self._llm.invoke([SystemMessage(content=FINAL_SYS), HumanMessage(content=user)])
        return resp.content.strip()


# --------------------------------------------------------------------------- #
# Stub (deterministic, offline)
# --------------------------------------------------------------------------- #
class StubLLM(BaseAgentLLM):
    """A rule-based stand-in so the whole agent runs without an API key.

    It is intentionally simple: single-step plans, pick the top-ranked candidate,
    and pull obvious arguments (emails, amounts, ids) from the text with regex.
    Its job is to exercise the *architecture*, not to be smart -- the real Groq
    model replaces it by setting GROQ_API_KEY."""

    def plan(self, query: str, history: list[dict]) -> list[str]:
        return [query.strip()]

    def choose(self, step: str, candidates: list[dict], context: dict) -> dict:
        if not candidates:
            return {"tool_id": None, "arguments": {}, "reasoning": "no candidates"}
        # Tiny intent nudge: route obvious meta/doc questions to the native tools
        # when they are on the shortlist. A real LLM does this from the tool
        # descriptions; the stub needs the hint because it scores on keywords only.
        cand_ids = {c["id"] for c in candidates}
        intent = _native_intent(step)
        if intent and intent in cand_ids:
            return {"tool_id": intent, "arguments": {"query": step},
                    "reasoning": f"stub: detected meta/doc intent -> {intent}"}
        # Score = keyword overlap, minus a heavy penalty for required params we
        # cannot fill. This mimics a competent agent: prefer the tool you can
        # actually satisfy from the request over a superficially-similar one.
        best, best_args, best_score = None, {}, -1e9
        for c in candidates:
            args = _extract_arguments(step, c, context)
            unfilled = [p["name"] for p in c.get("parameters", [])
                        if p.get("required") and p["name"] not in args]
            score = _keyword_overlap(step, c) - 5 * len(unfilled)
            if score > best_score:
                best, best_args, best_score = c, args, score
        return {"tool_id": best["id"], "arguments": best_args,
                "reasoning": "stub: best keyword overlap among tools whose required "
                             "parameters are satisfiable from the request"}

    def finalize(self, query: str, transcript: list[dict]) -> str:
        lines = []
        for t in transcript:
            if t.get("error"):
                lines.append(f"- Step '{t['step']}' failed: {t['error']}")
            else:
                lines.append(f"- {t.get('tool_id')} -> {json.dumps(t.get('result'))[:180]}")
        body = "\n".join(lines) if lines else "No actions were taken."
        return f"[stub answer] For '{query}':\n{body}"


# ---- stub helpers ----
def _native_intent(step: str) -> str | None:
    s = step.lower()
    # Greetings and pleasantries -> system_search for conversational response
    if re.search(r"\b(hi|hello|hey|greetings|good morning|good afternoon|good evening|howdy|thanks|thank you|goodbye|bye|farewell)\b", s):
        return "system.system_search"
    if re.search(r"\b(status|last request|previous request|what did you do|recent activity)\b", s):
        return "system.system_search"
    if re.search(r"\b(what tools|which tools|what can you|available tools|capabilities|what are you able)\b", s):
        return "system.system_search"
    if re.search(r"\b(how do|how does|how can i|what is|explain|guide|policy|documentation)\b", s):
        return "knowledge.rag_search"
    return None


def _keyword_overlap(step: str, c: dict) -> int:
    words = set(re.findall(r"[a-z]+", step.lower()))
    synonyms = {"send": {"send"}, "invoice": {"invoice", "invoicing"},
                "dispute": {"dispute", "disputes"}, "refund": {"refund"},
                "sales": {"transaction", "reporting", "search"},
                "volume": {"transaction", "reporting"}, "open": {"list"},
                "create": {"create", "draft"}}
    for w in list(words):
        words |= synonyms.get(w, set())
    hay = f"{c['id']} {c['summary']}".lower()
    return sum(1 for w in words if w in hay)


def _extract_arguments(step: str, tool: dict, context: dict) -> dict:
    args: dict[str, Any] = {}
    email = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", step)
    amount = re.search(r"\$\s*(\d+(?:\.\d{1,2})?)|\b(\d+(?:\.\d{1,2})?)\s*(?:usd|dollars)", step, re.I)
    for pspec in tool.get("parameters", []):
        name = pspec["name"]
        if name in context:
            args[name] = context[name]
        elif name == "query":            # native tools (RAG / System Search)
            args[name] = step
        elif "email" in name and email:
            args[name] = email.group(0)
        elif name == "amount" and amount:
            args[name] = float(amount.group(1) or amount.group(2))
        elif "currency" in name:
            args[name] = "USD"
        elif "date" in name:
            # deterministic placeholder window (a real LLM computes actual dates)
            args[name] = "2024-01-01T00:00:00Z" if name.startswith("start") else "2024-01-31T23:59:59Z"
        elif name in ("intent",):
            args[name] = "CAPTURE"
        elif name in ("grant_type",):
            args[name] = "client_credentials"
    return args


# ---- shared helpers ----
def _extract_json(text: str) -> dict:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    else:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            text = m.group(0)
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {}


def _format_history(history: list[dict]) -> str:
    if not history:
        return "(none)"
    return "\n".join(f"{h['role']}: {h['content']}" for h in history[-6:])


def get_llm() -> BaseAgentLLM:
    """Factory: real Groq when a key is present, deterministic stub otherwise."""
    if settings.has_llm:
        try:
            return GroqLLM()
        except Exception as e:  # pragma: no cover
            print(f"[llm] Groq init failed ({e}); falling back to StubLLM.")
    return StubLLM()
