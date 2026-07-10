"""The agent as a LangGraph state machine.

Why LangGraph (the framework justification, in code form):
  * The scaling design is a *control-flow* problem -- plan, retrieve, choose,
    execute, retry, advance -- not a linear chain. LangGraph models this as an
    explicit graph with typed state and conditional edges, so the retry loop and
    the multi-step advance are first-class and inspectable, not hidden inside an
    agent executor's opaque scratchpad.
  * Deterministic, debuggable transitions matter for reliability at 500+ tools.
  * It composes with LangChain models and LangSmith tracing for free.

Graph:
    plan -> retrieve -> choose -> execute -> (retry? -> choose)
                                          -> (more steps? -> retrieve)
                                          -> finalize -> END
"""
from __future__ import annotations

from langgraph.graph import END, StateGraph

from .config import settings
from .llm import BaseAgentLLM
from .mock_paypal import MockPayPalAPI, ToolValidationError
from .observability import RunLog
from .registry import ToolRegistry
from .retriever import ToolRetriever
from .state import AgentState
from .tools.rag_tool import RAGTool
from .tools.system_search import SystemSearchTool


class AgentGraph:
    def __init__(self, llm: BaseAgentLLM, registry: ToolRegistry, retriever: ToolRetriever,
                 rag: RAGTool, system: SystemSearchTool, run_log: RunLog):
        self.llm = llm
        self.registry = registry
        self.retriever = retriever
        self.rag = rag
        self.system = system
        self.run_log = run_log
        self.mock = MockPayPalAPI()
        self.graph = self._build()

    # ----------------------------------------------------------------- nodes
    def _plan(self, state: AgentState) -> AgentState:
        steps = self.llm.plan(state["query"], state.get("history", []))
        self.run_log.add("plan", query=state["query"], steps=steps)
        return {**state, "steps": steps, "step_index": 0, "retries": 0,
                "context": state.get("context", {}), "transcript": []}

    def _retrieve(self, state: AgentState) -> AgentState:
        step = state["steps"][state["step_index"]]
        hits = self.retriever.retrieve(step, k=settings.top_k_tools)
        candidates = [self.registry.get(h.tool.id).signature() for h in hits]
        
        # Fallback: ensure universal tools (System Search & RAG) are always available
        # for general queries, greetings, and off-topic messages.
        # - Include system_search: for meta-questions ("what tools?", "what can you do?")
        # - Include rag_search: for how-to and documentation questions
        system_tool = self.registry.get("system.system_search")
        rag_tool = self.registry.get("knowledge.rag_search")
        existing_ids = {c["id"] for c in candidates}
        
        # If no strong matches (empty candidates or low confidence), add fallbacks
        if not candidates or (hits and hits[0].score < 0.1):
            if system_tool and "system.system_search" not in existing_ids:
                candidates.append(system_tool.signature())
            if rag_tool and "knowledge.rag_search" not in existing_ids:
                candidates.append(rag_tool.signature())
        
        self.run_log.add("retrieve", step=step,
                         candidates=[h.tool.id for h in hits],
                         scores=[h.score for h in hits])
        return {**state, "candidates": candidates, "retries": state.get("retries", 0)}

    def _choose(self, state: AgentState) -> AgentState:
        step = state["steps"][state["step_index"]]
        ctx = dict(state.get("context", {}))
        if state.get("error_hint"):
            ctx["_correction"] = state["error_hint"]
        decision = self.llm.choose(step, state["candidates"], ctx)
        tool_id = decision.get("tool_id")
        
        # Fallback: if LLM chose None but we have candidates (e.g., fallback tools),
        # automatically pick the first one. This ensures greetings and off-topic
        # queries are gracefully handled via system_search/rag_search.
        if not tool_id and state.get("candidates"):
            tool_id = state["candidates"][0]["id"]
            reasoning = f"LLM returned null; auto-selected fallback tool: {tool_id}"
        else:
            reasoning = decision.get("reasoning", "")
        
        self.run_log.add("choose", step=step, tool_id=tool_id,
                         arguments=decision.get("arguments"),
                         reasoning=reasoning)
        return {**state, "current_tool": tool_id,
                "current_args": decision.get("arguments", {})}

    def _execute(self, state: AgentState) -> AgentState:
        step = state["steps"][state["step_index"]]
        tool_id = state.get("current_tool")
        args = state.get("current_args", {})
        transcript = list(state.get("transcript", []))
        context = dict(state.get("context", {}))

        if not tool_id:
            transcript.append({"step": step, "tool_id": None,
                               "error": "no suitable tool found in shortlist"})
            self.run_log.add("error", step=step, error="no tool chosen")
            return {**state, "transcript": transcript,
                    "step_index": state["step_index"] + 1, "retries": 0, "error_hint": ""}

        # Guardrail: the LLM must pick from the retrieved shortlist. If it
        # hallucinated an id, retry with a hint listing the valid choices
        # instead of executing a non-existent tool.
        candidate_ids = [c["id"] for c in state.get("candidates", [])]
        if tool_id not in candidate_ids:
            retries = state.get("retries", 0) + 1
            self.run_log.add("error", step=step, tool_id=tool_id,
                             error="tool id not in shortlist", retry=retries)
            if retries <= settings.max_retries_per_step:
                return {**state, "retries": retries,
                        "error_hint": f"'{tool_id}' is NOT an available tool. Choose "
                                      f"EXACTLY ONE id from this list, or return null if "
                                      f"none fit: {candidate_ids}"}
            transcript.append({"step": step, "tool_id": tool_id,
                               "error": f"hallucinated tool id '{tool_id}' not in shortlist"})
            return {**state, "transcript": transcript,
                    "step_index": state["step_index"] + 1, "retries": 0, "error_hint": ""}

        try:
            result = self._dispatch(tool_id, args, step)
            transcript.append({"step": step, "tool_id": tool_id, "arguments": args,
                               "result": result})
            context.update(_harvest_ids(result))
            self.run_log.add("execute", step=step, tool_id=tool_id, arguments=args,
                             result=result, ok=True)
            return {**state, "transcript": transcript, "context": context,
                    "step_index": state["step_index"] + 1, "retries": 0, "error_hint": ""}
        except ToolValidationError as e:
            retries = state.get("retries", 0) + 1
            self.run_log.add("error", step=step, tool_id=tool_id, error=str(e), retry=retries)
            if retries <= settings.max_retries_per_step:
                # loop back to choose with a corrective hint (self-repair)
                return {**state, "retries": retries,
                        "error_hint": f"Previous attempt on {tool_id} failed: {e}. "
                                      f"Fill the missing parameters: {e.missing}."}
            transcript.append({"step": step, "tool_id": tool_id, "arguments": args,
                               "error": str(e)})
            return {**state, "transcript": transcript,
                    "step_index": state["step_index"] + 1, "retries": 0, "error_hint": ""}
        except Exception as e:  # unexpected -> record and move on, never crash
            transcript.append({"step": step, "tool_id": tool_id, "error": f"unexpected: {e}"})
            self.run_log.add("error", step=step, tool_id=tool_id, error=f"unexpected: {e}")
            return {**state, "transcript": transcript,
                    "step_index": state["step_index"] + 1, "retries": 0, "error_hint": ""}

    def _finalize(self, state: AgentState) -> AgentState:
        answer = self.llm.finalize(state["query"], state.get("transcript", []))
        self.run_log.add("finalize", answer=answer)
        return {**state, "answer": answer}

    # ------------------------------------------------------------- dispatch
    def _dispatch(self, tool_id: str, args: dict, step: str):
        """Route a chosen tool to its handler: native tools vs mocked PayPal."""
        if tool_id == RAGTool.id:
            return self.rag.search(args.get("query") or step)
        if tool_id == SystemSearchTool.id:
            return self.system.search(args.get("query") or step)
        tool = self.registry.get(tool_id)
        if tool is None:
            raise ToolValidationError(f"unknown tool id: {tool_id}")
        return self.mock.execute(tool, args)

    # ------------------------------------------------------------- routing
    def _after_execute(self, state: AgentState) -> str:
        if state.get("error_hint"):          # retry pending
            return "choose"
        if state["step_index"] < len(state["steps"]):
            return "retrieve"                # next step
        return "finalize"

    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("plan", self._plan)
        g.add_node("retrieve", self._retrieve)
        g.add_node("choose", self._choose)
        g.add_node("execute", self._execute)
        g.add_node("finalize", self._finalize)

        g.set_entry_point("plan")
        g.add_edge("plan", "retrieve")
        g.add_edge("retrieve", "choose")
        g.add_edge("choose", "execute")
        g.add_conditional_edges("execute", self._after_execute,
                                {"choose": "choose", "retrieve": "retrieve",
                                 "finalize": "finalize"})
        g.add_edge("finalize", END)
        return g.compile()

    # --------------------------------------------------------------- public
    def run(self, query: str, history: list[dict] | None = None) -> AgentState:
        init: AgentState = {"query": query, "history": history or [],
                            "context": {}, "transcript": []}
        return self.graph.invoke(init, config={"recursion_limit": 50})


def _harvest_ids(result) -> dict:
    """Pull ids out of a tool result so later steps can reference them."""
    harvested = {}
    if isinstance(result, dict):
        for key in ("id", "invoice_id", "order_id", "capture_id", "dispute_id",
                    "subscription_id", "payout_batch_id"):
            if key in result and isinstance(result[key], (str, int)):
                harvested[key if key != "id" else "last_id"] = result[key]
    return harvested
