"""The orchestrator: natural language in, simulator operations out.

An LLM with structured output parses one instruction into a
:class:`RouterDecision` -- an intent plus typed, validated arguments -- and
LangGraph dispatches to the matching node and checkpoints the resulting state.

Two design choices worth defending:

**The model routes; it does not compute.** Every number the agent reports comes
out of the simulator. The failure mode of an LLM-in-the-loop RAN tool is a
confidently wrong KPI, and this structure makes that impossible by construction.

**There is a rule-based router fallback.** ``build_agent(use_llm=False)`` swaps
in keyword routing, so the agent demo runs in CI, in an interview, and on a
laptop with no API key. The graph, the nodes and the state are identical -- only
the parser changes.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, Literal, Optional

from .nodes import NODES
from .state import NetworkState

__all__ = ["RouterDecision", "build_agent", "rule_based_route", "INTENTS"]

INTENTS = tuple(NODES.keys())

ROUTER_SYSTEM_PROMPT = """You control a 3GPP UMa RAN self-healing simulator.
Parse the user's instruction into one intent and its arguments.

Intent guide:
- create_network      build a new network ("create a 19-site network with 500 UEs")
- inject_outage       break something ("fail site 12", "kill sector 5")
- restore_outage      undo a failure ("restore everything", "bring site 12 back")
- detect_outage       ACTIVELY search for faults ("check for outages", "is anything
                      wrong?", "scan the network", "diagnose"). This runs the
                      calibrated detector.
- get_status          direct KPI query ("what's the coverage", "network status",
                      "how many sectors are down"). This reads ground truth.
- outage_report       quantified impact ("how bad is it", "impact report")
- compensate_outage   fix it ("compensate", "heal the network", "run COC")
- plot_network        draw the network
- unknown             anything else

If the phrasing implies searching or checking rather than requesting a known
metric, prefer detect_outage over get_status.
Leave arguments null when the user did not specify them."""


try:  # pydantic is only needed for the LLM router
    from pydantic import BaseModel, Field

    class RouterDecision(BaseModel):
        """Typed parse of one user instruction."""

        intent: Literal[
            "create_network", "inject_outage", "restore_outage", "detect_outage",
            "get_status", "outage_report", "compensate_outage", "plot_network", "unknown"]
        num_sites: Optional[int] = Field(None, description="Site count, if given in sites")
        num_cells: Optional[int] = Field(None, description="Sector/cell count, if given in cells")
        num_ue: Optional[int] = None
        fc_ghz: Optional[float] = None
        seed: Optional[int] = None
        wraparound: Optional[bool] = None
        shadow_fading: Optional[bool] = Field(
            None, description="False only if the user explicitly disables shadow fading")
        enforce_spec_minimum: Optional[bool] = Field(
            None, description="False only if the user explicitly demands an exact "
                              "non-standard site count below the 19-site minimum")
        failed_sector: Optional[int] = Field(None, description="Sector id to fail or restore")
        outage_type: Optional[Literal["site", "sector"]] = Field(
            None, description="'site' fails all three sectors, 'sector' fails one")
        compensation_steps: Optional[int] = None
        title: Optional[str] = None

except ImportError:  # pragma: no cover
    RouterDecision = None  # type: ignore


# --------------------------------------------------------------------------
# rule-based fallback router
# --------------------------------------------------------------------------
def rule_based_route(command: str) -> Dict[str, Any]:
    """Keyword router -- no API key, no network call, same decision schema."""
    text = command.lower()
    decision: Dict[str, Any] = {"intent": "unknown"}

    numbers = [int(n) for n in re.findall(r"\b(\d+)\b", text)]

    def after(*keywords):
        for kw in keywords:
            match = re.search(rf"(\d+)\s*{kw}|{kw}\s*(\d+)", text)
            if match:
                return int(match.group(1) or match.group(2))
        return None

    if any(w in text for w in ("create", "build", "deploy", "new network")):
        decision.update(intent="create_network",
                        num_sites=after("sites?"), num_cells=after("cells?", "sectors?"),
                        num_ue=after("ues?", "users?", "terminals?"),
                        seed=after("seed"))
        freq = re.search(r"([\d.]+)\s*ghz", text)
        if freq:
            decision["fc_ghz"] = float(freq.group(1))
        if "no shadow" in text or "without shadow" in text:
            decision["shadow_fading"] = False
        if "no wrap" in text or "without wrap" in text:
            decision["wraparound"] = False
    elif any(w in text for w in ("restore", "bring back", "repair", "recover")):
        decision.update(intent="restore_outage", failed_sector=after("sector", "site"),
                        outage_type="site" if "site" in text else "sector")
        if any(w in text for w in ("all", "everything")):
            decision["failed_sector"] = None
    elif any(w in text for w in ("fail", "kill", "break", "outage at", "inject", "trigger")):
        decision.update(intent="inject_outage",
                        failed_sector=after("sector", "site") or (numbers[0] if numbers else 0),
                        outage_type="sector" if "sector" in text and "site" not in text
                        else "site")
    elif any(w in text for w in ("compensate", "heal", "fix", "coc", "mitigate")):
        decision.update(intent="compensate_outage", compensation_steps=after("steps?"))
    elif any(w in text for w in ("detect", "check", "scan", "diagnose", "anything wrong",
                                 "any problem", "any fault")):
        decision.update(intent="detect_outage")
    elif any(w in text for w in ("impact", "how bad", "report", "victims")):
        decision.update(intent="outage_report")
    elif any(w in text for w in ("plot", "draw", "show me", "visuali")):
        decision.update(intent="plot_network")
    elif any(w in text for w in ("status", "coverage", "sinr", "throughput", "kpi")):
        decision.update(intent="get_status")
    return decision


# --------------------------------------------------------------------------
# graph construction
# --------------------------------------------------------------------------
def build_agent(use_llm: Optional[bool] = None, model: str = "gpt-4o-mini",
                temperature: float = 0.0):
    """Compile the LangGraph agent.

    ``use_llm=None`` decides automatically: use the LLM router when an
    ``OPENAI_API_KEY`` is present and langchain is importable, otherwise fall
    back to keyword routing.
    """
    try:
        from langgraph.checkpoint.memory import MemorySaver
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
        from langgraph.graph import END, StateGraph
    except ImportError as exc:  # pragma: no cover
        raise ImportError("The agent layer needs langgraph: "
                          "`pip install -r requirements-agent.txt`") from exc

    if use_llm is None:
        use_llm = bool(os.environ.get("OPENAI_API_KEY")) and RouterDecision is not None

    router_llm = None
    if use_llm:
        from langchain_openai import ChatOpenAI
        router_llm = ChatOpenAI(model=model, temperature=temperature) \
            .with_structured_output(RouterDecision)

    def orchestrator_node(state: NetworkState) -> NetworkState:
        command = state["command"]
        if router_llm is not None:
            context = ("A network already exists in this session."
                       if state.get("network") is not None else "No network exists yet.")
            decision = router_llm.invoke(
                f"{ROUTER_SYSTEM_PROMPT}\n\n{context}\n\nUser command: {command}")
            state["_decision"] = decision.model_dump()
        else:
            state["_decision"] = rule_based_route(command)
        return state

    graph = StateGraph(NetworkState)
    graph.add_node("orchestrator", orchestrator_node)
    for name, fn in NODES.items():
        graph.add_node(name, fn)

    graph.set_entry_point("orchestrator")
    graph.add_conditional_edges("orchestrator", lambda s: s["_decision"]["intent"],
                                {name: name for name in NODES})
    for name in NODES:
        graph.add_edge(name, END)

    # The state holds live simulator objects (UmaNetwork, controllers), which the
    # default msgpack serializer cannot encode. pickle_fallback keeps them across
    # turns -- that persistence is what makes "fail site 12" and a later
    # "compensate" act on the same network instead of a fresh one.
    # Live simulator objects are pickled rather than msgpack-encoded; LangGraph
    # logs a notice per unregistered type on every turn, which buries the actual
    # answers. The behaviour is intended here, so quiet the notice.
    logging.getLogger("langgraph.checkpoint.serde.jsonplus").setLevel(logging.ERROR)
    checkpointer = MemorySaver(serde=JsonPlusSerializer(pickle_fallback=True))
    return graph.compile(checkpointer=checkpointer)
