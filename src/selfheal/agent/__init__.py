"""Agentic layer: a LangGraph orchestrator over the simulator's operations.

Optional -- ``import selfheal.agent`` needs langgraph installed. Everything
else in the package works without it.
"""

from .nodes import NODES
from .state import NetworkState

__all__ = ["NetworkState", "NODES", "build_agent", "rule_based_route", "RouterDecision"]


def __getattr__(name):
    if name in {"build_agent", "rule_based_route", "RouterDecision"}:
        from . import graph as _graph
        return getattr(_graph, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
