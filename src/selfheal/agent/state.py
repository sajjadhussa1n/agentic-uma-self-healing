"""Shared state for the LangGraph agent.

LangGraph threads this dict through every node and checkpoints it, which is
what gives the agent multi-turn memory: "create a 19-site network" then
"break sector 5" then "check for faults" then "fix it" all operate on the same
live :class:`~selfheal.network.network.UmaNetwork` object.

Two fields carry the bookkeeping that makes the loop honest across turns:
``before_ues`` is captured at the *first* injection and never overwritten (it is
the only pre-failure reference that exists), and ``detector`` is calibrated once
per network so a later "check for faults" compares against the healthy
baseline rather than against a network that is already broken.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


class NetworkState(TypedDict, total=False):
    """Conversation + simulation state carried across agent turns."""

    command: str                       # the latest natural-language instruction
    last_response: str                 # what gets shown back to the user
    history: List[str]                 # running log of actions taken
    _decision: Dict[str, Any]          # internal: parsed router decision

    network: Any                       # live UmaNetwork
    outdir: str                        # where figures written this session land
    detector: Any                      # calibrated OutageDetector
    before_ues: Optional[Any]          # pre-failure UE snapshot (captured once)
    failed_sectors: List[int]          # cumulative currently-failed sector ids
    controllers: Dict[int, Any]        # live OutageController per failed site
    policy: Any                        # compensation policy in use
    last_artifacts: Dict[str, str]     # paths to figures written this session
