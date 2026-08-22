"""Agentic self-healing for 3GPP UMa tri-sector RAN.

A physics-accurate 5G network simulator (TR 38.901 / TR 36.942) wired to a
closed self-healing loop: detect a cell outage from observable signals (COD),
then compensate for it with neighbour tilt and power actions (COC) driven by a
physics prior plus a residual reinforcement-learning correction.

Quick start::

    from selfheal import PipelineConfig, SelfHealingPipeline

    result = SelfHealingPipeline(PipelineConfig()).run()
    print(result.artifacts["animation"])
"""

__version__ = "1.0.0"

from .coc import OutageController, build_policy
from .cod import OutageDetector
from .config import (
    COCConfig,
    CODConfig,
    NetworkConfig,
    PipelineConfig,
    RewardConfig,
    VizConfig,
)
from .network import UmaNetwork, build_uma_network
from .pipeline import SelfHealingPipeline

__all__ = [
    "__version__",
    "PipelineConfig",
    "NetworkConfig",
    "CODConfig",
    "COCConfig",
    "RewardConfig",
    "VizConfig",
    "UmaNetwork",
    "build_uma_network",
    "OutageDetector",
    "OutageController",
    "build_policy",
    "SelfHealingPipeline",
]
