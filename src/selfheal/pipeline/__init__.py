"""End-to-end orchestration: build -> COD -> COC, with figures and animation."""

from .runner import PipelineResult, SelfHealingPipeline

__all__ = ["SelfHealingPipeline", "PipelineResult"]
