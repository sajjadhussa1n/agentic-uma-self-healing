"""Outage impact metrics: victim-centric KPIs, load balance, fairness, availability."""

from .availability import (
    CALIBRATED_THRESHOLDS,
    LITERATURE_THRESHOLDS,
    AvailabilityThresholds,
    availability_metrics,
)
from .impact import (
    OutageImpactReport,
    compute_outage_impact_report,
    format_outage_impact_report,
    victim_indices,
)

__all__ = [
    "OutageImpactReport",
    "compute_outage_impact_report",
    "format_outage_impact_report",
    "victim_indices",
    "AvailabilityThresholds",
    "CALIBRATED_THRESHOLDS",
    "LITERATURE_THRESHOLDS",
    "availability_metrics",
]
