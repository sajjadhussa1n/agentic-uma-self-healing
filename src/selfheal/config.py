"""Central configuration: 3GPP-anchored physical constants and run-time dataclasses.

Every magic number used anywhere in the package lives here, so a reviewer can
audit the model against the specification in one file:

* TR 38.901 Table 7.4.1-1  -- UMa pathloss (LOS / NLOS)
* TR 38.901 Table 7.4.2-1  -- UMa LOS probability
* TR 38.901 Table 7.3-1    -- antenna element radiation pattern
* TR 38.901 Sec. 7.6.3     -- spatial consistency (shadow-fading correlation)
* TR 36.942 Sec. 4.4.1.1   -- hexagonal deployment, ISD = 3R, >= 19 sites, wrap-around
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional

# --------------------------------------------------------------------------
# Physical constants
# --------------------------------------------------------------------------
C_LIGHT = 3.0e8          # m/s
UE_HEIGHT_M = 1.5        # TR 38.901 default UT height
THERMAL_NOISE_DBM_HZ = -174.0

# --------------------------------------------------------------------------
# Scenario geometry (TR 38.901 Table 7.2-1 / TR 36.942)
# --------------------------------------------------------------------------
SCENARIO_DEFAULTS: Dict[str, Dict[str, float]] = {
    "UMa": dict(isd_m=500.0, bs_height_m=25.0, min_bs_ue_dist=35.0),
    "UMi": dict(isd_m=200.0, bs_height_m=10.0, min_bs_ue_dist=10.0),
    "RMa": dict(isd_m=1732.0, bs_height_m=35.0, min_bs_ue_dist=35.0),
}

# --------------------------------------------------------------------------
# Shadow fading (Gudmundson exponential autocorrelation)
# --------------------------------------------------------------------------
UMA_SHADOW_FADING = {
    "sigma_los_db": 4.0,
    "sigma_nlos_db": 6.0,
    "dcorr_m": 50.0,
}

# --------------------------------------------------------------------------
# Antenna: composite tri-sector macro pattern
# 8-element vertical array (narrow elevation beam) x 65 deg horizontal element
# --------------------------------------------------------------------------
ANT_V3DB_DEG = 6.5       # vertical HPBW of the composite array
ANT_H3DB_DEG = 65.0      # horizontal HPBW, element level (Table 7.3-1)
ANT_SLA_V_DB = 30.0      # vertical side-lobe attenuation
ANT_AMAX_DB = 30.0       # front-to-back / max attenuation
ANT_GMAX_DBI = 17.0      # composite peak gain
DEFAULT_TILT_DEG = -6.0  # operational downtilt; NEGATIVE steers the beam DOWN

# Actuator limits of a real remote-electrical-tilt (RET) unit
TILT_LIMITS_DEG = (-12.0, 2.0)
POWER_LIMITS_DBM = (30.0, 49.0)

HARDWARE_RESOLUTION_DEFAULTS: Dict[str, Dict[str, float]] = {
    "UMa": dict(tilt_step_deg=0.1, power_step_db=0.5),
    "UMi": dict(tilt_step_deg=0.1, power_step_db=0.5),
    "RMa": dict(tilt_step_deg=0.1, power_step_db=0.5),
    "default": dict(tilt_step_deg=0.1, power_step_db=0.5),
}


# --------------------------------------------------------------------------
# Run-time configuration
# --------------------------------------------------------------------------
@dataclass
class NetworkConfig:
    """Deployment and link-budget parameters for one network realisation."""

    num_cells: int = 57               # 19 sites x 3 sectors (spec minimum)
    num_ue: int = 300
    fc_ghz: float = 3.5
    bandwidth_mhz: float = 20.0
    bs_tx_power_dbm: float = 43.0
    noise_figure_db: float = 7.0
    seed: int = 42
    wraparound: bool = True
    enforce_spec_minimum: bool = True
    apply_shadow_fading: bool = True
    scenario: str = "UMa"
    hardware_resolution: Optional[Dict[str, float]] = None


@dataclass
class CODConfig:
    """Coverage Outage Detection thresholds (calibrated by sweep, see README)."""

    n_probes_per_sector: int = 20
    max_radius_factor: float = 1.5
    probe_seed: int = 12345
    load_drop_ratio: float = 0.3      # flag if live/baseline load < 0.3
    rsrp_drop_db: float = 3.0         # flag if median probe RSRP drops > 3 dB


@dataclass
class COCConfig:
    """Cell Outage Compensation action scope, actuator ranges and episode length."""

    n_neighbor_sites: int = 6         # -> 18 controllable sectors
    max_steps: int = 10
    max_tilt_delta: float = 5.0       # deg per step, before quantisation
    max_power_delta_db: float = 6.0   # dB per step, before quantisation
    nominal_capacity_ue: int = 25
    alpha: float = 0.3                # residual authority over the physics prior
    prior_k_max: int = 3              # max sectors the prior may retarget per step
    prior_tilt_gain: float = 0.7
    prior_power_boost_db: float = 2.0
    coverage_threshold_db: float = 0.0
    solved_victim_outage_pct: float = 5.0   # episode termination criterion


@dataclass
class RewardConfig:
    """Potential-based shaping weights (calibrated; see docs/reward_calibration)."""

    w_outage: float = 0.14
    w_sinr: float = 1.3
    w_fairness: float = 8.0
    action_penalty: float = 0.0085
    terminal_overload_penalty: float = 22.9


@dataclass
class VizConfig:
    grid_resolution: int = 130
    figsize: tuple = (18.0, 5.5)
    dpi: int = 110
    fps: float = 1.4
    sinr_vmin: float = -10.0
    sinr_vmax: float = 25.0


@dataclass
class PipelineConfig:
    """Everything one end-to-end demo run needs."""

    network: NetworkConfig = field(default_factory=NetworkConfig)
    cod: CODConfig = field(default_factory=CODConfig)
    coc: COCConfig = field(default_factory=COCConfig)
    viz: VizConfig = field(default_factory=VizConfig)
    outdir: str = "results"
    policy: str = "prior"                    # donothing | random | prior | residual
    model_path: Optional[str] = None         # PPO checkpoint for policy="residual"
    failed_site: Optional[int] = None        # sector id identifying the site to fail
    n_outages: int = 1                       # K simultaneous site failures
    animate: bool = True

    # ---------------------------------------------------------------- helpers
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "PipelineConfig":
        raw = dict(raw or {})
        return cls(
            network=NetworkConfig(**raw.pop("network", {}) or {}),
            cod=CODConfig(**raw.pop("cod", {}) or {}),
            coc=COCConfig(**raw.pop("coc", {}) or {}),
            viz=VizConfig(**raw.pop("viz", {}) or {}),
            **raw,
        )

    @classmethod
    def from_yaml(cls, path: str) -> "PipelineConfig":
        import yaml  # optional dependency, only needed for YAML configs

        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(yaml.safe_load(fh))
