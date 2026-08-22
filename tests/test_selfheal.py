"""Smoke and invariant tests.

These are deliberately about *invariants that would silently corrupt results*
rather than about line coverage: the tilt sign convention, the ISD the geometry
actually produces, whether frozen randomness is really frozen, and whether the
detector can see a fault it was never told about.
"""

from __future__ import annotations

import numpy as np
import pytest

from selfheal.coc.controller import OutageController
from selfheal.coc.policies import DoNothingPolicy, PhysicsPriorPolicy
from selfheal.coc.scope import OutageScope, find_nearest_neighbor_sites
from selfheal.cod import OutageDetector
from selfheal.config import COCConfig, CODConfig
from selfheal.network import build_uma_network
from selfheal.physics.antenna import element_gain_38901, sector_angles_deg
from selfheal.physics.pathloss import uma_los_probability, uma_pathloss_db


@pytest.fixture(scope="module")
def network():
    return build_uma_network(num_cells=57, num_ue=150, seed=3, verbose=False)


# ---------------------------------------------------------------- physics
def test_los_probability_bounds():
    assert uma_los_probability(5.0) == 1.0
    assert 0.0 < uma_los_probability(500.0) < 1.0
    assert uma_los_probability(50.0) > uma_los_probability(500.0)


def test_pathloss_increases_with_distance_and_frequency():
    near = uma_pathloss_db(50, 55, 3.5)
    far = uma_pathloss_db(500, 502, 3.5)
    assert far > near
    assert uma_pathloss_db(200, 202, 28.0) > uma_pathloss_db(200, 202, 3.5)


def test_nlos_never_below_los():
    for d in (30, 100, 400, 1200):
        d3d = np.hypot(d, 23.5)
        assert uma_pathloss_db(d, d3d, 3.5, is_los=False) >= \
               uma_pathloss_db(d, d3d, 3.5, is_los=True) - 1e-9


def test_negative_tilt_steers_the_beam_downward():
    """A UE at depression angle eps must peak at tilt = -eps.

    This pins the sign convention that the compensation action space depends
    on. Get it backwards and the agent still "learns" something -- it just
    tilts every rescuing sector away from the victims it is meant to serve, and
    the bug shows up as a mysteriously weak policy rather than as an error.
    """
    theta, _phi = sector_angles_deg(0.0, 0.0, 25.0, 0.0, 0.0, 224.0, 1.5)
    depression = 90.0 - theta
    assert depression == pytest.approx(6.0, abs=0.1)

    peak = element_gain_38901(theta, 0.0, tilt_deg=-6.0)
    assert peak == pytest.approx(17.0, abs=0.05)           # composite boresight gain
    assert peak > element_gain_38901(theta, 0.0, tilt_deg=0.0)    # not tilted down enough
    assert peak > element_gain_38901(theta, 0.0, tilt_deg=-12.0)  # tilted past the UE
    assert peak > element_gain_38901(theta, 0.0, tilt_deg=+2.0)   # uptilted, worst case


# --------------------------------------------------------------- geometry
def test_isd_is_three_times_cell_radius(network):
    assert network.isd_m == pytest.approx(3 * network.cell_radius_m)


def test_every_site_is_tri_sector(network):
    counts = {}
    for s in network.sectors:
        counts[(s["bx"], s["by"])] = counts.get((s["bx"], s["by"]), 0) + 1
    assert set(counts.values()) == {3}
    assert len(counts) == network.num_sites == 19


def test_nearest_site_spacing_matches_isd(network):
    coords = np.array(network.site_coords)
    origin = coords[0]
    distances = np.sort(np.hypot(*(coords[1:] - origin).T))
    assert distances[0] == pytest.approx(network.isd_m, rel=0.02)


# -------------------------------------------------------- frozen randomness
def test_kpis_are_deterministic_across_calls(network):
    first = network.compute_kpis()
    second = network.compute_kpis()
    assert [u["sinr_db"] for u in first] == [u["sinr_db"] for u in second]


def test_same_seed_reproduces_the_network():
    a = build_uma_network(num_cells=57, num_ue=80, seed=11, verbose=False)
    b = build_uma_network(num_cells=57, num_ue=80, seed=11, verbose=False)
    assert [u["sinr_db"] for u in a.compute_kpis()] == [u["sinr_db"] for u in b.compute_kpis()]


def test_actuators_are_quantised_and_clipped(network):
    sector = network.sectors[0]
    tilt0, power0 = sector["tilt_deg"], sector["tx_power_dbm"]
    network.apply_compensation(0, 0.137, 0.4)          # sub-step commands
    assert sector["tilt_deg"] == pytest.approx(tilt0 + 0.1, abs=1e-9)
    assert sector["tx_power_dbm"] == pytest.approx(power0 + 0.5, abs=1e-9)
    network.apply_compensation(0, -50.0, 50.0)         # beyond actuator limits
    assert -12.0 <= sector["tilt_deg"] <= 2.0
    assert 30.0 <= sector["tx_power_dbm"] <= 49.0
    sector["tilt_deg"], sector["tx_power_dbm"] = tilt0, power0


# -------------------------------------------------------------------- COD
def test_detector_finds_the_outage_without_reading_the_fault_flag():
    net = build_uma_network(num_cells=57, num_ue=200, seed=5, verbose=False)
    detector = OutageDetector(CODConfig())
    detector.calibrate(net)

    assert detector.detect(net).suspected_sectors == [], "false positive on a healthy network"

    failed = net.trigger_site_outage(12)
    result = detector.detect(net)
    assert set(failed).issubset(set(result.suspected_sectors))
    assert result.score_against(failed)["recall"] == 1.0


def test_detection_evidence_reports_both_criteria():
    net = build_uma_network(num_cells=57, num_ue=200, seed=5, verbose=False)
    detector = OutageDetector(CODConfig())
    detector.calibrate(net)
    net.trigger_site_outage(0)
    evidence = detector.detect(net).evidence[0]
    assert evidence.load_flag and evidence.rsrp_flag
    assert not np.isfinite(evidence.rsrp_drop_db)      # a silent sector drops infinitely


# -------------------------------------------------------------------- COC
def _scope(seed=5, rep=12):
    net = build_uma_network(num_cells=57, num_ue=200, seed=seed, verbose=False)
    before = net.compute_kpis()
    failed = net.trigger_site_outage(rep)
    neighbours = find_nearest_neighbor_sites(net, rep, 6)
    return net, OutageScope(net, failed, neighbours, before, COCConfig(max_steps=4))


def test_scope_action_space_matches_controllable_sectors():
    _net, scope = _scope()
    assert scope.n_neighbor_sectors == 18
    assert scope.action_dim == 36


def test_observation_shape_matches_declared_dimension():
    from selfheal.coc.observation import augment_with_prior, base_observation, observation_dim

    _net, scope = _scope()
    obs = base_observation(scope)
    assert obs.shape == (observation_dim(18, with_prior=False),)
    scope.current_prior = np.zeros(scope.action_dim, dtype=np.float32)
    assert augment_with_prior(scope, obs).shape == (observation_dim(18, with_prior=True),)


def test_do_nothing_leaves_every_actuator_untouched():
    net, scope = _scope()
    before = [(s["tilt_deg"], s["tx_power_dbm"]) for s in net.sectors]
    OutageController(scope, DoNothingPolicy()).run()
    assert [(s["tilt_deg"], s["tx_power_dbm"]) for s in net.sectors] == before


def test_physics_prior_does_not_make_the_outage_worse():
    _net, scope = _scope()
    baseline = scope.baseline_report.victim_outage_rate_pct
    OutageController(scope, PhysicsPriorPolicy()).run()
    assert scope.prev_report.victim_outage_rate_pct <= baseline + 1e-9


def test_prior_only_touches_sectors_inside_its_scope():
    net, scope = _scope()
    outside = [i for i in range(len(net.sectors)) if i not in scope.neighbor_ids]
    before = [(net.sectors[i]["tilt_deg"], net.sectors[i]["tx_power_dbm"]) for i in outside]
    OutageController(scope, PhysicsPriorPolicy()).run()
    after = [(net.sectors[i]["tilt_deg"], net.sectors[i]["tx_power_dbm"]) for i in outside]
    assert before == after


# --------------------------------------------------------------- pipeline
def test_pipeline_runs_end_to_end(tmp_path):
    from selfheal.config import NetworkConfig, PipelineConfig, VizConfig
    from selfheal.pipeline import SelfHealingPipeline

    cfg = PipelineConfig(network=NetworkConfig(num_cells=57, num_ue=120, seed=3),
                         coc=COCConfig(max_steps=2), viz=VizConfig(grid_resolution=45))
    cfg.outdir = str(tmp_path)
    cfg.animate = True
    result = SelfHealingPipeline(cfg, verbose=False).run()

    assert result.detection["recall"] == 1.0
    assert "animation" in result.artifacts
    assert (tmp_path / "healing_animation.gif").exists()
    assert (tmp_path / "run_summary.json").exists()


def test_rule_based_router_maps_common_phrasings():
    from selfheal.agent.graph import rule_based_route

    assert rule_based_route("create a 19-site network with 500 UEs")["intent"] == "create_network"
    assert rule_based_route("check for any outages")["intent"] == "detect_outage"
    assert rule_based_route("what's the coverage")["intent"] == "get_status"
    assert rule_based_route("fail the site at sector 12")["intent"] == "inject_outage"
    assert rule_based_route("compensate the outage")["intent"] == "compensate_outage"
