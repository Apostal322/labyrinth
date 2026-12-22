"""Evaluation of localization systems on stored trajectories (Phase V, protocol section 7)."""

import numpy as np
import pytest
import torch

from labyrinth.pomdp import data as D
from labyrinth.pomdp import evaluate as E
from labyrinth.pomdp.estimators import BeamSlam, DeadReckoning
from labyrinth.pomdp.nbn import NBN

BEAM = {"beam": 16, "radius": 40}


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("v5eval")
    D.build_set("val", root=root, limit=3, steps=80)
    return D.load_set("val", root=root)


def sharp(outcomes: np.ndarray) -> np.ndarray:
    """Log-probabilities that put (almost) all mass on the given outcomes."""
    lp = np.full((*outcomes.shape, 3), -20.0)
    np.put_along_axis(lp, np.maximum(outcomes, 0)[..., None].astype(np.int64), 0.0, axis=-1)
    return lp


def test_offline_tracking_equals_the_online_dead_reckoning_estimator(tiny):
    for i in range(len(tiny["view"])):
        act, moved = tiny["prev_action"][i].astype(np.int64), tiny["moved"][i]
        cells = E.track(act, E.reported_outcomes(act, moved))
        online, _ = E.run_stepper(DeadReckoning(), tiny["view"][i], act, moved)
        assert (cells == online).all()


def test_true_outcomes_give_a_perfect_track_and_reported_ones_do_not(tiny):
    sensor, motion = D.condition("nominal")
    truth = sharp(tiny["outcome"].astype(np.int64))
    nominal = sharp(tiny["nominal"].astype(np.int64))
    rows = E.evaluate_arrays(tiny, sensor, motion, {"oracle": truth, "nominal": nominal}, alphas=(1.0,), beam_models=("oracle",), beam=BEAM)
    s = E.summarize(rows)
    assert s.loc["nbn_track:oracle", "pair_f1"] == 1.0 and s.loc["nbn_track:oracle", "event_accuracy"] == 1.0
    assert s.loc["nbn_track:oracle", "false_alarm_rate"] == 0.0 and not s.loc["nbn_track:oracle", "catastrophic"]
    assert s.loc["nbn_track:nominal", "event_accuracy"] == 0.0 and s.loc["nbn_track:nominal", "false_alarm_rate"] == 0.0
    assert s.loc["nbn_track:nominal", "pair_f1"] < 1.0 and s.loc["dead_reckoning", "pair_f1"] < 1.0
    assert s.loc["nbn_beam:oracle:a1", "pair_f1"] > 0.99          # a sharp, correct prior steers the mapper onto the truth
    assert {"dead_reckoning", "two_frame", "beam_slam"} <= set(s.index)
    df_rows = {r["system"] for r in rows}
    assert len(rows) == len(df_rows) * len(tiny["view"])           # one row per system and trajectory
    assert all(0.0 <= r["pair_f1"] <= 1.0 for r in rows)


def test_learned_prior_changes_only_the_motion_term_of_the_mapper(tiny):
    sensor, motion = D.condition("nominal")
    i = 0
    act, moved, view = tiny["prev_action"][i].astype(np.int64), tiny["moved"][i], tiny["view"][i]
    a, _ = E.run_stepper(BeamSlam(sensor, motion, **BEAM), view, act, moved)
    b, _ = E.run_stepper(BeamSlam(sensor, motion, **BEAM), view, act, moved)
    assert (a == b).all()                                           # deterministic, and unchanged without a prior
    slam = BeamSlam(sensor, motion, **BEAM)
    slam.reset({"view": view[0], "moved": False})
    uniform = np.log(np.full(3, 1 / 3))
    for t in range(1, 40):
        slam.step(int(act[t]), {"view": view[t], "moved": bool(moved[t])}, prior_logp=uniform, alpha=0.5)
        assert len(slam.poses) <= slam.K and np.isfinite(slam.logw).all() and slam.logw.max() == 0
    wrong = sharp((tiny["outcome"][i].astype(np.int64) + 1) % 3)    # a confidently wrong prior is followed, not ignored
    c, _ = E.run_stepper(BeamSlam(sensor, motion, **BEAM), view, act, moved, prior=wrong, alpha=1.0)
    assert not (c == a).all()


def test_calibration_error_on_known_cases(tiny):
    y = tiny["outcome"].astype(np.int64)
    perfect = E.ece(sharp(y), y)
    assert perfect["ece"] < 1e-6 and perfect["accuracy"] == 1.0
    uniform = E.ece(np.log(np.full((*y.shape, 3), 1 / 3)), y)
    assert abs(uniform["mean_confidence"] - 1 / 3) < 1e-9 and abs(uniform["ece"] - abs(uniform["accuracy"] - 1 / 3)) < 1e-9
    overconfident = E.ece(sharp(np.zeros_like(y)), y)              # always "nothing happened", with full confidence
    assert overconfident["ece"] > 0.5


def test_history_controls_report_every_variant(tiny):
    torch.manual_seed(0)
    model = NBN(mode="gru", channels=8, embed=16, hidden=24)
    out = E.history_controls(model, tiny, n_queries=8)
    assert out["n_queries"] == 8 * len(tiny["view"]) and out["n_error_events"] > 0
    for name in ("full", "shuffled", "last_2", "last_8", "last_30"):
        assert 0.0 <= out[name]["error_event_accuracy"] <= 1.0 and 0.0 <= out[name]["clean_step_accuracy"] <= 1.0
