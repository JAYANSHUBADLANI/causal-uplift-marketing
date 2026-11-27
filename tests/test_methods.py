"""Unit tests on small synthetic data, so they run without the Hillstrom download."""
import numpy as np
import pandas as pd
import pytest

from src.observational import ipw_hajek, stabilised_weights
from src.policy import compute_profit_curve, split_half_profit
from src.rct_analysis import smd, welch
from src.uplift.meta_learners import ClassTransformation, SLearner, TLearner
from src.uplift.qini import qini_coefficient, qini_curve, uplift_at_k


def make_rct(n=4000, seed=0):
    """Randomised data where only x0 > 0 responds to treatment (+30pp)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    w = rng.integers(0, 2, n)
    tau = np.where(X[:, 0] > 0, 0.30, 0.0)
    y = (rng.random(n) < 0.10 + tau * w).astype(int)
    return X, w, y, tau


def test_qini_curve_endpoints():
    X, w, y, tau = make_rct()
    frac, q = qini_curve(y, w, tau)
    assert frac[0] == 0 and q[0] == 0 and frac[-1] == 1
    expected_end = y[w == 1].sum() - y[w == 0].sum() * (w == 1).sum() / (w == 0).sum()
    assert q[-1] == pytest.approx(expected_end)


def test_true_effect_ranks_above_random():
    X, w, y, tau = make_rct()
    rng = np.random.default_rng(1)
    assert qini_coefficient(y, w, tau) > 50
    assert abs(qini_coefficient(y, w, rng.random(len(y)))) < 50


def test_uplift_at_k_finds_responders():
    X, w, y, tau = make_rct()
    # top half by true effect is exactly the responders: uplift near +0.30
    assert uplift_at_k(y, w, tau, 0.5) == pytest.approx(0.30, abs=0.05)


@pytest.mark.parametrize("learner", [SLearner, TLearner, ClassTransformation])
def test_meta_learners_recover_heterogeneity(learner):
    X, w, y, tau = make_rct(n=6000)
    pred = learner().fit(X, w, y).predict_uplift(X)
    assert pred[tau > 0].mean() - pred[tau == 0].mean() > 0.15


def test_class_transformation_rejects_unbalanced():
    X, w, y, _ = make_rct()
    w = (np.random.default_rng(2).random(len(w)) < 0.8).astype(int)
    with pytest.raises(ValueError):
        ClassTransformation().fit(X, w, y)


def test_profit_curve_blanket_equals_difference_in_means():
    X, w, y, tau = make_rct()
    scores = pd.DataFrame({"uplift_score": tau, "W": w, "conversion": y})
    curve = compute_profit_curve(scores, margin=10.0, cost=0.5)
    inc = y[w == 1].mean() - y[w == 0].mean()
    assert curve["inc_conv_rate"].iloc[-1] == pytest.approx(inc)
    assert curve["profit_topk"].iloc[-1] == pytest.approx(len(y) * (inc * 10 - 0.5))
    # random targeting is a straight line from 0 to blanket
    assert curve["profit_random"].iloc[49] == pytest.approx(curve["profit_topk"].iloc[-1] / 2)


def test_split_half_is_not_above_in_sample_peak():
    X, w, y, tau = make_rct()
    noisy = tau + np.random.default_rng(3).normal(0, 0.2, len(tau))
    scores = pd.DataFrame({"uplift_score": noisy, "W": w, "conversion": y})
    curve = compute_profit_curve(scores, margin=10.0, cost=0.5)
    out = split_half_profit(scores, margin=10.0, cost=0.5, n_reps=40)
    assert out["median_profit"] <= curve["profit_topk"].max()
    assert 0 <= out["share_positive"] <= 1


def test_ipw_with_equal_weights_is_difference_in_means():
    X, w, y, _ = make_rct()
    est = ipw_hajek(y.astype(float), w, np.ones(len(y)))
    assert est == pytest.approx(y[w == 1].mean() - y[w == 0].mean())


def test_stabilised_weights_at_true_constant_propensity_are_one():
    w = np.array([1, 0, 1, 0])
    sw = stabilised_weights(w, np.full(4, 0.5))
    assert np.allclose(sw, 1.0)


def test_smd_and_welch():
    a = pd.Series([1.0, 2.0, 3.0])
    assert smd(a, a) == 0.0
    rng = np.random.default_rng(4)
    res = welch(rng.normal(1, 1, 500), rng.normal(0, 1, 500))
    assert res["ci_lo"] < 1 < res["ci_hi"] and res["p"] < 1e-6
