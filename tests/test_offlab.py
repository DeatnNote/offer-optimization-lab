import numpy as np
import pandas as pd
import pytest

from offlab.learners import LEARNERS, choose, econ
from offlab.ope import evaluate
from offlab.sim import (STAGE1_FEATURES, STAGE2_FEATURES, business_rule, log_data, logging_policy, population,
                        true_prob, true_value)


def test_protected_attribute_is_never_a_feature():
    assert "group" not in STAGE1_FEATURES and "group" not in STAGE2_FEATURES
    assert not any(f.startswith("_") for f in STAGE2_FEATURES)  # hidden traits stay hidden


def test_effects_follow_the_hidden_traits():
    d = population(50_000, 1)
    P = true_prob(d, 2)
    hi = d._price_sens > 1
    lo = d._price_sens < -1
    assert (P[hi, 1] - P[hi, 0]).mean() > (P[lo, 1] - P[lo, 0]).mean()  # price-sensitive respond to discounts
    fa = d._fee_aversion > 1
    assert (P[fa, 2] - P[fa, 0]).mean() > (P[~fa, 2] - P[~fa, 0]).mean()


def test_stage2_reveals_more_than_stage1():
    d = population(50_000, 2)
    r2 = np.corrcoef(np.log1p(d.rate_checks), d._price_sens)[0, 1]
    r1 = abs(np.corrcoef(d.credit_band, d._price_sens)[0, 1])
    assert r2 > 2 * r1


def test_logging_propensities():
    d = population(5_000, 3)
    for st in (1, 2):
        p = logging_policy(d, st, None)
        np.testing.assert_allclose(p.sum(1), 1.0)
    p2 = logging_policy(d, 2, None)
    assert np.allclose(p2[np.arange(len(d)), business_rule(d)], 0.775)


def test_choose_respects_margin():
    v = np.array([[10.0, 12.0, 0.0, 30.0], [10.0, 14.0, 0.0, 9.0]])
    assert choose(v, 0).tolist() == [3, 1]
    assert choose(v, 5).tolist() == [3, 0]  # gain of 4 does not clear a 5-dollar margin


def test_economics():
    rev, cost = econ(np.array([10.0]))
    assert rev[0] == pytest.approx(500) and cost[0].tolist() == pytest.approx([0, 75, 300, 150])


def test_ips_is_unbiased_under_known_propensities():
    rng = np.random.default_rng(0)
    errs = []
    for s in range(8):
        log = log_data(20_000, 2, seed=100 + s)
        pol = np.ones(len(log), int)  # everyone gets the discount
        truth = true_value(log, 2)[:, 1].mean()
        est = evaluate(log, pol, np.zeros((len(log), 4)), reps=0)["ips"]
        errs.append(est - truth)
    assert abs(np.mean(errs)) < 3 * np.std(errs) / np.sqrt(len(errs)) + 2.0


def test_dr_is_exact_with_a_perfect_outcome_model():
    log = log_data(10_000, 2, seed=5)
    mu = true_value(log, 2)
    pol = business_rule(log)
    est = evaluate(log, pol, mu, reps=0)
    truth = mu[np.arange(len(log)), pol].mean()
    assert abs(est["dm"] - truth) < 1e-9
    assert abs(est["dr"] - truth) < 0.05 * truth  # residual term is mean-zero noise


def test_response_model_beats_no_offer_on_site():
    log = log_data(40_000, 2, seed=12)
    test = population(40_000, 99)
    V = true_value(test, 2)
    m = LEARNERS["response_model"]().fit(log, STAGE2_FEATURES)
    a = choose(m.value(test), 0)
    assert V[np.arange(len(V)), a].mean() > V[:, 0].mean()
