"""End-to-end study -> results/study.json

For each stage: learn offer policies on a training log, pick each policy's safety margin by off-policy evaluation
(doubly robust) on a separate validation log, then score every policy by its TRUE expected value on a fresh
population (known from the simulator). Also: how accurate the off-policy estimates were, what the on-site
information is worth, a simulated A/B test of the chosen policy, and a fairness audit.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .learners import LEARNERS, choose
from .ope import evaluate, outcome_model
from .sim import ARMS, STAGE1_FEATURES, STAGE2_FEATURES, business_rule, log_data, population, true_prob, true_value, offer_cost, revenue

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MARGINS = [0, 5, 10, 20, 40, 80]
N_TRAIN = {1: 150_000, 2: 100_000}


def per1k(x):
    return float(x * 1000)


def true_policy_value(V, arm):
    return float(V[np.arange(len(V)), arm].mean())


def fairness(test, arm, stage):
    P = true_prob(test, stage)
    out = {}
    for g in (0, 1):
        m = test.group.values == g
        a = arm[m]
        out[f"group_{g}"] = {"customers_share": float(m.mean()), "any_offer_rate": float((a > 0).mean()),
                             "rate_discount_rate": float((a == 1).mean()), "cash_bonus_rate": float((a == 3).mean()),
                             "funding_prob": float(P[m][np.arange(m.sum()), a].mean()),
                             "funding_prob_no_offers": float(P[m, 0].mean())}
    out["any_offer_ratio_g1_over_g0"] = out["group_1"]["any_offer_rate"] / max(out["group_0"]["any_offer_rate"], 1e-9)
    out["discount_ratio_g1_over_g0"] = out["group_1"]["rate_discount_rate"] / max(out["group_0"]["rate_discount_rate"], 1e-9)
    return out


def stage_study(stage, feats, t0, label):
    train = log_data(N_TRAIN[stage], stage, seed=10 + stage)
    valid = log_data(60_000, stage, seed=20 + stage)
    test = population(200_000, seed=99)
    V = true_value(test, stage)
    none, oracle = true_policy_value(V, np.zeros(len(V), int)), float(V.max(1).mean())
    share = lambda v: (v - none) / (oracle - none)
    res = {"features": feats, "train_log": len(train), "valid_log": len(valid),
           "value_per_1k": {"no_offer": per1k(none), "oracle": per1k(oracle)},
           "oracle_gain_pct": float((oracle - none) / none * 100)}
    for k, name in enumerate(ARMS[1:], start=1):
        v = true_policy_value(V, np.full(len(V), k))
        res["value_per_1k"][f"everyone_{name}"] = per1k(v)
    if stage == 2:
        res["value_per_1k"]["business_rule"] = per1k(true_policy_value(V, business_rule(test)))
    mu_valid = outcome_model(valid, feats)
    policies, models = {}, {}
    for name, L in LEARNERS.items():
        m = L().fit(train, feats)
        models[name] = m
        vals_valid = m.value(valid)
        vals_test = m.value(test)
        grid = []
        for mg in MARGINS:
            est = evaluate(valid, choose(vals_valid, mg), mu_valid, reps=0)["dr"]
            true_v = true_policy_value(V, choose(vals_test, mg))
            grid.append({"margin": mg, "ope_dr_per_1k": per1k(est), "true_per_1k": per1k(true_v), "share_of_oracle_gain": share(true_v)})
        best = max(grid, key=lambda r: r["ope_dr_per_1k"])
        arm = choose(vals_test, best["margin"])
        policies[name] = {"chosen_margin": best["margin"], "true_value_per_1k": best["true_per_1k"],
                          "share_of_oracle_gain": best["share_of_oracle_gain"], "offer_rate": float((arm > 0).mean()),
                          "arm_mix": {ARMS[k]: float((arm == k).mean()) for k in range(4)},
                          "margin_grid": grid,
                          "share_with_no_margin": grid[0]["share_of_oracle_gain"],
                          "best_margin_in_hindsight": max(grid, key=lambda r: r["true_per_1k"])["margin"]}
        print(f"[{time.time()-t0:4.0f}s] {label} {name}: share {best['share_of_oracle_gain']:+.3f} (margin {best['margin']})", flush=True)
    res["policies"] = policies
    res["_models"] = models
    res["_test"] = test
    res["_valid"] = valid
    res["_mu_valid"] = mu_valid
    return res


def ope_accuracy(stage_res, stage):
    """How well each estimator recovers the true value of several candidate policies on the validation log."""
    valid, mu = stage_res["_valid"], stage_res["_mu_valid"]
    Vv = true_value(valid, stage)
    cands = {"no_offer": np.zeros(len(valid), int), "everyone_rate_discount": np.ones(len(valid), int),
             "everyone_cash_bonus": np.full(len(valid), 3)}
    if stage == 2:
        cands["business_rule"] = business_rule(valid)
    for name, m in stage_res["_models"].items():
        cands[name] = choose(m.value(valid), stage_res["policies"][name]["chosen_margin"])
    rows = {}
    for name, arm in cands.items():
        e = evaluate(valid, arm, mu, reps=300)
        e = {k: (per1k(v) if isinstance(v, float) and k != "match_rate" else ([per1k(x) for x in v] if isinstance(v, list) else v)) for k, v in e.items()}
        e["true"] = per1k(true_policy_value(Vv, arm))
        rows[name] = e
    errs = {k: float(np.mean([abs(r[k] - r["true"]) for r in rows.values()])) for k in ("ips", "snips", "dm", "dr")}
    cover = float(np.mean([r["dr_ci"][0] <= r["true"] <= r["dr_ci"][1] for r in rows.values()]))
    order_true = sorted(rows, key=lambda k: -rows[k]["true"])
    order_dr = sorted(rows, key=lambda k: -rows[k]["dr"])
    return {"policies": rows, "mean_abs_error_per_1k": errs, "dr_ci_coverage": cover,
            "best_by_truth": order_true[0], "best_by_dr": order_dr[0], "ranking_truth": order_true, "ranking_dr": order_dr}


def ab_test(stage_res, stage, name, n_per_arm=50_000, seed=5):
    """Randomised test of the chosen policy vs no offers on fresh site visitors (outcomes drawn from the simulator)."""
    rng = np.random.default_rng(seed)
    pop = population(2 * n_per_arm, seed=1234)
    m = stage_res["_models"][name]
    arm_policy = choose(m.value(pop), stage_res["policies"][name]["chosen_margin"])
    treat = rng.permutation(len(pop)) < n_per_arm
    arm = np.where(treat, arm_policy, 0)
    P = true_prob(pop, stage)[np.arange(len(pop)), arm]
    y = rng.random(len(pop)) < P
    val = y * (revenue(pop) - offer_cost(pop)[np.arange(len(pop)), arm])
    diff = val[treat].mean() - val[~treat].mean()
    se = np.sqrt(val[treat].var(ddof=1) / treat.sum() + val[~treat].var(ddof=1) / (~treat).sum())
    V = true_value(pop, stage)
    true_diff = V[np.arange(len(pop)), arm_policy].mean() - V[:, 0].mean()
    # power to detect the true lift at this size, alpha 0.05 two-sided
    from scipy.stats import norm
    power = float(norm.cdf(abs(true_diff) / se - 1.96))
    return {"policy": name, "visitors_per_arm": n_per_arm, "estimated_lift_per_1k": per1k(diff),
            "ci95_per_1k": [per1k(diff - 1.96 * se), per1k(diff + 1.96 * se)], "true_lift_per_1k": per1k(true_diff),
            "power": power, "funding_rate_treat": float(y[treat].mean()), "funding_rate_control": float(y[~treat].mean())}


def main():
    t0 = time.time()
    RES.mkdir(exist_ok=True)
    s1 = stage_study(1, STAGE1_FEATURES, t0, "stage1")
    s2 = stage_study(2, STAGE2_FEATURES, t0, "stage2")
    s2_sparse = stage_study(2, STAGE1_FEATURES, t0, "stage2-sparse")
    out = {"stage1_marketing": s1, "stage2_on_site": s2, "stage2_with_marketing_features_only": s2_sparse}
    out["ope_stage2"] = ope_accuracy(s2, 2)
    out["ope_stage1"] = ope_accuracy(s1, 1)
    print(f"[{time.time()-t0:4.0f}s] ope done", flush=True)
    best2 = max(s2["policies"], key=lambda k: s2["policies"][k]["true_value_per_1k"])
    chosen = out["ope_stage2"]["best_by_dr"] if out["ope_stage2"]["best_by_dr"] in s2["policies"] else best2
    out["ab_test_stage2"] = ab_test(s2, 2, chosen)
    out["ab_test_stage2_large"] = ab_test(s2, 2, chosen, n_per_arm=200_000, seed=6)
    test = s2["_test"]
    fair = {}
    arm = choose(s2["_models"][chosen].value(test), s2["policies"][chosen]["chosen_margin"])
    fair["chosen_policy"] = fairness(test, arm, 2)
    # variant without the region feature (the strongest proxy for group)
    from .learners import LEARNERS as L
    feats_nr = [f for f in STAGE2_FEATURES if f != "region"]
    train = log_data(N_TRAIN[2], 2, seed=12)
    m_nr = L[chosen]().fit(train, feats_nr)
    arm_nr = choose(m_nr.value(test), s2["policies"][chosen]["chosen_margin"])
    V = true_value(test, 2)
    fair["without_region"] = fairness(test, arm_nr, 2)
    fair["without_region"]["true_value_per_1k"] = per1k(true_policy_value(V, arm_nr))
    fair["chosen_policy"]["true_value_per_1k"] = per1k(true_policy_value(V, arm))
    fair["oracle"] = fairness(test, V.argmax(1), 2)
    fair["policy"] = chosen
    out["fairness"] = fair
    for s in (s1, s2, s2_sparse):
        for k in ("_models", "_test", "_valid", "_mu_valid"):
            s.pop(k)
    (RES / "study.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"[{time.time()-t0:4.0f}s] done", flush=True)


if __name__ == "__main__":
    main()
