"""Off-policy evaluation: estimate a new policy's value per customer from a historical log.

  ips    inverse propensity scoring: average of value x 1[logged arm == policy arm] / propensity
  snips  self-normalised IPS (divides by the average weight instead of n)
  dm     direct method: average of an outcome model's prediction for the policy's arm
  dr     doubly robust: direct method plus the IPS-weighted residual (unbiased if either part is right)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold

from .learners import GBM, K


def outcome_model(log: pd.DataFrame, feats, folds=5, seed=0) -> np.ndarray:
    """Cross-fitted predictions of net value for every arm, shape (n, K)."""
    mu = np.zeros((len(log), K))
    for tr, te in KFold(folds, shuffle=True, random_state=seed).split(log):
        lt = log.iloc[tr]
        for k in range(K):
            s = lt.arm.values == k
            mu[te, k] = lgb.LGBMRegressor(**GBM, random_state=seed + k).fit(lt.loc[s, feats], lt.net_value.values[s]).predict(log.iloc[te][feats])
    return mu


def evaluate(log: pd.DataFrame, policy_arm: np.ndarray, mu: np.ndarray, reps: int = 300, seed: int = 0) -> dict:
    y, a, p = log.net_value.values, log.arm.values, log.propensity.values
    match = (a == policy_arm).astype(float)
    w = match / p
    dm_i = mu[np.arange(len(log)), policy_arm]
    resid = y - mu[np.arange(len(log)), a]
    ips_i, dr_i = w * y, dm_i + w * resid
    rng = np.random.default_rng(seed)
    out = {"ips": float(ips_i.mean()), "snips": float((w * y).sum() / w.sum()), "dm": float(dm_i.mean()), "dr": float(dr_i.mean()),
           "match_rate": float(match.mean())}
    boots = {"ips": [], "dr": []}
    for _ in range(reps):
        i = rng.integers(0, len(log), len(log))
        boots["ips"].append(ips_i[i].mean()); boots["dr"].append(dr_i[i].mean())
    for k, v in boots.items():
        if not v:
            continue
        out[f"{k}_ci"] = [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
    return out
