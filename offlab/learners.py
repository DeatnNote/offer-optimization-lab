"""Offer-choice learners. Each returns predicted net value ($) of every arm for every customer. The policy
makes an offer only when its predicted gain over no offer clears a safety margin (chosen on held-out data),
because picking the arm with the highest *noisy* estimate systematically over-offers (the winner's curse).

  response (S-learner)  one LightGBM model of P(funded) with the arm as a feature, times net revenue
  t_learner             one P(funded) model per arm, times net revenue
  dr_learner            doubly robust learner on P(funded): cross-fitted outcome models plus inverse-propensity
                        corrections; each arm's uplift is regressed on the features, then priced
Revenue and cost depend on the loan amount, which is unknown at marketing time; stage 1 uses a model of the amount
from the marketing-time features (fitted on past applications).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold

from .sim import REVENUE_RATE

K = 4
GBM = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50, subsample=0.8,
           subsample_freq=1, colsample_bytree=0.8, verbose=-1)
# Effect (uplift) models see much noisier targets than outcome models, so they get far stronger regularisation.
GBM_EFFECT = dict(n_estimators=150, learning_rate=0.05, num_leaves=7, min_child_samples=400, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1)


def econ(amount_k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = amount_k * 1000
    rev = REVENUE_RATE * a
    cost = np.column_stack([np.zeros_like(a), 0.0075 * a, 0.03 * a, np.full_like(a, 150.0)])
    return rev, cost


class AmountModel:
    """Predicts loan amount from whatever features are available (exact when amount is a feature)."""

    def fit(self, df, feats):
        self.feats = feats
        self.direct = "amount_k" in feats
        if not self.direct:
            self.m = lgb.LGBMRegressor(**GBM, random_state=0).fit(df[feats], np.log(df.amount_k))
        return self

    def predict(self, df):
        return df.amount_k.values if self.direct else np.exp(self.m.predict(df[self.feats]))


class Response:
    name = "response_model"

    def fit(self, log, feats, seed=0):
        self.feats = feats
        X = pd.concat([log[feats], pd.get_dummies(log.arm, prefix="arm").astype(float).reindex(columns=[f"arm_{k}" for k in range(K)], fill_value=0)], axis=1)
        self.m = lgb.LGBMClassifier(**GBM, random_state=seed).fit(X, log.funded)
        self.amt = AmountModel().fit(log, feats)
        return self

    def prob(self, df):
        out = np.zeros((len(df), K))
        for k in range(K):
            A = np.zeros((len(df), K)); A[:, k] = 1
            X = pd.concat([df[self.feats].reset_index(drop=True), pd.DataFrame(A, columns=[f"arm_{j}" for j in range(K)])], axis=1)
            out[:, k] = self.m.predict_proba(X)[:, 1]
        return out

    def value(self, df):
        rev, cost = econ(self.amt.predict(df))
        return self.prob(df) * (rev[:, None] - cost)


class TLearner(Response):
    name = "t_learner"

    def fit(self, log, feats, seed=0):
        self.feats = feats
        self.ms = [lgb.LGBMClassifier(**GBM_EFFECT, random_state=seed + k).fit(log.loc[log.arm == k, feats], log.funded[log.arm == k])
                   for k in range(K)]
        self.amt = AmountModel().fit(log, feats)
        return self

    def prob(self, df):
        return np.column_stack([m.predict_proba(df[self.feats])[:, 1] for m in self.ms])


class DRLearner(Response):
    """Doubly robust learner on P(funded): cross-fitted per-arm outcome models plus inverse-propensity corrections
    give an unbiased pseudo-outcome per arm; regressing (pseudo-outcome of arm k - of no offer) on the features gives
    each arm's uplift in funding probability, which is then priced with the loan economics."""
    name = "dr_learner"

    def fit(self, log, feats, seed=0, folds=5):
        self.feats = feats
        n = len(log)
        y, arm = log.funded.values.astype(float), log.arm.values
        prop = log[[f"prop_{k}" for k in range(K)]].values
        mu = np.zeros((n, K))
        for tr, te in KFold(folds, shuffle=True, random_state=seed).split(log):
            lt = log.iloc[tr]
            for k in range(K):
                s = lt.arm.values == k
                mu[te, k] = lgb.LGBMClassifier(**GBM, random_state=seed + k).fit(
                    lt.loc[s, feats], lt.funded.values[s]).predict_proba(log.iloc[te][feats])[:, 1]
        gamma = mu.copy()
        for k in range(K):
            hit = arm == k
            gamma[hit, k] += (y[hit] - mu[hit, k]) / prop[hit, k]
        self.base = lgb.LGBMClassifier(**GBM, random_state=seed).fit(log.loc[arm == 0, feats], y[arm == 0])
        self.uplift = [lgb.LGBMRegressor(**GBM_EFFECT, random_state=seed + 10 + k).fit(log[feats], gamma[:, k] - gamma[:, 0])
                       for k in range(1, K)]
        self.amt = AmountModel().fit(log, feats)
        return self

    def prob(self, df):
        b = self.base.predict_proba(df[self.feats])[:, 1]
        return np.clip(np.column_stack([b] + [b + m.predict(df[self.feats]) for m in self.uplift]), 0, 1)


LEARNERS = {"response_model": Response, "t_learner": TLearner, "dr_learner": DRLearner}


def choose(values: np.ndarray, margin: float = 0.0) -> np.ndarray:
    """Best arm, but only switch away from 'no offer' if the predicted gain is at least `margin` dollars."""
    gain = values[:, 1:] - values[:, [0]]
    best = gain.argmax(1)
    return np.where(gain[np.arange(len(gain)), best] >= margin, best + 1, 0)
