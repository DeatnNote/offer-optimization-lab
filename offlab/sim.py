"""Simulated lending-marketplace funnel with known offer effects.

Two decision points:
  stage 1 (marketing time)  a pre-qualified customer receives a partner e-mail. Only sparse features are known:
                            credit band, acquisition channel, region, prior visit. The offer changes whether they
                            come to the site and finish the application.
  stage 2 (on site)         a customer who reached the rate page. Rich behaviour is now visible: requested amount,
                            income, debt-to-income, how many times they re-checked rates, time on site, whether
                            they opened the fee FAQ. The offer changes whether they accept and fund.

Offers (arms): 0 none, 1 0.5-point rate discount, 2 origination-fee waiver, 3 $150 cash bonus.
Each customer has hidden traits — price sensitivity, fee aversion, intent — that drive both who responds to
which offer and what they do on site, so stage-2 behaviour reveals what stage 1 can only guess.

Economics (paid only when a loan funds): revenue = 5% of the amount; costs — discount 0.75% of the amount
(interest given up), fee waiver 3% of the amount, cash bonus $150.

A protected attribute (`group`) is simulated for auditing only. It is never a model feature; it is correlated
with region and credit band, as real protected attributes are with proxies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

ARMS = ["none", "rate_discount", "fee_waiver", "cash_bonus"]
STAGE1_FEATURES = ["credit_band", "channel", "region", "prior_visit"]
STAGE2_FEATURES = STAGE1_FEATURES + ["amount_k", "income_k", "dti", "rate_checks", "minutes_on_site", "viewed_fee_faq", "mobile"]
REVENUE_RATE = 0.05


def population(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    region = rng.integers(0, 5, n)
    group = (rng.random(n) < np.array([0.15, 0.2, 0.3, 0.55, 0.6])[region]).astype(int)
    credit = np.clip(np.round(1.6 + rng.normal(0, 1.0, n) - 0.4 * group), 0, 3).astype(int)
    channel = rng.choice(3, n, p=[0.45, 0.35, 0.20])
    prior = (rng.random(n) < 0.25).astype(int)
    # hidden traits
    price_sens = rng.normal(0, 1, n) - 0.35 * (credit - 1.5)          # lower credit, more rate-sensitive
    fee_aversion = rng.normal(0, 1, n) + 0.4 * (channel == 1)         # partner B audience dislikes fees
    intent = rng.normal(0, 1, n) + 0.5 * prior
    income = np.exp(np.log(70) + 0.15 * credit + rng.normal(0, 0.45, n))  # $k
    amount = np.clip(np.exp(np.log(12) + 0.5 * np.log(income / 70) + 0.3 * intent + rng.normal(0, 0.5, n)), 2, 50)
    dti = np.clip(0.28 - 0.03 * credit + 0.002 * amount + rng.normal(0, 0.07, n), 0.02, 0.6)
    rate_checks = rng.poisson(np.exp(0.3 + 0.8 * price_sens))         # reveals price sensitivity
    minutes = np.exp(1.5 + 0.5 * intent + rng.normal(0, 0.3, n))       # reveals intent
    fee_faq = (rng.random(n) < expit(-0.5 + 2.0 * fee_aversion)).astype(int)  # reveals fee aversion
    mobile = (rng.random(n) < 0.55).astype(int)
    return pd.DataFrame({"credit_band": credit, "channel": channel, "region": region, "prior_visit": prior,
                         "amount_k": amount, "income_k": income, "dti": dti, "rate_checks": rate_checks,
                         "minutes_on_site": minutes, "viewed_fee_faq": fee_faq, "mobile": mobile,
                         "group": group, "_price_sens": price_sens, "_fee_aversion": fee_aversion, "_intent": intent})


def _effects(df: pd.DataFrame, stage: int) -> np.ndarray:
    """Logit-scale effect of each arm vs none, shape (n, 4)."""
    ps, fa, it = df._price_sens.values, df._fee_aversion.values, df._intent.values
    low_inc = (df.income_k.values < 55).astype(float)
    top_credit = (df.credit_band.values == 3).astype(float)
    scale = 0.8 if stage == 1 else 1.0  # an e-mail offer moves people a little less than an on-page offer
    e = np.zeros((len(df), 4))
    e[:, 1] = scale * (0.10 + 0.45 * ps - 0.10 * it)
    e[:, 2] = scale * (0.05 + 0.55 * fa)
    e[:, 3] = scale * (0.15 + 0.45 * low_inc - 0.35 * top_credit - 0.05 * it)  # cash bonus looks gimmicky to prime borrowers
    return e


def base_logit(df: pd.DataFrame, stage: int) -> np.ndarray:
    z = -1.6 + 0.8 * df._intent.values + 0.25 * df.credit_band.values - 2.0 * (df.dti.values - 0.25) + \
        np.array([0.1, -0.1, -0.3])[df.channel.values]
    return z - (1.2 if stage == 1 else 0.0)  # far fewer e-mail recipients fund than site visitors


def true_prob(df: pd.DataFrame, stage: int) -> np.ndarray:
    """P(funded | arm), shape (n, 4)."""
    return expit(base_logit(df, stage)[:, None] + _effects(df, stage))


def offer_cost(df: pd.DataFrame) -> np.ndarray:
    """Cost of each arm if the loan funds ($), shape (n, 4)."""
    a = df.amount_k.values * 1000
    return np.column_stack([np.zeros(len(df)), 0.0075 * a, 0.03 * a, np.full(len(df), 150.0)])


def revenue(df: pd.DataFrame) -> np.ndarray:
    return REVENUE_RATE * df.amount_k.values * 1000


def true_value(df: pd.DataFrame, stage: int) -> np.ndarray:
    """Expected net value of each arm per customer ($), shape (n, 4)."""
    return true_prob(df, stage) * (revenue(df)[:, None] - offer_cost(df))


def business_rule(df: pd.DataFrame) -> np.ndarray:
    return np.where((df.amount_k.values > 25) & (df.viewed_fee_faq.values == 1), 2,
                    np.where(df.rate_checks.values >= 3, 1, 0))


def logging_policy(df: pd.DataFrame, stage: int, rng) -> np.ndarray:
    """Propensities of the historical policy, shape (n, 4).
    Stage 1: a uniform randomised test. Stage 2: a business rule (fee waiver for large loans whose borrower opened the
    fee FAQ, discount for borrowers who re-checked rates 3+ times, else nothing) followed 70% of the time, uniform 30%."""
    n = len(df)
    if stage == 1:
        return np.full((n, 4), 0.25)
    rule = business_rule(df)
    p = np.full((n, 4), 0.3 / 4)
    p[np.arange(n), rule] += 0.7
    return p


def log_data(n: int, stage: int, seed: int) -> pd.DataFrame:
    """Historical log: features, arm shown, propensity, funded outcome, realised net value."""
    rng = np.random.default_rng(seed + 7)
    df = population(n, seed)
    prop = logging_policy(df, stage, rng)
    arm = np.array([rng.choice(4, p=p) for p in prop])
    p = true_prob(df, stage)[np.arange(n), arm]
    y = (rng.random(n) < p).astype(int)
    df["arm"], df["propensity"], df["funded"] = arm, prop[np.arange(n), arm], y
    df["net_value"] = y * (revenue(df) - offer_cost(df)[np.arange(n), arm])
    for k in range(4):
        df[f"prop_{k}"] = prop[:, k]
    return df
