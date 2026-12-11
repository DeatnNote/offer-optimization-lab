# Offer Optimization Lab — Causal ML for Partner Offers Across a Lending Funnel

Which offer, if any, should each prospective borrower get — and is it worth deciding at marketing time, or
waiting until they are on the site? This lab answers that with causal machine learning, off-policy evaluation,
a randomised test and a fairness audit, all scored against **known true effects**.

**Simulated, with known truth.** A lending-marketplace funnel with 4 offers — none, 0.5-point rate discount,
origination-fee waiver, $150 cash bonus — whose effect on funding depends on hidden traits (price sensitivity,
fee aversion, intent). Economics are paid only on funded loans: revenue 5% of the amount; costs 0.75% of the
amount (discount), 3% (fee waiver), $150 (bonus). A protected attribute is simulated for auditing only and is
never a model input. Not Upstart data.

| Decision point | What is known | Historical log |
|---|---|---|
| **Stage 1 — marketing e-mail** | credit band, channel, region, prior visit | 150,000 customers, uniform random test |
| **Stage 2 — rate page** | + amount, income, DTI, rate re-checks, time on site, fee-FAQ views, device | 100,000 visitors, existing business rule 70% / random 30% |

Every policy is trained on the log, its safety margin is chosen by **off-policy evaluation on a separate
60,000-customer validation log**, and it is then scored by its true expected value on 200,000 new customers.

## Results

![policies](results/policy_value.png)

**On site (stage 2):** perfect targeting would add **$17.8K per 1,000 visitors** (+7.2%) over making no offers.

| Policy | Net value vs. no offers (per 1,000 visitors) | Share of oracle gain | Offer rate |
|---|---|---|---|
| Fee waiver to everyone | −$137.8K | — | 100% |
| Rate discount to everyone | −$30.2K | — | 100% |
| Cash bonus to everyone | −$25.9K | — | 100% |
| **Existing business rule** | **−$17.5K** | — | 34% |
| DR-learner policy | +$6.3K | 35% | 51% |
| T-learner policy | +$7.6K | 42% | 27% |
| **Response-model (S-learner) policy** | **+$9.9K** | **56%** | 38% |

- **The business rule already in production loses money** ($17.5K per 1,000 visitors): it gives fee waivers to
  large loans (8% of visitors), and at 3% of the amount a waiver almost never pays for itself.
- **The simplest learner won.** With a non-uniform historical policy, the doubly robust learner's inverse-propensity
  weights (up to 13x) made its effect estimates noisy; the response model's shrinkage was worth more than DR's
  unbiasedness. All three needed strong regularisation — the first version of every learner did *worse* than
  making no offers.

**At marketing time (stage 1), the right answer is almost no offers.**

![margins](results/margin_curves.png)

Without a safety margin, every learner destroyed value (−8% to −12% of the possible gain), because the sparse
marketing-time features cannot tell who will respond, and picking the best *noisy* estimate systematically
over-offers. Off-policy evaluation on the validation log chose a $20 margin, which cut offers to 0.2% of
recipients and avoided the loss.

**What waiting for on-site data is worth.** On the same stage-2 visitors, policies restricted to marketing-time
features captured nothing (the response and T-learner policies, at the margin OPE chose, made no offers; the DR
policy lost 12% of the gain). With on-site features: +$9.9K per 1,000 visitors. Offers belong on the rate page.

**Off-policy evaluation, checked against the truth** (7 candidate policies, stage-2 validation log):

![ope](results/ope_vs_truth.png)

| Estimator | Mean absolute error ($ per 1,000) |
|---|---|
| IPS | 3,098 |
| Self-normalised IPS | 2,596 |
| Direct method | 3,266 |
| **Doubly robust** | **2,455** |

Doubly robust 95% intervals covered the true value for **7 of 7** policies and ranked the true best policy first.
IPS overstated the T-learner policy ($267.0K vs. true $258.4K). On stage 1, DR preferred the response-model policy
over no offers by a margin of $1 per 1,000 — effectively a tie, as it is in truth.

**Randomised test of the chosen policy vs. no offers:**

| Visitors per arm | Estimated lift (per 1,000) | 95% CI | True lift | Power |
|---|---|---|---|---|
| 50,000 | +$5.6K | −$0.7K to +$11.9K | +$9.8K | 87% |
| 200,000 | +$9.8K | +$6.7K to +$13.0K | +$9.9K | ~100% |

The 50,000-per-arm test **missed** a real effect despite 87% power — the unlucky 13% — which is why the power
calculation, and not a single test's p-value, should set the test size for a value metric this noisy.

**Fairness audit** (protected group never used as a feature; it is correlated with region and credit band):

| | Group 0 | Group 1 |
|---|---|---|
| Any offer (chosen policy) | 35.5% | 43.3% |
| Rate discount | 28.2% | 34.2% |
| Funding probability, no offers → policy | 26.4% → 29.0% | 24.5% → 27.7% |

The policy offers group 1 more often (lower credit bands are more price-sensitive), and the funding-rate gap
narrows from 1.9 to 1.3 points. Removing region — the strongest proxy for the group — changed almost nothing
(offer ratio 1.22 → 1.19) and cost no value. This audit is a starting point, not a fair-lending review: a real
one needs legal input, adverse-impact testing on approvals and pricing, and real applicant data.

## Layout
```
offlab/
  sim.py       funnel, hidden traits, offer effects, economics, logging policies, protected attribute
  learners.py  response model (S-learner), T-learner, DR-learner; margin-based offer choice
  ope.py       IPS, self-normalised IPS, direct method, doubly robust, with bootstrap intervals
  study.py     both stages, margin selection by OPE, value of information, A/B test, fairness -> results/study.json
  report.py    figures
docs/MODEL_DOC.md   model document for model-risk review
tests/       effect directions, information gap, propensities, margin rule, IPS unbiasedness, DR exactness
```

## Run
```bash
pip install -r requirements.txt
python -m offlab.study    # ~3 min
python -m offlab.report
pytest -q
```

## Limits
- One simulated funnel; real offer effects are smaller, drift over time and interact with partner terms.
- Policies are greedy per customer; there is no budget constraint, no inventory of partner offers and no
  exploration (bandit) strategy for collecting better data.
- Stage-1 and stage-2 decisions are studied separately; a real system would decide them jointly.
