# Model Document — On-Site Offer Selection Policy

*Structure follows US model-risk guidance (SR 11-7): purpose, data, methodology, performance, limitations,
controls, monitoring. Portfolio project on simulated data, not a production model.*

## 1. Purpose and use
Choose, for each visitor on the rate page, one of: no offer, 0.5-point rate discount, origination-fee waiver,
$150 cash bonus — to maximise expected net value (revenue on funded loans minus offer cost).
**Not for:** credit approval or pricing decisions (those are separate, regulated models); marketing-time offers
(evidence below shows they destroy value with the information available).

## 2. Data
| Item | Detail |
|---|---|
| Training log | 100,000 site visitors; offer chosen by the existing rule 70% of the time, uniformly at random 30%; logged propensities |
| Validation log | 60,000 visitors, same logging policy; used only to choose the safety margin and evaluate policies |
| Evaluation | 200,000 new visitors scored with the simulator's true response probabilities |
| Excluded inputs | protected attribute (audit only); hidden traits |

## 3. Methodology
- **Model:** LightGBM response model of P(funded | features, offer) (S-learner), priced with the known economics.
- **Decision:** make the offer with the largest predicted gain over no offer, only if that gain is at least the
  safety margin ($0, chosen by doubly robust off-policy evaluation over $0–80).
- **Alternatives considered:** T-learner (42% of oracle gain), DR-learner (35%), existing business rule (loses
  $17.5K per 1,000), any single offer to everyone (all lose value).

## 4. Performance
| Metric | Value |
|---|---|
| Net value vs. no offers | +$9.9K per 1,000 visitors (56% of the gain from perfect targeting) |
| Offer rate | 38% (discount 30%, cash bonus 8%, fee waiver ≈0%) |
| Off-policy estimate vs. truth (validation) | $261.5K vs. $260.6K per 1,000 |
| Randomised test, 200,000 per arm | +$9.8K (95% CI +$6.7K to +$13.0K) vs. true +$9.9K |

## 5. Limitations
- Simulated effects; magnitudes and the ranking of learners may not transfer.
- The DR estimator's accuracy depends on logged propensities; if the logging policy stops randomising, policies
  that deviate from it cannot be evaluated (stage-2 match rates were 53–59%).
- A single test of 50,000 visitors per arm missed the true effect; value metrics need large tests.
- Effects may drift (seasonality, rate environment, partner changes).

## 6. Controls
- Keep at least 10–30% randomised traffic so propensities stay known and off-policy evaluation stays possible.
- Hold out a no-offer control group in production to measure realised lift.
- Policy changes (margin, offer menu, features) require re-running the validation study and this document.
- Fairness audit before each release (see §7).

## 7. Monitoring
| Monitor | Cadence | Trigger |
|---|---|---|
| Realised lift vs. holdout | Monthly | CI excludes zero on the wrong side, or below half the forecast |
| Offer mix and offer rate | Weekly | shift > 10 points from launch |
| Offer and funding rates by protected group (audit data) | Monthly | offer-rate ratio outside 0.8–1.25, or funding gap widening |
| Off-policy estimate of the current policy on fresh randomised traffic | Monthly | moves outside the last interval |

## 8. Fairness audit at launch
Group 1 received offers 43.3% of the time vs. 35.5% (ratio 1.22) and discounts 34.2% vs. 28.2%; the funding gap
narrowed from 1.9 to 1.3 points. Removing the region feature (the strongest proxy) left the offer ratio at 1.19
with no loss of value. A full fair-lending review (legal, adverse-impact analysis on real data) is still required.
