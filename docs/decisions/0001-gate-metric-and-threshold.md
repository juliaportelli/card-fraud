# ADR 0001: Gate metric and threshold

- **Status:** Accepted
- **Date:** 16 December 2026
- **Decision owner:** Julia Portelli (model owner)
- **Evidence:** `evidence/gate_holdout.json`, `evidence/gate_random.json`,
  `evidence/card_overlap.json`, `evidence/training_manifest.json`; MLflow
  experiment `card_fraud_gate`, runs `95a0a10b9a5b4761931c2799a5a0bc58`
  (holdout), `767b46e44f9541f08be99146f5030c88` (random split) and
  `2f787b3b6a414f23a1e48fcae40fb383` (card overlap), all at commit `b26620f`

## Context

The CI gate (Session 05) decides whether a model may ship. It cannot say a
model is good, only that it is no worse than a threshold on data that was
frozen. Both the metric and the threshold are business choices, and they are
recorded here before any model is judged against them.

The frozen holdout is every labelled transaction of 2016: 932,762 rows,
2,448 fraud (0.26 %), fingerprint
`ad22f1c227f30f07bd1bbbad3a2ad52532cca0595b5199cce33187273b229b21`
(commit `05d5964`). The analysts can review 30 alerts a day, so the capacity
over 2016 is k = 10,980 alerts.

## Options considered

All numbers are on the 2016 holdout for the given model (base + velocity) and
the base-only model, from `evidence/gate_holdout.json`. They match Entry 1
exactly (precision at capacity 0.2008, recall 0.9007, AUPRC 0.7807).

| Metric | Given model | Base-only | No-skill baseline | What it would let through |
|---|---:|---:|---:|---|
| Accuracy at threshold 0.05 | 0.9982 | 0.9912 | 0.9974 (never alert) | A model that never alerts scores 0.9974. The base-only model, which catches 78 % of fraud at capacity, scores *lower* than doing nothing. Accuracy cannot see fraud at 0.26 %. Rejected. |
| ROC-AUC | 0.9941 | 0.9767 | 0.5 | Flattering and barely moves between models (the notebook's warning); it ranks the 99.7 % legitimate rows, not the top of the queue. Rejected. |
| AUPRC | 0.7807 | 0.6544 | 0.0026 | Measures the ranking at every cut-off, most of which the analysts never reach. It says nothing about where their capacity cuts. Reported, not gated. |
| Recall at capacity | 0.9007 | 0.7810 | 0.0118 | The share of fraud caught within capacity. At a fixed k it moves exactly with precision (below), so it would make the same decisions; it differs in what it reports. |
| **Precision at capacity (k = 10,980)** | **0.2008** | **0.1741** | **0.0026** | What the analysts experience: the share of the 30 cases a day that are fraud. |

Two properties of the chosen metric, found while running it:

- **It moves with recall.** At a fixed k, recall = precision × k / frauds, so
  gating on precision also protects recall.
- **It has a ceiling.** With 2,448 frauds and 10,980 alerts, precision at
  capacity cannot exceed 2,448 / 10,980 = 0.223. The model reaches 0.2008,
  90 % of the ceiling (its recall). A 0.20 is therefore near the best possible
  here, not a weak score.

Bootstrap 95 % interval for precision at capacity: **0.1932 to 0.2091**
(1,000 resamples of the holdout). The base-only model's 0.1741 lies below the
interval's lower bound, and the gap between the models (0.027) is wider than
the interval (0.016). The gate can therefore tell the two models apart: the
given model's advantage is larger than the sampling noise of a holdout this
size, so a candidate that fell back to base-only performance would fail for a
real reason, not by chance.

**Random split (notebook Trap 3, 70/30 of labelled 2015–2016 rows), for
comparison only:**

| Given model | Random 70/30 | Forward 2016 |
|---|---:|---:|
| Precision at capacity | 0.1974 | 0.2008 |
| Recall at capacity | 0.9594 | 0.9007 |
| AUPRC | 0.8583 | 0.7807 |
| Ceiling of precision at capacity (frauds / k) | 1,354 / 6,579 = 0.206 | 0.223 |

On recall and AUPRC the random split flatters the model; on precision at
capacity it does not, because each split has a different ceiling.
`evidence/card_overlap.json`: 89.5 % of the random split's test frauds are on
a card that also has fraud in its training rows (84.0 % within 7 days),
against 7.6 % (0.0 %) for the forward split; 80 % of fraudulent cards have two
or more frauds, with a median span of 0 days.

The gap has two causes. First, **fraud comes in same-day bursts on a card**: a
random split cuts each burst in two, trains on part of it and tests on the
rest, so the model is tested largely on cards it has already seen committing
fraud. Recall is higher on seen cards in both splits (0.963 and 0.936) than on
unseen ones (0.930 and 0.898); weighting the forward split's recall by the
random split's mix of seen cards gives about 0.932, which accounts for about
0.031 of the 0.058 gap. Second, **fraud patterns change over time**: even on
unseen cards the random split scores higher (0.930 against 0.898), because its
test rows come from the same months as its training rows. In production
neither help exists: a burst is over within a day, while its labels arrive
30–60 days later. The gate therefore uses the forward holdout, which tests
the model as it would be used: on a later period, with no labels from the
bursts it is scoring.

## Decision

Gate on **precision at capacity** on the frozen 2016 holdout, with two
conditions, both required:

1. **Floor:** at least **0.174**, the base-only model's precision at capacity
   at commit `6ce3ade` (the task card's rule: "fail below the base-only
   model").
2. **Must beat the base-only model trained in the same run**
   (`must_beat_base: true`): a 19-feature model that needs a feature store
   for its velocity features, but is no better than the 14-feature model
   without one, does not ship.

Today the two conditions coincide (floor 0.174, base-only 0.1741). They part
when both models move together.

**Why precision rather than recall at capacity.** At a fixed k they rise and
fall together, so the choice is about what the number means. Precision at
capacity is what the analysts live with: the share of their 30 cases a day
that turn out to be fraud. Its denominator is k, fixed by the team's capacity,
so it means the same thing for every model and every holdout. Recall divides
by the number of frauds in the period, which changes from period to period and
can be zero (no fraud was confirmed from January to October 2017), so it is
reported alongside the gate rather than used as the gate.

**Why both rules.** Each guards against a different failure. The floor catches
a run in which both models get worse together, for example after a data or
code change that harms every feature: the relative rule alone would still pass
the candidate, as long as it stayed ahead of an equally weakened base-only
model. The relative rule catches a change that quietly removes what the
velocity features add: a candidate that has lost its advantage can sit just
above a fixed floor and still pass it.

## Rejected alternatives

- **A fixed threshold only** (e.g. 0.19): any such number would be arbitrary,
  with no business meaning. The base-only model gives the floor a meaning ("no
  worse than the simpler model that needs no feature store"), and a fixed
  number alone could not tell a candidate that lost its velocity features from
  one that did not.
- **Gating on expected cost** (€ per day at the chosen threshold): it is the
  number the business wants, but it rests on `FALSE_DECLINE_COST_EUR`, which
  nobody can measure well (task C3). Gating on it would let an assumption
  block or pass a release. Reported instead: on the validation months the
  given model costs €20,161 against €26,861 for the base-only model and
  €90,058 with no model (MLflow runs `5dd52903…` and `8095b385…`).

## Consequences

- A failed gate has two honest answers: retrain on a window justified
  *before* scoring, or argue for a different threshold in a new ADR. The model
  is never tuned until the gate passes, and the holdout never chooses between
  candidates.
- The holdout is frozen for this model's life. Refreshing it (for example,
  with 2017 once its labels are complete) is a deliberate change with a new
  fingerprint and a new ADR, never a quiet edit (`card-fraud-holdout freeze`
  refuses to overwrite a fingerprint).
- Observed: the gate cannot separate the given model from the variant without
  `credit_limit` (version 3, precision at capacity 0.1995, inside the given
  model's interval); both pass. The gate answers "may this model ship?", not
  "which model is better?". The choice between them, a small and statistically
  insignificant loss against removing a feature that can identify a card,
  stays with the model owner and is recorded in the model card (task C1).
