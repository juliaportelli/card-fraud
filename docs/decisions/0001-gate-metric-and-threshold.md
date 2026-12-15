# ADR 0001: Gate metric and threshold

- **Status:** Proposed. [TO CONFIRM: change to "Accepted" once you agree with every line]
- **Date:** [FILL]
- **Decision owner:** Julia Portelli (model owner)
- **Evidence:** `evidence/gate_holdout.json`, `evidence/gate_random.json`, `evidence/training_manifest.json`, MLflow runs [FILL run IDs]

## Context

The CI gate (Session 05) decides whether a model may ship. It cannot say a
model is good, only that it is no worse than a threshold on data that was
frozen. Both the metric and the threshold are business choices, and they are
recorded here before any model is judged against them.

The frozen holdout is every labelled transaction of 2016: 932,762 rows,
2,448 fraud (0.26 %), fingerprint `[FILL from config.yaml]`. The analysts can
review 30 alerts a day, so the capacity over 2016 is k = 10,980 alerts.

## Options considered

All numbers are on the 2016 holdout for the given model (base + velocity) and
the base-only model, from `evidence/gate_holdout.json` [FILL: check they match
Entry 1].

| Metric | Given model | Base-only | No-skill baseline | What it would let through |
|---|---:|---:|---:|---|
| Accuracy at threshold 0.05 | [FILL] | [FILL] | 0.9974 (never alert) | A model that never alerts scores 99.74 %: accuracy cannot see fraud at 0.26 %. Rejected. |
| ROC-AUC | 0.994 | 0.977 | 0.5 | Flattering and barely moves between models (the notebook's warning); ranks the 99.7 % legitimate rows, not the top of the queue. Rejected. |
| AUPRC | 0.781 | 0.654 | 0.0026 | Measures the ranking at every cut-off. A model can keep its AUPRC while the top 30 a day get worse, because it says nothing about where the analysts' capacity cuts. Reported, not gated. |
| Recall at capacity | 0.901 | 0.781 | 0.012 | What the fraud team cares about most, but it can be raised by changing who is in the top k without the analysts seeing better cases. |
| **Precision at capacity (k = 10,980)** | **0.201** | **0.174** | **0.0026** | What the analysts experience: the share of the 30 cases a day that are fraud. With k fixed by capacity, precision and recall move together (recall = precision × k / frauds), so gating on one also protects the other. |

Bootstrap 95 % interval for precision at capacity: [FILL low] to [FILL high]
(1,000 resamples of the holdout). [TO CONFIRM: is the interval narrower than
the 0.027 gap between the two models? If it is, the gate can tell them apart.]

The random split (notebook Trap 3, 70/30 of labelled 2015–2016 rows) gives
precision at capacity [FILL] against [FILL] on the forward holdout: [TO
CONFIRM: the gap and what explains it].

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

[TO CONFIRM: why a fixed floor *and* a relative rule, rather than one of them.
Suggested reasoning to check against your own view: the floor protects
against a run where both models degrade together; the relative rule protects
against a change that quietly removes what the velocity features add.]

## Rejected alternatives

- **A fixed threshold only** (e.g. 0.19): [TO CONFIRM your reason]
- **Gating on expected cost** (€ per day at the chosen threshold): it is the
  number the business wants, but it rests on `FALSE_DECLINE_COST_EUR`, which
  nobody can measure well (task C3). Gating on it would let an assumption
  block or pass a release. Reported instead, alongside the gate.

## Consequences

- A failed gate has two honest answers: retrain on a window justified
  *before* scoring, or argue for a different threshold in a new ADR. The model
  is never tuned until the gate passes, and the holdout never chooses between
  candidates.
- The holdout is frozen for this model's life. Refreshing it (for example,
  with 2017 once its labels are complete) is a deliberate change with a new
  fingerprint and a new ADR, never a quiet edit (`card-fraud-holdout freeze`
  refuses to overwrite a fingerprint).
- [FILL: one consequence you observed, e.g. the gate blocking a change you
  believed was good]
