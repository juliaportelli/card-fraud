# Monitoring plan: card_fraud

The model is watched on two clocks (Sessions 04 and 06). Everything on the
"now" clock is known the moment a transaction is scored. Everything on the
"later" clock waits for chargebacks, 30–60 days after the transaction.

Evidence: `card-fraud-drift` writes `evidence/drift_monthly.csv` and
`evidence/drift_vs_recall.png` and records both in the MLflow experiment
`card_fraud_monitoring`. It runs the frozen model and its threshold over
2016–2018 as if it were in production. Reference: January–October 2015, the
training months.

## Signals

| Clock | Signal | Why | Warning | Alarm |
|---|---|---|---|---|
| Now | PSI of the score | The notebook's one early signal of the 2017 failure (0.076 in Jan 2017, 0.209 by Oct 2018) | 0.10 | 0.25 |
| Now | PSI of the channel (`use_chip`) | Fraud moved from online to chip; the amount did not move at all | 0.10 | 0.25 |
| Now | PSI of the merchant region (online / US / foreign) | 2017 fraud is at a foreign merchant | 0.10 | 0.25 |
| Now | PSI of the amount | Kept as a control: it stays near 0.00 throughout, which is exactly why it is not enough | 0.10 | 0.25 |
| Now | Alerts a day | Too many floods the team; too *few* is a signal too (Entry 1: the review share fell from 0.33 % to 0.07 %) | [FILL] above 30, or below [FILL] for [FILL] days | [FILL] |
| Later | Recall at the threshold, backfilled | The metric that settles it, available 60 days after each month | below [FILL] | below [FILL] for 2 months |
| Later | Confirmed fraud volume, and its online / foreign share | "Where fraud is confirmed" (task card): it moved before recall could be computed | [FILL] | [FILL] |

[FILL from `evidence/drift_monthly.csv`: the month each signal first crossed
its warning and alarm lines, against the month recall collapsed. Only propose
thresholds you can justify with these numbers.]

A month with no confirmed fraud has an **undefined** recall, not a recall of
0. From January to October 2017 a recall-only alert would have stayed silent,
which is why the plan watches confirmed-fraud volume as well.

## Retraining trigger

[TO CONFIRM: your policy. Suggested structure:] Retrain when either

1. the channel or merchant-region PSI is in the alarm band for [FILL]
   consecutive months, **or**
2. backfilled recall at the threshold is below [FILL] for [FILL] months with
   complete labels,

on the most recent [FILL] months of labelled data. The candidate goes through
the same pipeline: validation, the gate on the frozen holdout (or a refreshed
holdout under a new ADR), registration, and a move of `champion` by the model
owner. A calendar schedule alone is not enough, because labels for a month are
only complete two months later.

## Rollback

`make champion V=<previous version>`, then check `/ready`
(see `docs/model_card.md`).

## What this plan would have caught in 2017

[FILL: using `evidence/drift_monthly.csv`, the first month each alert would
have fired, and how many months earlier than a recall-only alert.]
