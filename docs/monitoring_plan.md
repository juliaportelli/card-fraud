# Monitoring plan: card_fraud

The model is watched on two clocks (Sessions 04 and 06). Everything on the
"now" clock is known the moment a transaction is scored. Everything on the
"later" clock waits for chargebacks, 30–60 days after the transaction.

Evidence: `card-fraud-drift` writes `evidence/drift_monthly.csv` and
`evidence/drift_vs_recall.png` and records both in the MLflow experiment
`card_fraud_monitoring` (run `8bbb7dd8a4de4219866f93964c24e171`). It runs the frozen model
(card_fraud version 1) and its threshold over 2016–2018 as if it were in
production. Reference: January–October 2015, the training months.

## What 2016–2018 showed

| Clock | Signal | 2016 (model working) | From January 2017 (model blind) |
|---|---|---|---|
| Now | PSI of channel, merchant region, amount | below 0.002 | **still below 0.002**: the traffic never changed |
| Now | PSI of the score | rises slowly, 0.014 → 0.075, while recall holds | crosses 0.10 in May 2017; 0.22 by December 2018; never reaches 0.25 |
| Now | Alerts a day at threshold 0.05 | 6.3–17.4 (about 11 most months) | **3.2 in January 2017**, then 1–2 a day |
| Later | Confirmed fraud a month | 121–313 | **0 from January to October 2017**; back from November 2017 |
| Later | Recall at threshold (backfilled) | 0.69–0.76 | undefined Jan–Oct 2017; 0.03 then **0** from Nov 2017 to Oct 2018 |

The failure was **concept drift, not data drift**: customers paid in the same
channels, regions and amounts, but fraud moved to where the model was not
looking. Input PSI, the usual drift alarm, would have stayed silent for the
whole failure. The first signal was on the "now" clock and was a **drop**:
the model stopped finding anything to alert on.

A month with no confirmed fraud has an **undefined** recall and precision,
not 0. From January to October 2017 a recall-only alert could not fire at
all; the earliest a label-based alert could have fired was about January 2018,
when November 2017's labels were complete: roughly a year after the alert
volume fell.

## Signals and thresholds

[TO CONFIRM: your thresholds, each justified by the numbers above.]

| Clock | Signal | Warning | Alarm | Justification |
|---|---|---|---|---|
| Now | Alerts a day (rolling [FILL] days) | below [FILL] | below [FILL] for [FILL] days | e.g. 2016's lowest month was 6.3/day; January 2017 was 3.2 |
| Now | Alerts a day | above 30 | above 30 for [FILL] days | the analysts' capacity |
| Now | PSI of the score | 0.10 | [FILL] | slow and late (May 2017); [FILL: keep, and why] |
| Now | PSI of channel, region, amount | 0.10 | 0.25 | kept as a cheap check, but they did **not** move in 2017 |
| Later | Confirmed fraud a month | below [FILL] | 0 for [FILL] months | 2017: zero for ten months |
| Later | Recall at threshold, labels complete | below [FILL] | below [FILL] for 2 months | 2016: 0.69–0.76 |

## Retraining trigger

[TO CONFIRM: your policy. Points to decide:]

- Which signal starts a retraining: the label-free ones (alerts a day) cannot
  wait for labels; the label-based ones confirm.
- On which window: the most recent [FILL] months of **labelled** data.
  In 2017 there were no fraud labels for ten months, so a retrain could only
  start once labels returned (November 2017).
- What happens meanwhile: an alert-volume alarm goes to a person (the model
  owner), who investigates before anything is retrained.

Every candidate goes through the same pipeline: validation, the gate on the
frozen holdout (or a refreshed holdout under a new ADR), registration, and a
move of `champion` by the model owner.

## Rollback

`make champion V=<previous version>`, then check `/ready`
(see `docs/model_card.md`). Tested on 15 December 2026: version 1 → 3 → 1,
each about one second of restart, no rebuild.
