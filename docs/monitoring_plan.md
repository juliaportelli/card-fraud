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

Each threshold is set just outside what 2016, when the model worked, ever
showed, so that it would have fired in 2017 but not in 2016.

| Clock | Signal | Warning | Alarm | Justification |
|---|---|---|---|---|
| Now | Alerts a day (rolling 7 days) | below 5 | below 4 for 14 days | 2016's lowest month was 6.3/day (median 11.5); January 2017 was 3.2. On monthly averages both lines are first crossed in January 2017, the first month of the change |
| Now | Alerts a day | above 30 | above 30 for 3 days | the analysts' capacity; never approached in 2016–2018 (highest month 17.4/day) |
| Now | PSI of the score | 0.10 | none: a supporting signal only | crossed 0.10 only in May 2017, four months after alerts fell, and rose steadily through 2016 while recall held at 0.69–0.76: too slow and too noisy to act on alone |
| Now | PSI of channel, region, amount | 0.10 | 0.25 | kept as a cheap check, but they did **not** move in 2017 (below 0.002 throughout) |
| Later | Confirmed fraud a month | below 100 | 0 for 2 months | 2016: 121–313 a month; 2017: zero for ten months |
| Later | Recall at threshold, labels complete | below 0.60 | below 0.50 for 2 months | 2016: 0.69–0.76; November and December 2017: 0.03 and 0 |
| Now | Override rate: share of flags analysts clear as legitimate (rolling 2 weeks) | below 20 % | below 10 % for 2 weeks | in 2016 about 36 % of flagged transactions were legitimate, so analysts who genuinely review clear roughly a third; near zero suggests flags are confirmed without review, which would break the GDPR Article 22 condition. Needs each analyst's decision stored beside its prediction |

## What this plan would have caught in 2017

| Signal | First warning | First alarm |
|---|---|---|
| Alerts a day | January 2017 | January 2017 |
| Confirmed fraud a month (60-day label delay) | about April 2017 (January's labels complete) | about May 2017 |
| PSI of the score | May 2017 | none |
| Recall at threshold (60-day label delay) | about February 2018 (November 2017's labels complete) | about March 2018 |

The label-free alert volume fires about four months before the confirmed-fraud
signal and about fourteen months before recall could confirm the failure.

## Retraining trigger

An alert-volume alarm does not retrain anything by itself: it goes to the model
owner and the engineer on call; the owner investigates. Retraining starts when a label-based alarm (confirmed
fraud or recall) confirms the failure, and uses the **most recent 6 months of
labelled data**, so that the model follows the new fraud pattern rather than
averaging it with the old one.

In 2017 that could not have happened early: no fraud was confirmed from January
to October 2017, and labels only returned in November 2017. Six months of
complete labels (November 2017 to April 2018) existed about the end of June
2018, so the earliest honest retrain would have been about July 2018, eighteen
months after the alert volume first fell. Monitoring would have found the
failure in January 2017; the labels decided when it could be fixed.

Every candidate goes through the same pipeline: validation, the gate on the
frozen holdout (or a refreshed holdout under a new ADR), registration, and a
move of `champion` by the model owner.

## Rollback

`make champion V=<previous version>`, then check `/ready`
(see `docs/model_card.md`). Tested on 15 December 2026: version 1 → 3 → 1,
each about one second of restart, no rebuild.
