# Model card: card_fraud, version 1

Registered as `card_fraud` version 1 in MLflow (run
`5dd5290328864f1897167fec8d4e4469`, commit `8b370db`, clean tree), serving as
`champion` since 15 December 2026. Attach this card to the version it
describes:

    card-fraud-registry card <version> docs/model_card.md

## Intended use

- **What it does:** scores each card transaction at authorisation time and
  flags it for review by a fraud analyst when the score is at least 0.05.
  About 13 alerts a day on the validation months, within the team's capacity
  of 30.
- **Who uses it:** the card issuer's fraud analysts, who decide on every
  flagged transaction (human in the loop). The model never declines a payment
  by itself.
- **Must not be used for:** automatic declines without analyst review; setting
  or changing credit limits, or any judgement of a customer's
  creditworthiness (that would make it a high-risk system under the EU AI Act,
  Annex III point 5(b)); judging customers or staff.
- **Regulatory position:** minimal risk under the EU AI Act; Annex III point
  5(b) excludes systems used to detect financial fraud. The card issuer is
  both provider and deployer. [TO CONFIRM: GDPR Article 22 position, task E4]

## Data

- **Source:** Kaggle `computingvictor/transactions-fraud-datasets`, Apache-2.0.
  **Synthetic** (an IBM-generated corpus): no real customers, and the fraud
  process is a simulator's.
- **Training:** labelled transactions, January–October 2015: 773,262 rows,
  1,537 fraud. **Validation** (operating point): November–December 2015,
  156,962 rows, 652 fraud. **Frozen holdout** (gate): 2016, 932,762 rows,
  2,448 fraud, SHA-256
  `ad22f1c227f30f07bd1bbbad3a2ad52532cca0595b5199cce33187273b229b21`.
- **Fingerprints (SHA-256):** `transactions_data.csv`
  `26a5365ffa3423b41080989afcbeaa7f838d2cb504c21c6bf13471b2c13872d6`,
  `train_fraud_labels.json`
  `7f66b38200764f0c5658127f6fe8077fa2e520d1b93570548ce2347d685da1c8`, as in
  `evidence/dataset_checksums.txt` and the run's tags.
- **Inputs:** 19 features known at authorisation time: 14 from the transaction
  and the card's static record, 5 velocity features from the card's own
  history.
- **Deliberately excluded:** `gender`, `current_age`, `yearly_income`,
  `total_debt`, `credit_score` (they fingerprint the client and two are
  protected; AUPRC 0.779 with them, 0.781 without); `card_on_dark_web` (the
  cards table has no as-of date, so it is a leak of unknown size); card
  numbers, CVVs and expiry dates are never loaded.
- **What the data lacks:** 33 % of transactions have no label; they are scored
  but never trained on. The static tables have no dates. Only 1,219 clients.

## Metrics

On the frozen 2016 holdout, at the analysts' capacity (k = 10,980 alerts):

| Metric | This model | Base-only model | No skill |
|---|---:|---:|---:|
| Precision at capacity (gate metric) | 0.2008 (95 % interval 0.1932–0.2091) | 0.1741 | 0.0026 |
| Recall at capacity | 0.9007 | 0.7810 | 0.0118 |
| AUPRC | 0.7807 | 0.6544 | 0.0026 |

Precision at capacity cannot exceed 2,448 frauds / 10,980 alerts = 0.223 on
this holdout; the model reaches 90 % of that ceiling.

- **Gate:** precision at capacity ≥ 0.174 and better than the base-only model
  in the same run (ADR 0001). Passed in CI on every push to `main`
  (https://github.com/juliaportelli/card-fraud/actions, run "ci #2" and
  later); a change that silently dropped refunds was stopped at data
  validation (https://github.com/juliaportelli/card-fraud/pull/1). Gate run
  in MLflow: `95a0a10b9a5b4761931c2799a5a0bc58`.
- **Random split** (70/30, 2015–2016): recall at capacity 0.9594 and AUPRC
  0.8583, against 0.9007 and 0.7807 forward in time (MLflow run
  `767b46e44f9541f08be99146f5030c88`). Not used for any decision. 89.5 % of
  its test frauds are on a card with fraud in its training rows, against
  7.6 % forward in time (`evidence/card_overlap.json`).
- **Operating point:** threshold 0.05, chosen on the validation months from a
  review cost of €3 and a false-decline cost of €15: €20,161 against €90,058
  with no model. Both costs are assumptions (task C3).

## Limitations

- **It goes blind when fraud changes shape.** It learned that fraud is mostly
  online (85–86 % of fraud in 2015–2016). From 2017 the simulator moves fraud
  to chip transactions at a foreign merchant, and the frozen model caught
  about 1 of 1,446 confirmed frauds from November 2017 to October 2018.
- **Labels arrive late:** chargebacks confirm fraud 30–60 days later, so
  recall for a month is only known two months after it ends. From January to
  October 2017 no fraud was confirmed at all, so recall is undefined there,
  not zero.
- **`credit_limit` may act as a card identifier** (3,711 cards in the window).
  Without it (version 3, run `fc860cb7021a4470a4d16c8f0a61862c`): precision
  at capacity 0.1995 (inside this model's interval), recall 0.8946, AUPRC
  0.7734; on the validation months threshold 0.03, 15.8 alerts a day and
  €19,709. Registered as `challenger`. [TO CONFIRM: your decision on C1, and
  why.]
- **Scores may not be calibrated probabilities:** the cost model assumes they
  are. Not yet checked (project task E2).
- **Tied timestamps:** 60,477 rows share a card and a timestamp. The velocity
  features depend on their order, which a test pins.
- Synthetic data: real fraud is not 88 % precise on one merchant country.

## Monitoring

See `docs/monitoring_plan.md`. Over 2016–2018 the inputs (channel, merchant
region, amount) never drifted (PSI below 0.002), while the model went blind in
2017: this was concept drift. The earliest signal was the alert volume, which
fell from about 11 a day to 3.2 in January 2017; recall could only confirm the
failure about a year later, once labels returned. The plan therefore watches
alerts a day (both directions), the score PSI, confirmed fraud volume and
backfilled recall. Evidence: `evidence/drift_monthly.csv`,
`evidence/drift_vs_recall.png`, MLflow experiment `card_fraud_monitoring`.

## Rollback

- **Who may move `champion`:** the model owner (Julia Portelli), with the
  reason recorded in the registry version's description.
- **How:** `make champion V=<previous version>`. This moves the alias and
  restarts the API, which loads the champion at start-up. No rebuild; about
  ten seconds.
- **Check:** `curl localhost:8002/ready` names the version being served, and
  new rows in the `predictions` table carry it in `model_version`.
- **Tested on 15 December 2026:** `champion` moved from version 1 to version 3
  and back with `make champion V=3` and `make champion V=1`. Each time the API
  restarted in about a second without a rebuild, `/ready` named the new
  version (`card_fraud/3`, then `card_fraud/1`), and the `predictions` table
  stored rows from both versions.
- **If the registry is down:** `/health` answers 200 and `/ready` 503 until
  MLflow is back; the API retries every 5 seconds.

## Peer review

Reviewed by [FILL classmate] on [FILL date], reading as a manager, a
regulator and the engineer on call. One change made after the review: [FILL].
