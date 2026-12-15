# Model card: card_fraud, version [FILL]

Registered as `card_fraud` version [FILL] in MLflow (run [FILL run ID], commit
[FILL]), serving as `champion` since [FILL date]. Attach this card to the
version it describes:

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
  2,448 fraud, SHA-256 [FILL].
- **Fingerprints:** transactions [FILL `data_sha256_transactions` tag], labels
  [FILL], as in `evidence/dataset_checksums.txt`.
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
| Precision at capacity (gate metric) | 0.201 [FILL interval] | 0.174 | 0.0026 |
| Recall at capacity | 0.901 | 0.781 | 0.012 |
| AUPRC | 0.781 | 0.654 | 0.0026 |

- **Gate:** precision at capacity ≥ 0.174 and better than the base-only model
  in the same run (ADR 0001). Passed: [FILL CI run link].
- **Random split** (70/30, 2015–2016): [FILL]. Not used for any decision; it
  shows how much a random split flatters the model.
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
  [FILL: result of the no-credit-limit run and your decision, task C1]
- **Scores may not be calibrated probabilities:** the cost model assumes they
  are. [FILL after task E2]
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

- **Who may move `champion`:** the model owner [FILL name or role], with the
  reason recorded in the registry version's description.
- **How:** `make champion V=<previous version>`. This moves the alias and
  restarts the API, which loads the champion at start-up. No rebuild; about
  ten seconds.
- **Check:** `curl localhost:8002/ready` names the version being served, and
  new rows in the `predictions` table carry it in `model_version`.
- **Previous version:** [FILL] (tested on [FILL date]: [FILL what you saw])
- **If the registry is down:** `/health` answers 200 and `/ready` 503 until
  MLflow is back; the API retries every 5 seconds.

## Peer review

Reviewed by [FILL classmate] on [FILL date], reading as a manager, a
regulator and the engineer on call. One change made after the review: [FILL].
