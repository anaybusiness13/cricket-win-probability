# Cricket Win Probability

A reproducible ball-by-ball model of the probability that a T20 batting side successfully completes a chase. The project compares a multi-feature logistic regression against a logistic baseline using only required run rate.

## Run locally

Python 3.11+ recommended.

```bash
python -m pip install numpy pandas scikit-learn matplotlib
python model.py --self-test
python model.py --download
```

The download uses [Cricsheet's IPL JSON archive](https://cricsheet.org/downloads/ipl_json.zip). Alternatively download it manually and run `python model.py --archive ipl_json.zip`. Data is not redistributed in this repository; consult [Cricsheet](https://cricsheet.org/) for attribution and terms.

## Method

- Parse regulation IPL matches with two innings, recorded winners and unadjusted 20-over targets; exclude ties, shortened or incomplete chases.
- Generate pre-delivery game states: runs required, legal balls remaining, wickets remaining, target, required and current run rates, and their difference. Wides and no-balls update score but not legal ball count.
- Split by match date, keeping every row of a match in the same partition. Standardize with training data only.
- Fit a binary logistic regression. Compare with a baseline using required run rate alone.
- Report ball-level held-out log loss, Brier score, ROC AUC, calibration and an example held-out chase.

## Observed evaluation

Downloaded IPL archive and evaluated locally on December 28, 2026. Cutoff: 2023-05-17; 961 training matches and 218 test matches.

| Model | Log loss (lower) | Brier (lower) | ROC AUC (higher) |
|---|---:|---:|---:|
| Required-run-rate baseline | 0.4407 | 0.1429 | 0.9015 |
| Game-state logistic | 0.4061 | 0.1326 | 0.9090 |

The game-state model reduced log loss by approximately 7.9% relative to the baseline in this specific split. Live archive contents can change.

## Outputs

- `results/metrics.csv`: model comparison.
- `results/calibration.png`: held-out reliability diagram.
- `results/match_probability.png`: probability trajectories for a deterministic test match.
- `results/heldout_predictions.csv`: probabilities and outcomes for further analysis.

## Limitations

Observations within matches are correlated and the reported metrics weight each legal-ball state equally. Team strength, venue, player matchups and changes in tactics are excluded. This is a retrospective educational model, not a betting tool or guarantee of future outcomes.
