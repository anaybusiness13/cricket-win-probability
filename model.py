"""Predict T20 chase wins from pre-delivery game states in Cricsheet JSON.

Usage: python model.py --download
       python model.py --archive ipl_json.zip
       python model.py --self-test
"""
import argparse
import json
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCE = "https://cricsheet.org/downloads/ipl_json.zip"
FEATURES = ["runs_needed", "balls_left", "wickets_left", "required_rate",
            "current_rate", "rate_gap", "target"]


def deliveries(innings):
    for over in innings.get("overs", []):
        yield from over["deliveries"]


def match_states(match_id, match):
    """Only regulation, completed 20-over chases with a recorded winner."""
    info = match["info"]
    innings = match.get("innings", [])
    outcome = info.get("outcome", {})
    if (info.get("match_type") != "T20" or info.get("overs") != 20
            or info.get("balls_per_over", 6) != 6
            or len(innings) != 2 or not outcome.get("winner")
            or outcome.get("method") or outcome.get("eliminator")):
        return []
    first, chase = innings
    if first.get("penalty_runs") or chase.get("penalty_runs"):
        return []
    target_data = chase.get("target", {})
    first_total = sum(d["runs"]["total"] for d in deliveries(first))
    target = target_data.get("runs", first_total + 1)
    if target_data.get("overs", 20) != 20 or target != first_total + 1:
        return []
    runs = balls = wickets = 0
    won = int(chase["team"] == outcome["winner"])
    rows = []
    for d in deliveries(chase):
        if balls >= 120 or wickets >= 10 or runs >= target:
            break
        extras = d.get("extras", {})
        legal = not ("wides" in extras or "noballs" in extras)
        # Record state immediately before each legal delivery; extras still
        # update score, thus no future delivery information enters features.
        if legal:
            left = 120 - balls
            needed = target - runs
            required = 6 * needed / left
            current = 6 * runs / balls if balls else 0.0
            rows.append(dict(match_id=match_id, date=str(info["dates"][0]),
                             ball=balls, runs_needed=needed, balls_left=left,
                             wickets_left=10-wickets, required_rate=required,
                             current_rate=current, rate_gap=required-current,
                             target=target, won=won))
        runs += d["runs"]["total"]
        balls += int(legal)
        wickets += sum(w.get("kind") not in {"retired hurt"}
                       for w in d.get("wickets", []))
    # Exclude incomplete or inconsistent chases rather than mislabel them.
    if won != int(runs >= target) or (not won and balls < 120 and wickets < 10):
        return []
    return rows


def load_archive(path):
    rows = []
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if name.endswith(".json"):
                rows.extend(match_states(Path(name).stem, json.loads(archive.read(name))))
    if not rows:
        raise ValueError("No eligible matches in the archive")
    return pd.DataFrame(rows).sort_values(["date", "match_id", "ball"])


def chronological_split(frame, train_fraction=0.8):
    dates = sorted(frame.date.unique())
    if len(dates) < 2:
        raise ValueError("Need at least two distinct match dates")
    cutoff = dates[max(1, min(len(dates)-1, int(len(dates)*train_fraction)))]
    train, test = frame[frame.date < cutoff], frame[frame.date >= cutoff]
    assert not set(train.match_id) & set(test.match_id)
    return train, test, cutoff


def fit(features, train):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(
        train[features], train.won
    )


def evaluate(frame, output):
    train, test, cutoff = chronological_split(frame)
    if train.won.nunique() != 2 or test.won.nunique() != 2:
        raise ValueError("Both splits must include chase wins and losses")
    output.mkdir(parents=True, exist_ok=True)
    results, probabilities = [], {}
    for label, features in [("run_rate_baseline", ["required_rate"]),
                            ("game_state_logistic", FEATURES)]:
        model = fit(features, train)
        p = model.predict_proba(test[features])[:, 1]
        probabilities[label] = p
        results.append(dict(model=label, log_loss=log_loss(test.won, p),
                            brier=brier_score_loss(test.won, p),
                            roc_auc=roc_auc_score(test.won, p)))
    metrics = pd.DataFrame(results)
    metrics.to_csv(output / "metrics.csv", index=False)
    print(f"Cutoff: {cutoff}; train matches: {train.match_id.nunique()}; "
          f"test matches: {test.match_id.nunique()}")
    print(metrics.to_string(index=False))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    for label, p in probabilities.items():
        fraction, mean = calibration_curve(test.won, p, n_bins=10, strategy="quantile")
        ax.plot(mean, fraction, "o-", label=label)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed win fraction",
           title="Held-out calibration", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "calibration.png", dpi=160)
    plt.close(fig)
    # Pick a deterministic held-out match, not the most flattering example.
    plot_data = test.assign(**probabilities)
    match = plot_data[plot_data.match_id == plot_data.iloc[0].match_id]
    ax = match.plot(x="ball", y=list(probabilities), ylim=(0, 1),
                    title=f"Held-out chase: {match.iloc[0].match_id}")
    ax.set(xlabel="Legal balls already bowled", ylabel="Win probability")
    ax.figure.tight_layout()
    ax.figure.savefig(output / "match_probability.png", dpi=160)
    plt.close(ax.figure)
    plot_data.to_csv(output / "heldout_predictions.csv", index=False)
    return metrics


def self_test():
    # Synthetic fixture tests parsing/feature timing, not model performance.
    ball = lambda total, extras=None: {"runs": {"total": total}, "extras": extras or {}}
    fixture = {"info": {"match_type": "T20", "overs": 20, "dates": ["2024-01-01"],
                        "outcome": {"winner": "B"}},
               "innings": [{"team": "A", "overs": [{"deliveries": [ball(4)]}]},
                           {"team": "B", "target": {"runs": 5, "overs": 20},
                            "overs": [{"deliveries": [ball(1, {"wides": 1}),
                                                     ball(2), ball(2)]}]}]}
    rows = match_states("fixture", fixture)
    assert len(rows) == 2 and rows[0]["ball"] == 0
    assert rows[0]["runs_needed"] == 4 and rows[1]["runs_needed"] == 2
    assert rows[1]["balls_left"] == 119 and all(r["won"] == 1 for r in rows)
    a = pd.DataFrame([dict(rows[0], match_id="a", date="2024-01-01"),
                      dict(rows[1], match_id="b", date="2024-02-01")])
    train, test, _ = chronological_split(a)
    assert list(train.match_id) == ["a"] and list(test.match_id) == ["b"]
    print("Parser, legal-ball accounting and chronological split checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("ipl_json.zip"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if args.download and not args.archive.exists():
            urlretrieve(SOURCE, args.archive)
        evaluate(load_archive(args.archive), args.output)
