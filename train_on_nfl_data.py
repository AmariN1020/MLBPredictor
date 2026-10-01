"""
train_on_nfl_data.py

Same discipline as train_on_real_data.py (MLB): load real_games, run a chronological
(TimeSeriesSplit) cross-validated ablation over candidate feature sets, pick the best
live-deployable one, return the fitted model + stats.

Anchor feature is pyth_diff (point differential-based), which a live backtest (2005-2025,
5,455 games) showed gets to 62.0% alone -- within ~5 points of the real historical Vegas
closing line (66.8%) using nothing but each team's own score history. net_epa_diff (team
offensive EPA minus defense-allowed EPA, both point-in-time) is the second-most-supported
feature from the literature review (Action Network / VDG / Barnwell / CMU capstone all
cite EPA and passing efficiency as the modern standard), computed from real team-week data,
not guessed.

Usage:
    python3 train_on_nfl_data.py --db nfl_real.db
"""
import argparse
import sqlite3

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_and_clean(db_path):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM real_games", conn)
    conn.close()

    n_total = len(df)
    # pyth_diff/win_pct_diff are missing only for each team's very first game(s) of a
    # season (no history yet) -- same "honest, unavoidable gap" as the MLB pipeline, drop
    # those rows rather than fake a neutral value for a team's actual season opener.
    df = df.dropna(subset=["pyth_diff", "win_pct_diff"])

    # net_epa_diff needs team-week stats, which nflverse only publishes with real EPA
    # numbers a little after each season starts accumulating -- missing early rows get
    # imputed as neutral (0 = no signal) with an indicator flag, not dropped, so early-
    # season games (the majority of a 21-season history's "no epa yet" rows) aren't thrown
    # away wholesale.
    df["has_epa"] = df["net_epa_diff"].notna()
    df["net_epa_diff"] = df["net_epa_diff"].fillna(0.0)

    df["has_rest"] = df["rest_diff"].notna()
    df["rest_diff"] = df["rest_diff"].fillna(0.0)

    # {pos}_missing_diff needs a team's season-to-date usage history at that position --
    # same "no history yet" gap as pyth_diff/win_pct_diff, but imputed as neutral (0) with
    # a flag rather than dropped, since unlike pyth_diff this is a sparse, mostly-zero
    # signal already (most games have no missing starter at all) and dropping would throw
    # away real pyth_diff/win_pct_diff signal from otherwise-gradable rows for no reason.
    for pos in ("qb", "rb", "wr", "te"):
        col = f"{pos}_missing_diff"
        df[f"has_{pos}_missing"] = df[col].notna()
        df[col] = df[col].fillna(0.0)

    print(f"Loaded {n_total} games, kept {len(df)} after dropping rows with no point-in-time "
          f"win_pct/pyth history (first game(s) of a season). Of those, "
          f"{(~df['has_epa']).sum()} had no EPA data yet (imputed as neutral), "
          f"{(~df['has_qb_missing']).sum()} had no starter-usage history yet (imputed as neutral).")

    df = df.sort_values(["season", "week"]).reset_index(drop=True)
    return df


def build_features(df):
    # win_pct_diff/pyth_diff/net_epa_diff/rest_diff are already home-minus-away and
    # already signed so positive favors the home team -- computed that way at ingest time
    # (see ingest_nfl_stats.compute_point_in_time_team_features), nothing to flip here.
    return df


CORE_FEATURES = ["pyth_diff"]
FEATURE_SETS = {
    "pyth only": CORE_FEATURES,
    "win_pct only": ["win_pct_diff"],
    "pyth + win_pct": ["win_pct_diff", "pyth_diff"],
    "pyth + epa": ["pyth_diff", "net_epa_diff"],
    "pyth + epa + rest": ["pyth_diff", "net_epa_diff", "rest_diff"],
    "pyth + win_pct + epa": ["win_pct_diff", "pyth_diff", "net_epa_diff"],
    "pyth + win_pct + epa + rest": ["win_pct_diff", "pyth_diff", "net_epa_diff", "rest_diff"],
    "qb_missing only": ["qb_missing_diff"],
    "pyth + qb_missing": ["pyth_diff", "qb_missing_diff"],
    "pyth + all missing": ["pyth_diff", "qb_missing_diff", "rb_missing_diff", "wr_missing_diff", "te_missing_diff"],
    "pyth + win_pct + all missing": ["win_pct_diff", "pyth_diff", "qb_missing_diff", "rb_missing_diff",
                                      "wr_missing_diff", "te_missing_diff"],
}
_NOT_LIVE_ELIGIBLE = set()  # every feature here is computable for a not-yet-played game


def cross_validated_eval(df, features, n_splits=5, label=""):
    X, y = df[features].astype(float), df["home_won"]
    tscv = TimeSeriesSplit(n_splits=n_splits)

    accs, lls, briers, baseline_accs = [], [], [], []
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        grid = GridSearchCV(pipe, {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]},
                             cv=3, scoring="neg_log_loss")
        grid.fit(X_train, y_train)
        model = grid.best_estimator_

        probs = model.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        accs.append(accuracy_score(y_test, preds))
        lls.append(log_loss(y_test, probs, labels=[0, 1]))
        briers.append(brier_score_loss(y_test, probs))
        baseline_accs.append(accuracy_score(y_test, (df.loc[X_test.index, "pyth_diff"] > 0).astype(int)))

    print(f"\n{label} ({n_splits} chronological folds, avg test size {len(X) // (n_splits + 1)} games)")
    print(f"  baseline accuracy : {np.mean(baseline_accs):.3f} (+/- {np.std(baseline_accs):.3f})")
    print(f"  model accuracy    : {np.mean(accs):.3f} (+/- {np.std(accs):.3f})")
    print(f"  model log loss    : {np.mean(lls):.3f}")
    print(f"  model brier score : {np.mean(briers):.3f}")
    return {
        "acc": float(np.mean(accs)), "acc_std": float(np.std(accs)),
        "ll": float(np.mean(lls)), "brier": float(np.mean(briers)),
        "baseline_acc": float(np.mean(baseline_accs)), "baseline_acc_std": float(np.std(baseline_accs)),
    }


def evaluate(db_path):
    df = load_and_clean(db_path)
    df = build_features(df)

    print(f"Date range: season {df['season'].min()}-{df['season'].max()}, {len(df)} games")

    ablation = {name: cross_validated_eval(df, feats, label=f"{name}")
                for name, feats in FEATURE_SETS.items()}
    live_eligible = [name for name in FEATURE_SETS if name not in _NOT_LIVE_ELIGIBLE]
    winner = min(live_eligible, key=lambda name: ablation[name]["ll"])
    print(f"\n=> '{winner}' has the lowest average log loss -- use that going forward.")

    best_features = FEATURE_SETS[winner]
    best_stats = ablation[winner]
    final_pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    final_grid = GridSearchCV(final_pipe, {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]},
                               cv=TimeSeriesSplit(n_splits=5), scoring="neg_log_loss")
    final_grid.fit(df[best_features].astype(float), df["home_won"])
    final_model = final_grid.best_estimator_
    print(f"\nFinal model refit on all {len(df)} games with C={final_grid.best_params_['logisticregression__C']}, "
          f"features: {best_features}")

    scaler = final_model.named_steps["standardscaler"]
    clf = final_model.named_steps["logisticregression"]
    coefficients = dict(zip(best_features, [float(c) for c in clf.coef_[0]]))
    print("\nStandardized coefficients (positive = favors home team):")
    for f, coef in coefficients.items():
        print(f"  {f:<18} {coef:+.3f}")

    stats = {
        "n_games": len(df),
        "season_range": [int(df["season"].min()), int(df["season"].max())],
        "features": best_features,
        "coefficients": coefficients,
        "model_accuracy": best_stats["acc"], "model_accuracy_std": best_stats["acc_std"],
        "baseline_accuracy": best_stats["baseline_acc"], "baseline_accuracy_std": best_stats["baseline_acc_std"],
        "log_loss": best_stats["ll"], "brier_score": best_stats["brier"],
        "ablation_winner": winner,
        "ablation": {name: {"log_loss": s["ll"], "accuracy": s["acc"]} for name, s in ablation.items()},
    }
    return final_model, df, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="nfl_real.db")
    args = parser.parse_args()
    evaluate(args.db)
