"""
train_on_real_data.py

Step 1-2 of REAL_DATA_GUIDE.md: clean the real_games table from ingest_mlb_stats.py,
train the win-probability model on real outcomes, and validate it against a naive
baseline -- all before odds enter the picture at all.

Usage:
    python3 train_on_real_data.py --db mlb_real.db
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

from team_form_features import compute_form_features


def load_and_clean(db_path):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM real_games", conn)
    conn.close()

    n_total = len(df)
    # win_pct/pyth_pct/team_ops (point-in-time as of each game) and starter era/fip should
    # always be present once a team has played at least one prior game and a probable
    # pitcher is set -- drop the rare/early row missing those, since there's no reasonable
    # default for a team's very first game of the season.
    df = df.dropna(subset=["home_win_pct", "away_win_pct", "home_pyth_pct", "away_pyth_pct",
                            "home_starter_era", "away_starter_era",
                            "home_starter_fip", "away_starter_fip",
                            "home_team_ops", "away_team_ops"])

    # hot_streak and h2h are legitimately missing early in the season (team hasn't
    # played 10 games yet / these two teams haven't met yet) -- that's not bad data,
    # it's an honest "no history". Dropping those rows throws away real, usable games
    # (mostly April). Instead: impute as neutral (0 diff = no signal) and add an
    # indicator flag so the model can learn "no history" is itself informative.
    df["has_hot_streak"] = df["home_hot_streak"].notna() & df["away_hot_streak"].notna()
    df["has_h2h"] = df["h2h_home_win_pct"].notna()
    df["home_hot_streak"] = df["home_hot_streak"].fillna(0.5)
    df["away_hot_streak"] = df["away_hot_streak"].fillna(0.5)
    df["h2h_home_win_pct"] = df["h2h_home_win_pct"].fillna(0.5)

    # ops_vs_hand is missing whenever a team hasn't yet faced that specific handedness
    # this season -- more common than the hot_streak/h2h gaps. Rather than a generic
    # league-average fallback, impute with that same team's own overall team_ops for
    # that row: "if we don't know how they hit lefties yet, assume league-average-for-
    # them" is a better default than a made-up constant.
    df["has_ops_vs_hand"] = df["home_ops_vs_hand"].notna() & df["away_ops_vs_hand"].notna()
    df["home_ops_vs_hand"] = df["home_ops_vs_hand"].fillna(df["home_team_ops"])
    df["away_ops_vs_hand"] = df["away_ops_vs_hand"].fillna(df["away_team_ops"])

    # Bullpen fatigue is only ever computed for the current season (see ingest's
    # compute_bullpen flag -- boxscore pulls are too expensive to backfill across prior
    # seasons for a feature that's only used live for the current one anyway). So it's
    # missing for ~all of 2024/2025 plus early-season 2026 games. No natural "neutral"
    # value exists (unlike a 0-1 probability), so impute with the real observed average
    # across whatever rows do have it, rather than a guessed constant.
    df["has_bullpen_fatigue"] = df["home_bullpen_fatigue"].notna() & df["away_bullpen_fatigue"].notna()
    bullpen_mean = pd.concat([df["home_bullpen_fatigue"], df["away_bullpen_fatigue"]]).mean()
    df["home_bullpen_fatigue"] = df["home_bullpen_fatigue"].fillna(bullpen_mean)
    df["away_bullpen_fatigue"] = df["away_bullpen_fatigue"].fillna(bullpen_mean)

    # Team "form" signals (rest days, win/loss streak, recent scoring trend) -- computed
    # purely from this same table's own columns (see team_form_features.py), no new API
    # calls. Missing only for each team's very first game in the data, same "honest gap,
    # imputed as neutral" treatment as hot_streak/h2h above.
    form = compute_form_features(df[["game_pk", "official_date", "home_team_id", "away_team_id",
                                      "home_won", "home_score", "away_score"]])
    df = df.merge(form, on="game_pk", how="left")
    df["has_rest_days"] = df["home_rest_days"].notna() & df["away_rest_days"].notna()
    df["has_streak"] = df["home_streak"].notna() & df["away_streak"].notna()
    df["has_runs_trend"] = df["home_runs_trend"].notna() & df["away_runs_trend"].notna()
    df["home_rest_days"] = df["home_rest_days"].fillna(0)
    df["away_rest_days"] = df["away_rest_days"].fillna(0)
    df["home_streak"] = df["home_streak"].fillna(0)
    df["away_streak"] = df["away_streak"].fillna(0)
    league_runs_mean = pd.concat([df["home_runs_trend"], df["away_runs_trend"]]).mean()
    df["home_runs_trend"] = df["home_runs_trend"].fillna(league_runs_mean)
    df["away_runs_trend"] = df["away_runs_trend"].fillna(league_runs_mean)

    print(f"Loaded {n_total} games, kept {len(df)} after dropping rows with no win_pct/era/fip/ops "
          f"({n_total - len(df)} dropped). Of those, "
          f"{(~df['has_hot_streak']).sum()} had no hot-streak history, "
          f"{(~df['has_h2h']).sum()} had no h2h history, "
          f"{(~df['has_ops_vs_hand']).sum()} had no vs-hand history, and "
          f"{(~df['has_bullpen_fatigue']).sum()} had no bullpen-fatigue data (current season only) "
          f"-- all imputed as neutral rather than dropped.")

    df = df.sort_values("official_date").reset_index(drop=True)
    return df


def build_features(df):
    out = df.copy()
    out["win_pct_diff"] = out["home_win_pct"] - out["away_win_pct"]
    # Pythagorean win expectation from cumulative runs for/against: less noisy than
    # raw win-loss record since it doesn't care whether close games broke your way.
    out["pyth_diff"] = out["home_pyth_pct"] - out["away_pyth_pct"]
    # ERA: lower is better, so flip the sign -- positive value should favor home team
    out["era_diff"] = out["away_starter_era"] - out["home_starter_era"]
    # FIP: same "lower is better" convention as ERA, but isolates what the pitcher
    # actually controls (K/BB/HR) instead of being contaminated by defense/luck.
    out["fip_diff"] = out["away_starter_fip"] - out["home_starter_fip"]
    out["team_ops_diff"] = out["home_team_ops"] - out["away_team_ops"]
    out["ops_vs_hand_diff"] = out["home_ops_vs_hand"] - out["away_ops_vs_hand"]
    # Higher relief-IP average = a more taxed bullpen; flip sign like ERA/FIP so a
    # positive value favors home (away's bullpen is the more tired one).
    out["bullpen_fatigue_diff"] = out["away_bullpen_fatigue"] - out["home_bullpen_fatigue"]
    out["hot_streak_diff"] = out["home_hot_streak"] - out["away_hot_streak"]
    out["h2h_diff"] = out["h2h_home_win_pct"] - 0.5  # center on "no history / even" = 0
    # Team form: more rest / a longer active win streak / a hotter recent scoring trend
    # for the home team should all push the same direction (favor home), so no sign flip
    # needed -- straight home-minus-away like win_pct_diff/pyth_diff.
    out["rest_days_diff"] = out["home_rest_days"] - out["away_rest_days"]
    out["streak_diff"] = out["home_streak"] - out["away_streak"]
    out["runs_trend_diff"] = out["home_runs_trend"] - out["away_runs_trend"]
    return out


# Candidates tried in the ablation, cheapest/most-defensible first. CORE_FEATURES is kept
# as the name predict_upcoming.py/app.py import for the historically-shipped baseline; the
# actual feature set used at inference time is whatever evaluate() picks (see FEATURE_SETS).
CORE_FEATURES = ["win_pct_diff", "era_diff"]
_LIVE_BASE = ["win_pct_diff", "pyth_diff", "era_diff", "fip_diff", "team_ops_diff", "ops_vs_hand_diff"]
FEATURE_SETS = {
    "win_pct + era": CORE_FEATURES,
    "pyth + era": ["pyth_diff", "era_diff"],
    "win_pct + pyth + era": ["win_pct_diff", "pyth_diff", "era_diff"],
    "win_pct + pyth + fip": ["win_pct_diff", "pyth_diff", "fip_diff"],
    "win_pct + pyth + era + fip": ["win_pct_diff", "pyth_diff", "era_diff", "fip_diff"],
    "win_pct + pyth + era + fip + ops": ["win_pct_diff", "pyth_diff", "era_diff", "fip_diff", "team_ops_diff"],
    "win_pct + pyth + era + fip + ops + vs_hand": _LIVE_BASE,
    "everything (live) + bullpen": _LIVE_BASE + ["bullpen_fatigue_diff"],
    # Team form (rest days, win/loss streak, recent scoring trend) -- unlike hot_streak/h2h,
    # these ARE live-computable for a not-yet-played game (see team_form_features.py +
    # app.py's compute_live_form_all), purely from each team's own completed-game history.
    "everything (live) + form": _LIVE_BASE + ["rest_days_diff", "streak_diff", "runs_trend_diff"],
    "everything (live) + bullpen + form": (_LIVE_BASE + ["bullpen_fatigue_diff", "rest_days_diff",
                                                           "streak_diff", "runs_trend_diff"]),
    "everything + hot/h2h": _LIVE_BASE + ["hot_streak_diff", "h2h_diff", "has_hot_streak", "has_h2h"],
    "everything + hot/h2h + bullpen": (_LIVE_BASE + ["bullpen_fatigue_diff", "hot_streak_diff", "h2h_diff",
                                                       "has_hot_streak", "has_h2h"]),
}
_NOT_LIVE_ELIGIBLE = {"everything + hot/h2h", "everything + hot/h2h + bullpen"}


def cross_validated_eval(df, features, n_splits=5, label=""):
    """
    TimeSeriesSplit instead of one fixed cutoff: trains on an expanding window of
    past games and tests on the chunk right after it, repeated n_splits times. A
    single train/test split can make a model look better or worse than it really is
    just from which games happened to land in the test slice; averaging over several
    chronological folds gives a more honest generalization estimate.
    """
    X, y = df[features].astype(float), df["home_won"]
    tscv = TimeSeriesSplit(n_splits=n_splits)

    accs, lls, briers, baseline_accs = [], [], [], []
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Small grid over regularization strength, picked by the same CV split's
        # training portion via GridSearchCV's internal folds -- not tuned on test data.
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
        baseline_accs.append(accuracy_score(y_test, (df.loc[X_test.index, "win_pct_diff"] > 0).astype(int)))

    print(f"\n{label} ({n_splits} chronological folds, avg test size {len(X) // (n_splits + 1)} games)")
    print(f"  baseline accuracy : {np.mean(baseline_accs):.3f} (+/- {np.std(baseline_accs):.3f})")
    print(f"  model accuracy    : {np.mean(accs):.3f} (+/- {np.std(accs):.3f})")
    print(f"  model log loss    : {np.mean(lls):.3f}")
    print(f"  model brier score : {np.mean(briers):.3f}  (lower is better; 0.25 = always guessing 50/50)")
    return {
        "acc": float(np.mean(accs)), "acc_std": float(np.std(accs)),
        "ll": float(np.mean(lls)), "brier": float(np.mean(briers)),
        "baseline_acc": float(np.mean(baseline_accs)), "baseline_acc_std": float(np.std(baseline_accs)),
    }


def evaluate(db_path):
    df = load_and_clean(db_path)
    df = build_features(df)

    print(f"Date range: {df['official_date'].min()} to {df['official_date'].max()}, {len(df)} games")

    # Ablation: try each candidate feature set under the identical CV scheme and keep
    # whichever has the lowest average log loss, rather than eyeballing one lucky split.
    # All four are reported, but the deployed model is picked only from the sets that
    # predict_upcoming.py/app.py can actually compute live for a not-yet-played game
    # (win%, Pythagorean%, ERA) -- hot_streak/h2h need full game-history lookups those
    # tools don't do, and every prior run has shown they don't win the ablation anyway.
    ablation = {name: cross_validated_eval(df, feats, label=f"{name}")
                for name, feats in FEATURE_SETS.items()}
    live_eligible = [name for name in FEATURE_SETS if name not in _NOT_LIVE_ELIGIBLE]
    winner = min(live_eligible, key=lambda name: ablation[name]["ll"])
    print(f"\n=> '{winner}' has the lowest average log loss among live-deployable feature sets "
          f"-- use that going forward.")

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
    print("\nStandardized coefficients (comparable across features; positive = favors home team):")
    for f, coef in coefficients.items():
        print(f"  {f:<18} {coef:+.3f}")

    stats = {
        "n_games": len(df),
        "date_range": [str(df["official_date"].min()), str(df["official_date"].max())],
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
    parser.add_argument("--db", default="mlb_real.db")
    args = parser.parse_args()
    evaluate(args.db)
