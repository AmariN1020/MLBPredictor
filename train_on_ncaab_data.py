"""
train_on_ncaab_data.py

Trains the college-basketball win-probability model and tests which ideas earn their place. Every candidate is graded
WALK-FORWARD by season (train on every season before S, predict season S, for S from 2021-22 on), so a season is never
predicted by a model that has seen it. Where ESPN kept the real closing moneylines the model is also graded against the
market itself.

Usage:
    python3 train_on_ncaab_data.py --db ncaab_real.db
"""
import argparse
import sqlite3

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FIRST_TEST_SEASON = 2021
C_GRID = {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]}

# `neutral_f` is in every set: the home team's edge disappears at a neutral site, and the model needs to know which it is.
FEATURE_SETS = {
    "win% only":                       ["win_pct_diff", "neutral_f"],
    "Elo only":                        ["elo_diff", "neutral_f"],
    "margin only":                     ["margin_diff", "neutral_f"],
    "Elo + margin":                    ["elo_diff", "margin_diff", "neutral_f"],
    "Elo + margin + recent form":      ["elo_diff", "margin_diff", "form_diff", "neutral_f"],
    "+ schedule strength":             ["elo_diff", "margin_diff", "sos_diff", "neutral_f"],
    "+ rest":                          ["elo_diff", "margin_diff", "rest_diff", "neutral_f"],
    "+ AP rank":                       ["elo_diff", "margin_diff", "rank_diff", "neutral_f"],
    "+ conference game":               ["elo_diff", "margin_diff", "neutral_f", "conf_game_f"],
    "everything":                      ["elo_diff", "margin_diff", "form_diff", "win_pct_diff", "sos_diff", "rest_diff", "dens_diff",
                                        "rank_diff", "neutral_f", "conf_game_f"],
}


def implied(american):
    a = pd.to_numeric(american, errors="coerce")
    return np.where(a > 0, 100 / (a + 100), np.where(a < 0, -a / (-a + 100), np.nan))


def load_and_clean(db_path):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM real_games", conn)
    conn.close()
    n = len(df)
    first = df["season"].min()
    df = df[~((df["season"] == first) & (df["min_gp"] < 4))]          # cold start: nobody has any history yet
    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    for c in ("home_spread", "total", "home_ml", "away_ml"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = np.nan
    ph, pa = implied(df["home_ml"]), implied(df["away_ml"])
    df["mkt_prob_home"] = ph / (ph + pa)
    print(f"Loaded {n} games, kept {len(df)}; {int(df['mkt_prob_home'].notna().sum())} have a real closing moneyline.")
    return df


def _fit(train, features):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    grid = GridSearchCV(pipe, C_GRID, cv=TimeSeriesSplit(n_splits=3), scoring="neg_log_loss")
    grid.fit(train[features].astype(float), train["home_won"])
    return grid.best_estimator_


def walk_forward(df, features):
    out = pd.Series(np.nan, index=df.index)
    for season in sorted(df["season"].unique()):
        if season < FIRST_TEST_SEASON:
            continue
        train, test = df[df["season"] < season], df[df["season"] == season]
        out.loc[test.index] = _fit(train, features).predict_proba(test[features].astype(float))[:, 1]
    return out


def score(y, p):
    return {"acc": accuracy_score(y, p >= 0.5), "ll": log_loss(y, p, labels=[0, 1]), "brier": brier_score_loss(y, p)}


def evaluate(db_path, verbose=True):
    df = load_and_clean(db_path)
    scored = df[df["season"] >= FIRST_TEST_SEASON]
    y = scored["home_won"]
    results = {}
    for name, feats in FEATURE_SETS.items():
        p = walk_forward(df, feats).loc[scored.index]
        results[name] = {"features": feats, **score(y, p), "p": p}

    home_rate = df[df["season"] < FIRST_TEST_SEASON]["home_won"].mean()
    base_home = score(y, pd.Series(home_rate, index=scored.index))
    mk = scored[scored["mkt_prob_home"].notna()]
    market = score(mk["home_won"], mk["mkt_prob_home"]) if len(mk) else None

    best_ll = min(r["ll"] for r in results.values())
    near = [(len(r["features"]), r["ll"], n) for n, r in results.items() if r["ll"] <= best_ll + 0.0005]
    winner = sorted(near)[0][2]                      # simplest set within 0.0005 of the best log loss

    if verbose:
        print(f"\nWalk-forward over {int(scored['season'].min())}-{int(scored['season'].max())} ({len(scored)} games). "
              f"The home team wins {y.mean():.1%} of these.")
        print(f"{'feature set':<30}{'accuracy':>9}{'log loss':>10}{'brier':>8}")
        print(f"{'always pick the home team':<30}{base_home['acc']:>9.3f}{base_home['ll']:>10.4f}{base_home['brier']:>8.4f}")
        for name, r in sorted(results.items(), key=lambda kv: kv[1]["ll"]):
            print(f"{name:<30}{r['acc']:>9.3f}{r['ll']:>10.4f}{r['brier']:>8.4f}{'  <-- chosen' if name == winner else ''}")
        if market:
            m = score(mk["home_won"], results[winner]["p"].loc[mk.index])
            print(f"\nReal market (de-vigged closing moneyline), {len(mk)} games: accuracy {market['acc']:.3f}, "
                  f"log loss {market['ll']:.4f}, brier {market['brier']:.4f}")
            print(f"Chosen model on those same games:                      accuracy {m['acc']:.3f}, log loss {m['ll']:.4f}, brier {m['brier']:.4f}")

    features = FEATURE_SETS[winner]
    df["p_model"] = np.nan
    df.loc[scored.index, "p_model"] = results[winner]["p"]
    final = _fit(df, features)
    clf = final.named_steps["logisticregression"]
    chosen = results[winner]
    same = score(mk["home_won"], chosen["p"].loc[mk.index]) if market else None
    stats = {
        "n_games": int(len(df)), "date_range": [df["game_date"].min(), df["game_date"].max()],
        "features": features, "feature_set": winner, "coefficients": dict(zip(features, [float(c) for c in clf.coef_[0]])),
        "model_accuracy": chosen["acc"], "log_loss": chosen["ll"], "brier_score": chosen["brier"],
        "home_win_rate": float(df[df["neutral"] == 0]["home_won"].mean()), "baseline_accuracy": base_home["acc"],
        "test_games": int(len(scored)), "test_seasons": [int(scored["season"].min()), int(scored["season"].max())],
        "market": ({"games": int(len(mk)), "accuracy": market["acc"], "log_loss": market["ll"], "brier": market["brier"],
                    "model_accuracy_same_games": same["acc"], "model_log_loss_same_games": same["ll"]} if market else None),
        "candidates": [{"name": n, "features": r["features"], "accuracy": r["acc"], "log_loss": r["ll"]}
                       for n, r in sorted(results.items(), key=lambda kv: kv[1]["ll"])],
    }
    return final, df, stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="ncaab_real.db")
    evaluate(ap.parse_args().db)
