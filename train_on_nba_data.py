"""
train_on_nba_data.py

Trains the NBA win-probability model and -- just as important -- tests which ideas actually earn
their place. Every candidate feature set is graded the same honest way: WALK-FORWARD by season
(train on every season before S, predict season S, for each S from 2021-22 on), so a season is never
predicted by a model that has seen it.

Where ESPN still has the real closing moneylines (2023-24 onward) the model is also graded against
the market itself: Vegas's favorite, and Vegas's de-vigged win probability.

Usage:
    python3 train_on_nba_data.py --db nba_real.db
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

# Every candidate is something the research (and the betting-article) says should matter, built only from
# information known before tip-off.
FEATURE_SETS = {
    "win% only":                   ["win_pct_diff"],
    "Elo only":                    ["elo_diff"],
    "net rating only":             ["net_diff"],
    "net + recent form":           ["net_diff", "net_l10_diff"],
    "Elo + net":                   ["elo_diff", "net_diff"],
    "four factors only":           ["efg_diff", "tov_diff", "orb_diff", "ftr_diff"],
    "net + four factors":          ["net_diff", "efg_diff", "tov_diff", "orb_diff", "ftr_diff"],
    "net + rest":                  ["net_diff", "b2b_diff", "rest_diff"],
    "net + availability (minutes)": ["net_diff", "miss_min_diff"],
    "net + availability (value)":  ["net_diff", "miss_val_diff"],
    "net + rest + availability":   ["net_diff", "b2b_diff", "miss_val_diff"],
    "Elo + net + rest + avail":    ["elo_diff", "net_diff", "b2b_diff", "miss_val_diff"],
    "everything":                  ["elo_diff", "net_diff", "net_l10_diff", "efg_diff", "tov_diff", "orb_diff", "ftr_diff",
                                    "b2b_diff", "rest_diff", "density_diff", "miss_min_diff", "miss_val_diff", "pace_diff"],
}


def implied(american):
    a = pd.to_numeric(american, errors="coerce")
    return np.where(a > 0, 100 / (a + 100), np.where(a < 0, -a / (-a + 100), np.nan))


def load_and_clean(db_path):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM real_games", conn)
    conn.close()
    n = len(df)
    # Cold start: the very first weeks of the very first season have no history for anyone.
    first = df["season"].min()
    df = df[~((df["season"] == first) & ((df["h_gp"] < 8) | (df["a_gp"] < 8)))]
    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    for c in ("home_spread", "total", "home_ml", "away_ml"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # Market probability (de-vigged moneyline) where we have real closing prices.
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
    """Predict each season from a model trained only on earlier seasons. Returns per-game probabilities."""
    out = pd.Series(np.nan, index=df.index)
    for season in sorted(df["season"].unique()):
        if season < FIRST_TEST_SEASON:
            continue
        train, test = df[df["season"] < season], df[df["season"] == season]
        model = _fit(train, features)
        out.loc[test.index] = model.predict_proba(test[features].astype(float))[:, 1]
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

    # Honest yardsticks
    home_rate = df[df["season"] < FIRST_TEST_SEASON]["home_won"].mean()
    base_home = score(y, pd.Series(home_rate, index=scored.index))
    mk = scored[scored["mkt_prob_home"].notna()]
    market = score(mk["home_won"], mk["mkt_prob_home"]) if len(mk) else None

    # Choose: lowest walk-forward log loss; among sets within 0.0005 of the best, the one with fewest features.
    best_ll = min(r["ll"] for r in results.values())
    near = [(len(r["features"]), r["ll"], n) for n, r in results.items() if r["ll"] <= best_ll + 0.0005]
    winner = sorted(near)[0][2]

    if verbose:
        print(f"\nWalk-forward over {int(scored['season'].min())}-{int(scored['season'].max())} "
              f"({len(scored)} games). Home team wins {y.mean():.1%} of these.")
        print(f"{'feature set':<32}{'accuracy':>9}{'log loss':>10}{'brier':>8}")
        print(f"{'always pick the home team':<32}{base_home['acc']:>9.3f}{base_home['ll']:>10.4f}{base_home['brier']:>8.4f}")
        for name, r in sorted(results.items(), key=lambda kv: kv[1]["ll"]):
            tag = "  <-- chosen" if name == winner else ""
            print(f"{name:<32}{r['acc']:>9.3f}{r['ll']:>10.4f}{r['brier']:>8.4f}{tag}")
        if market:
            fav_acc = accuracy_score(mk["home_won"], mk["mkt_prob_home"] >= 0.5)
            print(f"\nReal market (de-vigged closing moneyline), {len(mk)} games: accuracy {market['acc']:.3f}, "
                  f"log loss {market['ll']:.4f}, brier {market['brier']:.4f}")
            mine = results[winner]["p"].loc[mk.index]
            m = score(mk["home_won"], mine)
            print(f"Chosen model on those same games:                     accuracy {m['acc']:.3f}, "
                  f"log loss {m['ll']:.4f}, brier {m['brier']:.4f}")

    features = FEATURE_SETS[winner]
    df["p_model"] = np.nan                         # out-of-sample (walk-forward) probability the chosen model gave each game
    df.loc[scored.index, "p_model"] = results[winner]["p"]
    final = _fit(df, features)
    clf = final.named_steps["logisticregression"]
    coefs = dict(zip(features, [float(c) for c in clf.coef_[0]]))
    zero = pd.DataFrame([[0.0] * len(features)], columns=features)
    # (scaler centres on the training mean, so "zero" here is the average team matchup, not exactly tied)
    chosen = results[winner]
    stats = {
        "n_games": int(len(df)), "date_range": [df["game_date"].min(), df["game_date"].max()],
        "features": features, "feature_set": winner, "coefficients": coefs,
        "model_accuracy": chosen["acc"], "log_loss": chosen["ll"], "brier_score": chosen["brier"],
        "home_win_rate": float(df["home_won"].mean()),
        "baseline_accuracy": base_home["acc"],
        "test_games": int(len(scored)), "test_seasons": [int(scored["season"].min()), int(scored["season"].max())],
        "market": ({"games": int(len(mk)), "accuracy": market["acc"], "log_loss": market["ll"], "brier": market["brier"],
                    "model_accuracy_same_games": score(mk["home_won"], chosen["p"].loc[mk.index])["acc"],
                    "model_log_loss_same_games": score(mk["home_won"], chosen["p"].loc[mk.index])["ll"]} if market else None),
        "candidates": [{"name": n, "features": r["features"], "accuracy": r["acc"], "log_loss": r["ll"]}
                       for n, r in sorted(results.items(), key=lambda kv: kv[1]["ll"])],
    }
    return final, df, stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="nba_real.db")
    evaluate(ap.parse_args().db)
