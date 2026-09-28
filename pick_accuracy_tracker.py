"""
pick_accuracy_tracker.py

Rolling "top-N-most-confident-picks-per-day" accuracy over a trailing window, computed
the same honest out-of-sample way as every manual accuracy check done on this project:
train ONCE on everything strictly before the window starts, then score the model's actual
picks across each day in the window against real outcomes. Never retrains on the games
being graded.

Meant to be recomputed daily (see app.py's pick_accuracy_loop) -- the window and the train
cutoff both roll forward a day at a time, so the number shown in the UI is always "as of
whenever this last ran," not a one-time snapshot.
"""
import datetime
import sqlite3

import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from train_on_real_data import (load_and_clean, build_features, FEATURE_SETS,
                                 cross_validated_eval, _NOT_LIVE_ELIGIBLE)


def _records_entering_each_game(df):
    """{(game_pk, 'home'|'away'): 'W-L'} -- each team's same-season record BEFORE that
    game's date (games on the same date, e.g. doubleheaders, don't count as prior)."""
    home = df[["game_pk", "season", "official_date", "home_team_id", "home_won"]].rename(
        columns={"home_team_id": "team_id", "home_won": "won"})
    home["side"] = "home"
    away = df[["game_pk", "season", "official_date", "away_team_id", "home_won"]].rename(
        columns={"away_team_id": "team_id"})
    away["won"] = 1 - away["home_won"].astype(int)
    away["side"] = "away"
    long = pd.concat([home[["game_pk", "season", "official_date", "team_id", "won", "side"]],
                      away[["game_pk", "season", "official_date", "team_id", "won", "side"]]],
                     ignore_index=True)
    long["won"] = long["won"].astype(int)
    daily = (long.groupby(["team_id", "season", "official_date"])["won"]
             .agg(w="sum", g="count").reset_index().sort_values(["team_id", "season", "official_date"]))
    daily["w_before"] = daily.groupby(["team_id", "season"])["w"].cumsum() - daily["w"]
    daily["g_before"] = daily.groupby(["team_id", "season"])["g"].cumsum() - daily["g"]
    lookup = {(r.team_id, r.season, r.official_date): (int(r.w_before), int(r.g_before - r.w_before))
              for r in daily.itertuples()}
    out = {}
    for r in long.itertuples():
        w, l = lookup[(r.team_id, r.season, r.official_date)]
        out[(r.game_pk, r.side)] = f"{w}-{l}"
    return out


def compute_rolling_pick_accuracy(db_path, window_days=14, top_n=3):
    df = load_and_clean(db_path)
    df = build_features(df)

    all_dates = sorted(df["official_date"].unique())
    if len(all_dates) < window_days + 5:
        return {"available": False, "reason": "not enough completed-game history yet"}

    window_dates = all_dates[-window_days:]
    cutoff = window_dates[0]

    train_df = df[df["official_date"] < cutoff].reset_index(drop=True)
    test_df = df[df["official_date"].isin(window_dates)].reset_index(drop=True)
    if train_df.empty or test_df.empty:
        return {"available": False, "reason": "not enough games in the window"}

    # Pick the feature set the SAME honest way evaluate() does, but using only the
    # pre-window data -- so the window being graded never leaks into which features
    # or which model get used to grade it.
    live_eligible = [n for n in FEATURE_SETS if n not in _NOT_LIVE_ELIGIBLE]
    ablation = {name: cross_validated_eval(train_df, FEATURE_SETS[name],
                                            label=f"[pick-accuracy] {name}")
                for name in live_eligible}
    winner = min(live_eligible, key=lambda n: ablation[n]["ll"])
    features = FEATURE_SETS[winner]

    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    grid = GridSearchCV(pipe, {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]},
                         cv=TimeSeriesSplit(n_splits=5), scoring="neg_log_loss")
    grid.fit(train_df[features].astype(float), train_df["home_won"])
    model = grid.best_estimator_

    X_test = test_df[features].astype(float)
    probs = model.predict_proba(X_test)[:, 1]
    test_df = test_df.copy()
    test_df["prob_home"] = probs
    test_df["pred"] = (probs >= 0.5).astype(int)
    test_df["correct"] = (test_df["pred"] == test_df["home_won"]).astype(int)
    test_df["confidence"] = (test_df["prob_home"] - 0.5).abs()

    topn = test_df.sort_values("confidence", ascending=False).groupby("official_date").head(top_n)

    by_day = []
    for date in window_dates:
        day_all = test_df[test_df["official_date"] == date]
        if day_all.empty:
            continue
        day_top = topn[topn["official_date"] == date]
        by_day.append({
            "date": date,
            "top_correct": int(day_top["correct"].sum()), "top_total": int(len(day_top)),
            "overall_correct": int(day_all["correct"].sum()), "overall_total": int(len(day_all)),
        })

    # Per-game detail for the "recent results" view: final score, who the model picked
    # (reconstructed from the pre-window model, same as the accuracy numbers -- we don't
    # persist day-of predictions), and whether it was one of that day's top-N picks.
    top_pks = set(topn["game_pk"])
    # Records use the RAW table (not the cleaned training frame, which drops early-season
    # rows missing stats) so W-L counts every completed game.
    conn = sqlite3.connect(db_path)
    raw = pd.read_sql("SELECT game_pk, season, official_date, home_team_id, away_team_id, home_won "
                      "FROM real_games", conn)
    conn.close()
    records = _records_entering_each_game(raw)
    games = []
    for _, r in test_df.sort_values(["official_date", "confidence"], ascending=[False, False]).iterrows():
        home_pick = bool(r["pred"])
        pick_prob = r["prob_home"] if home_pick else 1 - r["prob_home"]
        games.append({
            "game_pk": int(r["game_pk"]),
            "home_team_id": int(r["home_team_id"]), "away_team_id": int(r["away_team_id"]),
            # ERA and record are point-in-time (as of the morning of the game), the same
            # values the model saw -- not end-of-season numbers.
            "home_era": float(r["home_starter_era"]), "away_era": float(r["away_starter_era"]),
            "home_record": records.get((r["game_pk"], "home")),
            "away_record": records.get((r["game_pk"], "away")),
            "date": r["official_date"],
            "home_name": r["home_name"], "away_name": r["away_name"],
            "home_score": int(r["home_score"]), "away_score": int(r["away_score"]),
            "pick": r["home_name"] if home_pick else r["away_name"],
            "pick_prob": float(pick_prob),
            "correct": bool(r["correct"]),
            "is_top_pick": r["game_pk"] in top_pks,
        })

    return {
        "available": True,
        "games": games,
        "computed_at": datetime.datetime.now().isoformat(),
        "window_days": window_days,
        "top_n": top_n,
        "date_range": [window_dates[0], window_dates[-1]],
        "train_cutoff": cutoff,
        "feature_set": winner,
        "top_correct": int(topn["correct"].sum()), "top_total": int(len(topn)),
        "top_accuracy": float(topn["correct"].mean()) if len(topn) else None,
        "overall_correct": int(test_df["correct"].sum()), "overall_total": int(len(test_df)),
        "overall_accuracy": float(test_df["correct"].mean()) if len(test_df) else None,
        "by_day": by_day,
    }
