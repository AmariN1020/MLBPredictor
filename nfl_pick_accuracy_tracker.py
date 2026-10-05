"""
nfl_pick_accuracy_tracker.py

NFL counterpart to pick_accuracy_tracker.py (MLB): how the model's picks have actually
done this season, graded the same honest out-of-sample way -- train ONCE on every game
from seasons strictly before the one being graded, then score each of this season's
games against the real result. Never retrains on the games being graded.

Also grades "just pick the Vegas favorite" on the same games (real closing spread from
nflverse's schedule data) as an honest yardstick.

Known limitations, disclosed on the page:
  - A team's first game of a season has no point-differential history yet, so Week 1
    can't be picked (same gap the model itself has).
  - The starting-QB-missing feature here is built from who actually played that week
    (the box score), where a live pick only knows the injury report -- so a QB who was a
    late scratch flatters those games slightly.
"""
import datetime

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_on_nfl_data import load_and_clean


def compute_season_pick_accuracy(db_path, season, features, team_names, top_n=3, start_date=None):
    """start_date (YYYY-MM-DD): only count games on/after it -- the date the site began
    publishing these picks live, so the record only covers picks made before kickoff,
    not weeks reconstructed after the fact."""
    df = load_and_clean(db_path)
    train_df = df[df["season"] < season]
    test_df = df[df["season"] == season].copy()
    if start_date:
        test_df = test_df[test_df["gameday"] >= start_date].copy()
    if train_df.empty or test_df.empty:
        return {"available": False, "reason": "No graded games yet -- the first picks are still waiting on results."}

    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    grid = GridSearchCV(pipe, {"logisticregression__C": [0.01, 0.1, 1.0, 10.0]},
                         cv=TimeSeriesSplit(n_splits=5), scoring="neg_log_loss")
    grid.fit(train_df[features].astype(float), train_df["home_won"])
    model = grid.best_estimator_

    probs = model.predict_proba(test_df[features].astype(float))[:, 1]
    test_df["prob_home"] = probs
    test_df["pred_home"] = (probs >= 0.5).astype(int)
    test_df["correct"] = (test_df["pred_home"] == test_df["home_won"]).astype(int)
    test_df["confidence"] = (test_df["prob_home"] - 0.5).abs()

    # Closing spread: positive means the home team is favored (verified against the real
    # moneylines in the same table). A pick'em (0) or missing line has no favorite to grade.
    has_line = test_df["spread_line"].notna() & (test_df["spread_line"] != 0)
    test_df["vegas_correct"] = ((test_df["spread_line"] > 0).astype(int) == test_df["home_won"]).astype(int)
    test_df.loc[~has_line, "vegas_correct"] = None

    top_idx = (test_df.sort_values("confidence", ascending=False)
               .groupby("week").head(top_n).index)
    test_df["is_top_pick"] = test_df.index.isin(top_idx)

    by_week = []
    for week, wk in test_df.groupby("week"):
        top = wk[wk["is_top_pick"]]
        by_week.append({
            "week": int(week),
            "top_correct": int(top["correct"].sum()), "top_total": int(len(top)),
            "overall_correct": int(wk["correct"].sum()), "overall_total": int(len(wk)),
        })

    games = []
    for _, r in test_df.sort_values(["week", "confidence"], ascending=[False, False]).iterrows():
        home_pick = bool(r["pred_home"])
        home, away = r["home_team"], r["away_team"]
        games.append({
            "week": int(r["week"]), "date": r["gameday"],
            "home_team": home, "away_team": away,
            "home_name": team_names.get(home, home), "away_name": team_names.get(away, away),
            "home_score": int(r["home_score"]), "away_score": int(r["away_score"]),
            "pick": team_names.get(home if home_pick else away, home if home_pick else away),
            "pick_prob": float(r["prob_home"] if home_pick else 1 - r["prob_home"]),
            "correct": bool(r["correct"]), "is_top_pick": bool(r["is_top_pick"]),
        })

    top_all = test_df[test_df["is_top_pick"]]
    vegas = test_df["vegas_correct"].dropna()
    vegas_same = test_df[test_df["vegas_correct"].notna()]
    return {
        "available": True, "season": int(season), "start_date": start_date,
        "games": games, "by_week": by_week,
        "top_n": top_n, "features": features,
        "top_correct": int(top_all["correct"].sum()), "top_total": int(len(top_all)),
        "top_accuracy": float(top_all["correct"].mean()) if len(top_all) else None,
        "overall_correct": int(test_df["correct"].sum()), "overall_total": int(len(test_df)),
        "overall_accuracy": float(test_df["correct"].mean()),
        "vegas_correct": int(vegas.sum()), "vegas_total": int(len(vegas)),
        "vegas_accuracy": float(vegas.mean()) if len(vegas) else None,
        "model_on_vegas_games": float(vegas_same["correct"].mean()) if len(vegas_same) else None,
        "train_through_season": int(train_df["season"].max()), "n_train_games": int(len(train_df)),
        "computed_at": datetime.datetime.now().isoformat(),
    }
