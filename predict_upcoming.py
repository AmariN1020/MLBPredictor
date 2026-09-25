"""
predict_upcoming.py

Sanity-check the trained model against real, not-yet-played games: trains the
same model as train_on_real_data.py, pulls today's probable-pitcher ERAs and
current standings live from the MLB Stats API, and prints a home-win
probability for every game in the `upcoming_games` table.

This intentionally recomputes win_pct/era fresh at prediction time rather than
reading anything from `upcoming_games` itself -- that table only stores
identity (teams, date, probable pitchers), never stats, so there's nothing
outcome-shaped to accidentally leak into a prediction.

Usage:
    python3 predict_upcoming.py --db mlb_real.db
"""
import argparse
import sqlite3

import pandas as pd

from ingest_mlb_stats import (fetch_standings, fetch_pitcher_stats, fetch_team_offense_live,
                               fetch_pitcher_hand, fetch_teams, fetch_game_bullpen_ip)
from train_on_real_data import evaluate
from team_form_features import compute_live_form_all


def load_upcoming(db_path):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM upcoming_games", conn)
    conn.close()
    return df.sort_values("official_date").reset_index(drop=True)


def compute_bullpen_fatigue_all(season_games, team_ids):
    """Same live "last 3 games" bullpen-fatigue calc as app.py's compute_live_bullpen_fatigue_all
    -- kept as its own small copy here rather than importing app.py (which would also spin
    up its Flask app object) for what's meant to stay a standalone CLI sanity-check."""
    games_by_team = {}
    for _, g in season_games.sort_values("official_date").iterrows():
        games_by_team.setdefault(g["home_team_id"], []).append(g)
        games_by_team.setdefault(g["away_team_id"], []).append(g)

    boxscore_cache, result = {}, {}
    for tid in team_ids:
        recent = games_by_team.get(tid, [])[-3:]
        total, n = 0.0, 0
        for g in recent:
            pk = g["game_pk"]
            if pk not in boxscore_cache:
                boxscore_cache[pk] = fetch_game_bullpen_ip(pk)
            side = "home" if g["home_team_id"] == tid else "away"
            ip = boxscore_cache[pk].get(side)
            if ip is not None:
                total += ip
                n += 1
        result[tid] = (total / n) if n else None
    return result


def predict(db_path, season):
    print("Training model on completed games...\n")
    model, _, stats = evaluate(db_path)
    features = stats["features"]

    upcoming = load_upcoming(db_path)
    if upcoming.empty:
        print("\nNo upcoming games in the table -- re-run ingest_mlb_stats.py with a "
              "--end date past today to pick some up.")
        return

    print(f"\nFetching current standings for {season}...")
    standings = fetch_standings(season)

    team_ids = set(upcoming["home_team_id"]) | set(upcoming["away_team_id"])
    print(f"Fetching team offense for {len(team_ids)} teams...")
    team_offense = {tid: fetch_team_offense_live(int(tid), season) for tid in team_ids}

    # Only bother with bullpen fatigue / team form if the deployed feature set actually
    # needs one of them -- both require pulling this season's completed games first.
    needs_form = any(f in features for f in ("bullpen_fatigue_diff", "rest_days_diff",
                                              "streak_diff", "runs_trend_diff"))
    bullpen_fatigue, team_form = {}, {}
    if needs_form:
        print("Loading this season's completed games for bullpen fatigue / team form...")
        conn = sqlite3.connect(db_path)
        real_games = pd.read_sql("SELECT * FROM real_games", conn)
        conn.close()
        season_games = real_games[real_games["season"] == season] if "season" in real_games.columns \
            else real_games
        if "bullpen_fatigue_diff" in features:
            print("Fetching bullpen fatigue (last 3 games)...")
            bullpen_fatigue = compute_bullpen_fatigue_all(season_games, team_ids)
        if any(f in features for f in ("rest_days_diff", "streak_diff", "runs_trend_diff")):
            teams = fetch_teams()
            team_form = compute_live_form_all([t for t in teams if t["team_id"] in team_ids], season_games)

    pitcher_cache, hand_cache = {}, {}
    def get_pitcher(pid):
        if pid is None:
            return None
        if pid not in pitcher_cache:
            pitcher_cache[pid] = fetch_pitcher_stats(pid, season)
            fetch_pitcher_hand(pid, hand_cache)
        return pitcher_cache[pid]

    print(f"Predicting {len(upcoming)} upcoming games...\n")
    rows = []
    skipped = 0
    for _, g in upcoming.iterrows():
        home = standings.get(g["home_team_id"], {})
        away = standings.get(g["away_team_id"], {})
        home_p = get_pitcher(g["home_probable_pitcher_id"])
        away_p = get_pitcher(g["away_probable_pitcher_id"])
        home_off = team_offense.get(g["home_team_id"], {})
        away_off = team_offense.get(g["away_team_id"], {})
        away_hand = hand_cache.get(g["away_probable_pitcher_id"])
        home_hand = hand_cache.get(g["home_probable_pitcher_id"])
        home_fatigue, away_fatigue = bullpen_fatigue.get(g["home_team_id"]), bullpen_fatigue.get(g["away_team_id"])
        home_form, away_form = team_form.get(g["home_team_id"], {}), team_form.get(g["away_team_id"], {})

        # Build exactly the feature set the ablation in evaluate() picked, in the same
        # column order it was trained with -- sklearn matches by position, not by name.
        values = {
            "win_pct_diff": home.get("win_pct", None) - away.get("win_pct") if home.get("win_pct") is not None and away.get("win_pct") is not None else None,
            "pyth_diff": home.get("pyth_pct") - away.get("pyth_pct") if home.get("pyth_pct") is not None and away.get("pyth_pct") is not None else None,
            "era_diff": away_p["era"] - home_p["era"] if home_p and away_p else None,
            "fip_diff": away_p["fip"] - home_p["fip"] if home_p and away_p and home_p.get("fip") and away_p.get("fip") else None,
            "team_ops_diff": home_off.get("ops") - away_off.get("ops") if home_off.get("ops") is not None and away_off.get("ops") is not None else None,
            "ops_vs_hand_diff": (
                home_off.get(f"ops_vs_{away_hand.lower()}") - away_off.get(f"ops_vs_{home_hand.lower()}")
                if away_hand and home_hand and home_off.get(f"ops_vs_{away_hand.lower()}") is not None
                and away_off.get(f"ops_vs_{home_hand.lower()}") is not None else None
            ),
            "bullpen_fatigue_diff": (away_fatigue - home_fatigue
                                      if home_fatigue is not None and away_fatigue is not None else None),
            "rest_days_diff": (home_form.get("rest_days") - away_form.get("rest_days")
                                if home_form.get("rest_days") is not None
                                and away_form.get("rest_days") is not None else None),
            "streak_diff": (home_form.get("streak") - away_form.get("streak")
                             if home_form.get("streak") is not None
                             and away_form.get("streak") is not None else None),
            "runs_trend_diff": (home_form.get("runs_trend") - away_form.get("runs_trend")
                                 if home_form.get("runs_trend") is not None
                                 and away_form.get("runs_trend") is not None else None),
        }

        if any(values.get(f) is None for f in features):
            skipped += 1
            continue

        prob_home = model.predict_proba(pd.DataFrame(
            [[values[f] for f in features]], columns=features))[0, 1]

        rows.append({
            "date": g["official_date"], "status": g["status"],
            "matchup": f"{g['away_name']} @ {g['home_name']}",
            "home_win_prob": prob_home,
        })

    if skipped:
        print(f"(skipped {skipped} games -- no probable starter announced yet, so no era_diff to predict from)\n")

    if not rows:
        print("No upcoming games had a full feature set to predict on yet.")
        return

    result = pd.DataFrame(rows).sort_values(["date", "home_win_prob"], ascending=[True, False])
    for _, r in result.iterrows():
        pick = "home" if r["home_win_prob"] >= 0.5 else "away"
        print(f"  {r['date']}  {r['matchup']:<38} home win prob: {r['home_win_prob']:.1%}  (favors {pick})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="mlb_real.db")
    parser.add_argument("--season", type=int, default=2026)
    args = parser.parse_args()
    predict(args.db, args.season)
