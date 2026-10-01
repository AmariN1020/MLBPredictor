"""
ingest_nfl_stats.py

Real ingestion against nflverse's public data releases (github.com/nflverse/nflverse-data) --
no auth needed, free, updates within hours of games (verified live: same-day data for a
Monday Night game checked the morning after). Builds nfl_real.db, same spirit as
ingest_mlb_stats.py: a `real_games` table of completed games with point-in-time features,
and an `upcoming_games` table of the current/near-term schedule.

Every feature here is computed point-in-time: only using information that existed strictly
before the game being featurized. Season resets each year -- a Week 1 game "knows" nothing
about the team's performance in a PRIOR season, same convention as the MLB pipeline.

Two source files, both plain CSVs, no pagination or rate limits:
  - schedules/games.csv -- one row per game, every season 1999-present, including real
    historical betting lines (spread_line, moneylines) and rest days.
  - stats_team/stats_team_week_{season}.csv -- one row per team per week, offensive EPA
    (passing/rushing/receiving) and raw box-score-level stats, plus `opponent_team` --
    which is what lets us reconstruct each team's DEFENSIVE epa allowed (team X's defense
    allowed exactly what team X's opponent generated on offense that week) without needing
    play-by-play.

Usage:
    pip install requests pandas
    python3 ingest_nfl_stats.py --seasons 2015,2016,...,2026 --db nfl_real.db
"""
import argparse
import sqlite3
import time
from collections import defaultdict
from datetime import datetime

import pandas as pd
import requests

RELEASE_BASE = "https://github.com/nflverse/nflverse-data/releases/download"
SESSION = requests.Session()
SESSION.trust_env = False  # same reasoning as ingest_mlb_stats.py: skip netrc/proxy lookups


def _get_csv(path, **kwargs):
    """Downloads one nflverse release CSV, following the redirect to the actual CDN asset."""
    for attempt in range(3):
        r = SESSION.get(f"{RELEASE_BASE}/{path}", timeout=30, allow_redirects=True)
        if r.status_code == 200:
            from io import StringIO
            return pd.read_csv(StringIO(r.text), low_memory=False, **kwargs)
        time.sleep(1.5 * (attempt + 1))
    r.raise_for_status()


def fetch_games():
    """Every game 1999-present, one row per game (regular season + postseason both included,
    distinguished by game_type). Includes real historical betting lines and rest days --
    both used as-is below, never re-derived, since nflverse already computes them correctly."""
    df = _get_csv("schedules/games.csv")
    return df


def fetch_team_week_stats(season):
    """One row per team per week for a season -- offensive EPA/box-score stats, plus which
    opponent they played (opponent_team), which is what lets us derive defensive EPA
    allowed (see compute_point_in_time_features)."""
    return _get_csv(f"stats_team/stats_team_week_{season}.csv")


def fetch_injuries(season):
    """Official weekly injury report (practice + game status), one CSV per season under the
    'injuries' release tag -- verified live (season-specific filename, e.g. injuries_2026.csv,
    not a single combined file). Teams file these Wed-Fri, so unlike the season-long stat
    tables above this is fetched fresh on every refresh rather than merged into the db."""
    return _get_csv(f"injuries/injuries_{season}.csv")


def fetch_player_week_stats(season):
    """One row per player per week -- passing/rushing/receiving box score, plus which
    opponent they faced that week (opponent_team). Used for player props (QB passing
    yards, WR receiving yards, etc.) and for computing each DEFENSE's point-in-time
    allowed-rate by position (same "opponent_team tells you who played defense" trick as
    compute_point_in_time_team_features), NOT for the team win model."""
    return _get_csv(f"stats_player/stats_player_week_{season}.csv")


PLAYER_STAT_COLUMNS = ["passing_yards", "passing_tds", "passing_interceptions",
                       "carries", "rushing_yards", "rushing_tds",
                       "receptions", "targets", "receiving_yards", "receiving_tds"]


def build_player_games_table(seasons, db_path):
    """Stores raw weekly player stat rows (one per player per week) -- the source of truth
    the live props engine builds point-in-time rates and defense-allowed-by-position from
    at request time, same division of labor as ingest_mlb_stats' game logs (raw storage
    here, point-in-time math happens in app.py, since there are many stat x position
    combinations and precomputing all of them into the db isn't worth it)."""
    frames = []
    for s in seasons:
        try:
            df = fetch_player_week_stats(s)
            frames.append(df)
        except Exception as e:
            print(f"  {s}: player-week stats unavailable ({e})")
    if not frames:
        return
    combined_new = pd.concat(frames, ignore_index=True)
    keep = ["player_id", "player_display_name", "position", "position_group", "team",
            "opponent_team", "season", "week", "season_type"] + PLAYER_STAT_COLUMNS
    combined_new = combined_new[[c for c in keep if c in combined_new.columns]]

    conn = sqlite3.connect(db_path)
    updated_seasons = set(seasons)
    try:
        existing = pd.read_sql("SELECT * FROM player_games", conn)
        kept = existing[~existing["season"].isin(updated_seasons)]
        combined = pd.concat([kept, combined_new], ignore_index=True, sort=False)
    except Exception:
        kept, combined = combined_new.iloc[0:0], combined_new
    combined.to_sql("player_games", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()
    print(f"player_games: kept {len(kept)} existing rows, wrote {len(combined_new)} fresh "
          f"for {sorted(updated_seasons)} -> {len(combined)} total")


def compute_point_in_time_team_features(games_df, team_week_df):
    """Builds win_pct/pyth_pct (from games_df, season-scoped) and offensive/defensive EPA
    (from team_week_df, season-scoped) for every team entering every game, using only
    games/weeks strictly before the one being featurized. Same "no look-ahead" discipline
    as ingest_mlb_stats.compute_point_in_time_record."""
    games_df = games_df.sort_values(["season", "week"]).reset_index(drop=True)

    # --- win% / Pythagorean, from games_df alone (mirrors MLB's compute_point_in_time_record) ---
    games_by_team_season = defaultdict(list)
    win_pct_diff, pyth_diff = [], []
    for _, g in games_df.iterrows():
        key_h, key_a = (g["season"], g["home_team"]), (g["season"], g["away_team"])
        prior_h, prior_a = games_by_team_season[key_h], games_by_team_season[key_a]

        def stats(prior):
            if not prior:
                return None, None
            w = sum(1 for p in prior if p["won"])
            pf = sum(p["pf"] for p in prior)
            pa = sum(p["pa"] for p in prior)
            return w / len(prior), (pf ** 2) / (pf ** 2 + pa ** 2) if (pf or pa) else 0.5

        h_wp, h_py = stats(prior_h)
        a_wp, a_py = stats(prior_a)
        win_pct_diff.append(h_wp - a_wp if h_wp is not None and a_wp is not None else None)
        pyth_diff.append(h_py - a_py if h_py is not None and a_py is not None else None)
        games_by_team_season[key_h].append({"won": g["home_won"] == 1, "pf": g["home_score"], "pa": g["away_score"]})
        games_by_team_season[key_a].append({"won": g["home_won"] == 0, "pf": g["away_score"], "pa": g["home_score"]})
    games_df["win_pct_diff"] = win_pct_diff
    games_df["pyth_diff"] = pyth_diff

    # --- offensive/defensive EPA, from team_week_df ---
    # Defensive EPA allowed for team X in week W = the EPA that whoever X played THAT week
    # generated on offense -- i.e., every row where opponent_team == X IS a measurement of
    # X's defense. No separate defensive dataset needed.
    tw = team_week_df.sort_values(["season", "week"]).reset_index(drop=True)
    off_hist, def_hist = defaultdict(list), defaultdict(list)  # (season, team) -> [epa,...]
    off_epa_by_game, def_epa_by_game = {}, {}
    for _, r in tw.iterrows():
        key = (r["season"], r["team"])
        opp_key = (r["season"], r["opponent_team"])
        total_epa = (r.get("passing_epa") or 0) + (r.get("rushing_epa") or 0)
        off_epa_by_game[(r["season"], r["week"], r["team"])] = sum(off_hist[key]) / len(off_hist[key]) if off_hist[key] else None
        def_epa_by_game[(r["season"], r["week"], r["opponent_team"])] = sum(def_hist[opp_key]) / len(def_hist[opp_key]) if def_hist[opp_key] else None
        off_hist[key].append(total_epa)
        def_hist[opp_key].append(total_epa)  # this row's offensive output is the OPPONENT's allowed defense

    def net_epa_entering(season, week, team):
        """Point-in-time: this team's own offensive EPA/game so far, minus how much EPA
        their defense has been allowing so far (positive = net-better team)."""
        off = off_epa_by_game.get((season, week, team))
        deff = def_epa_by_game.get((season, week, team))
        if off is None or deff is None:
            return None
        return off - deff

    net_epa_diff = []
    for _, g in games_df.iterrows():
        h = net_epa_entering(g["season"], g["week"], g["home_team"])
        a = net_epa_entering(g["season"], g["week"], g["away_team"])
        net_epa_diff.append(h - a if h is not None and a is not None else None)
    games_df["net_epa_diff"] = net_epa_diff

    games_df["rest_diff"] = games_df["home_rest"] - games_df["away_rest"]
    return games_df


def build_dataset(seasons, db_path):
    """seasons: list of ints. Pulls games.csv once (covers everything), team-week stats
    once per season, computes point-in-time features, and replaces the `real_games` /
    `upcoming_games` tables for exactly the requested seasons (merge-by-season, same
    pattern as ingest_mlb_stats.py -- re-running one season doesn't touch the others)."""
    print("Fetching games (all seasons, one file)...")
    all_games = fetch_games()
    all_games = all_games[all_games["season"].isin(seasons)].copy()

    print(f"Fetching team-week stats for {seasons}...")
    team_week_frames = []
    for s in seasons:
        try:
            team_week_frames.append(fetch_team_week_stats(s))
        except Exception as e:
            print(f"  {s}: team-week stats unavailable yet ({e}) -- EPA will be missing for this season")
    team_week_df = pd.concat(team_week_frames, ignore_index=True) if team_week_frames else pd.DataFrame()

    completed = all_games[(all_games["game_type"] == "REG") & all_games["home_score"].notna()].copy()
    upcoming = all_games[all_games["home_score"].isna()].copy()
    print(f"  -> {len(completed)} completed regular-season games, {len(upcoming)} upcoming")

    completed["home_won"] = (completed["home_score"] > completed["away_score"]).astype(int)
    completed = compute_point_in_time_team_features(completed, team_week_df) if not team_week_df.empty else completed

    keep_cols = ["game_id", "season", "week", "gameday", "weekday", "gametime", "home_team", "away_team",
                 "home_score", "away_score", "home_won", "home_rest", "away_rest",
                 "spread_line", "home_moneyline", "away_moneyline",
                 "win_pct_diff", "pyth_diff", "net_epa_diff", "rest_diff"]
    completed = completed[[c for c in keep_cols if c in completed.columns]]

    upcoming_cols = ["game_id", "season", "week", "gameday", "weekday", "gametime", "home_team", "away_team",
                      "home_rest", "away_rest", "spread_line"]
    upcoming = upcoming[[c for c in upcoming_cols if c in upcoming.columns]]

    conn = sqlite3.connect(db_path)
    updated_seasons = set(seasons)

    if not completed.empty:
        try:
            existing = pd.read_sql("SELECT * FROM real_games", conn)
            kept = existing[~existing["season"].isin(updated_seasons)]
            combined = pd.concat([kept, completed], ignore_index=True, sort=False)
        except Exception:
            kept, combined = completed.iloc[0:0], completed
        combined.to_sql("real_games", conn, if_exists="replace", index=False)
        print(f"real_games: kept {len(kept)} existing rows, wrote {len(completed)} fresh "
              f"for {sorted(updated_seasons)} -> {len(combined)} total")

    if not upcoming.empty:
        try:
            existing_up = pd.read_sql("SELECT * FROM upcoming_games", conn)
            kept_up = existing_up[~existing_up["season"].isin(updated_seasons)]
            combined_up = pd.concat([kept_up, upcoming], ignore_index=True, sort=False)
        except Exception:
            kept_up, combined_up = upcoming.iloc[0:0], upcoming
        combined_up.to_sql("upcoming_games", conn, if_exists="replace", index=False)
        print(f"upcoming_games: kept {len(kept_up)} existing rows, wrote {len(upcoming)} "
              f"fresh -> {len(combined_up)} total")

    conn.commit()
    conn.close()

    print(f"Fetching player-week stats for {seasons}...")
    build_player_games_table(seasons, db_path)

    print(f"Done -- updated season(s) {sorted(updated_seasons)} in {db_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", required=True, help="comma-separated years, e.g. 2015,2016,2017")
    parser.add_argument("--db", default="nfl_real.db")
    args = parser.parse_args()
    build_dataset([int(s) for s in args.seasons.split(",")], args.db)
