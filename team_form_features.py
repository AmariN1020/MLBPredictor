"""
team_form_features.py

Shared point-in-time feature engineering for team "form" signals -- rest days, win/loss
streak length, and recent scoring trend. Computed PURELY from real_games' own columns
(official_date, home/away_team_id, home_won, home/away_score) -- no new API calls, since
all of this is just a different view of data already being pulled for every other feature.

Split into its own module (rather than living in analyze_win_drivers.py or
train_on_real_data.py) so both can import it without a circular import -- train_on_real_data
needs it for the deployed feature set, analyze_win_drivers needs it for the background
research/tracking log, and neither should import the other.

Same "strictly before this game's date" point-in-time convention as every other feature in
ingest_mlb_stats.py -- games on the same calendar date (doubleheaders) don't count as prior
history for each other.
"""
import pandas as pd


def compute_form_features(real_games_df, runs_window=5):
    """Returns a DataFrame keyed by game_pk with, for both home and away teams:
      - rest_days: calendar days since the team's previous game (0 = back-to-back). None
        for a team's first game in the data.
      - streak: signed consecutive-result count entering this game (+3 = won last 3 in a
        row, -2 = lost last 2 in a row). None for a team's first game in the data.
      - runs_trend: average runs scored over the team's last `runs_window` games (fewer if
        that many aren't available yet). None if this is the team's first game.
    """
    home = real_games_df[["game_pk", "official_date", "home_team_id", "home_won", "home_score"]].rename(
        columns={"home_team_id": "team_id", "home_won": "won", "home_score": "runs_scored"})
    away = real_games_df[["game_pk", "official_date", "away_team_id", "home_won", "away_score"]].rename(
        columns={"away_team_id": "team_id", "away_score": "runs_scored"})
    away["won"] = ~real_games_df["home_won"].astype(bool)
    long_df = pd.concat([home, away], ignore_index=True)
    long_df = long_df.sort_values(["team_id", "official_date"]).reset_index(drop=True)

    rest_days, streaks, runs_trends = [], [], []
    for _, grp in long_df.groupby("team_id", sort=False):
        dates = pd.to_datetime(grp["official_date"]).tolist()
        results = grp["won"].tolist()
        scores = grp["runs_scored"].tolist()
        prev_date, cur_streak = None, 0
        scored_history = []
        for i, (d, w, rs) in enumerate(zip(dates, results, scores)):
            rest_days.append((d - prev_date).days - 1 if prev_date is not None else None)
            streaks.append(cur_streak if i > 0 else None)
            runs_trends.append(sum(scored_history[-runs_window:]) / len(scored_history[-runs_window:])
                                if scored_history else None)
            prev_date = d
            scored_history.append(rs)
            if i == 0:
                cur_streak = 1 if w else -1
            elif (cur_streak >= 0) == bool(w):
                cur_streak = cur_streak + 1 if w else cur_streak - 1
            else:
                cur_streak = 1 if w else -1
    long_df["rest_days"] = rest_days
    long_df["streak"] = streaks
    long_df["runs_trend"] = runs_trends

    home_side = long_df.merge(real_games_df[["game_pk", "home_team_id"]],
                               left_on=["game_pk", "team_id"], right_on=["game_pk", "home_team_id"])
    away_side = long_df.merge(real_games_df[["game_pk", "away_team_id"]],
                               left_on=["game_pk", "team_id"], right_on=["game_pk", "away_team_id"])
    out = real_games_df[["game_pk"]].merge(
        home_side[["game_pk", "rest_days", "streak", "runs_trend"]].rename(columns={
            "rest_days": "home_rest_days", "streak": "home_streak", "runs_trend": "home_runs_trend"}),
        on="game_pk")
    out = out.merge(
        away_side[["game_pk", "rest_days", "streak", "runs_trend"]].rename(columns={
            "rest_days": "away_rest_days", "streak": "away_streak", "runs_trend": "away_runs_trend"}),
        on="game_pk")
    return out


def compute_live_form_all(teams, season_games, runs_window=5):
    """Live counterpart for a team's NEXT (not-yet-played) game -- rest days since their
    last completed game, current streak, and recent scoring trend, all as of right now.
    Purely computed from season_games (already loaded, no new API calls), same convention
    as compute_live_bullpen_fatigue_all in app.py."""
    import datetime as _dt

    games_by_team = {}
    for _, g in season_games.sort_values("official_date").iterrows():
        games_by_team.setdefault(g["home_team_id"], []).append(g)
        games_by_team.setdefault(g["away_team_id"], []).append(g)

    today = _dt.date.today()
    result = {}
    for t in teams:
        tid = t["team_id"]
        team_games = games_by_team.get(tid, [])
        if not team_games:
            result[tid] = {"rest_days": None, "streak": None, "runs_trend": None}
            continue

        last_date = pd.to_datetime(team_games[-1]["official_date"]).date()
        rest_days = (today - last_date).days - 1

        cur_streak = 0
        for g in team_games:
            won = bool(g["home_won"]) if g["home_team_id"] == tid else not bool(g["home_won"])
            if cur_streak == 0:
                cur_streak = 1 if won else -1
            elif (cur_streak >= 0) == won:
                cur_streak = cur_streak + 1 if won else cur_streak - 1
            else:
                cur_streak = 1 if won else -1

        recent = team_games[-runs_window:]
        scored = [g["home_score"] if g["home_team_id"] == tid else g["away_score"] for g in recent]
        runs_trend = sum(scored) / len(scored) if scored else None

        result[tid] = {"rest_days": rest_days, "streak": cur_streak, "runs_trend": runs_trend}
    return result
