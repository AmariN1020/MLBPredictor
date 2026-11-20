"""
nfl_site.py

NFL half of the site -- kept in its own module rather than folded into app.py (already a
large MLB-specific file) so the two sports stay cleanly separated. Registers its own
/api/nfl/* routes and keeps its own state dict (NFL_STATE), refreshed the same way as the
MLB side: once at startup, then on a daily background loop.

Scope for this pass: Today (predictions) and Teams (schedule/roster-equivalent) are fully
live. Track record and Live scores are intentionally NOT faked here -- they return an
honest "not available yet" rather than a half-built number, and are the natural next slice
of work (an nfl_pick_accuracy_tracker.py mirroring the MLB one, and live score polling).
"""
import datetime
import math
import re
import sqlite3
import threading
import time
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from flask import jsonify, request

from ingest_nfl_stats import (build_dataset, fetch_games, fetch_injuries, fetch_rosters,
                               STARTER_MISSING_POSITION_GROUPS)
from train_on_nfl_data import evaluate
import nfl_props
import nfl_live_scores
import nfl_sidebar
import nfl_prop_lines
import nfl_prop_record
import nfl_market
from nfl_pick_accuracy_tracker import compute_season_pick_accuracy

NFL_STATE = {"ready": False}

# First game day whose picks were published live before kickoff -- the track record only
# counts games from here on, not weeks reconstructed after the fact.
NFL_TRACK_START_DATE = "2026-10-01"

INJURY_POSITIONS = ["QB", "RB", "WR", "TE"]
INJURY_STATUS_ORDER = {"Out": 0, "Doubtful": 1, "Questionable": 2, "": 3}

# Full team names for display -- games.csv only carries the 2-3 letter abbreviation.
NFL_TEAM_NAMES = {
    "ARI": "Arizona Cardinals", "ATL": "Atlanta Falcons", "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills", "CAR": "Carolina Panthers", "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals", "CLE": "Cleveland Browns", "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos", "DET": "Detroit Lions", "GB": "Green Bay Packers",
    "HOU": "Houston Texans", "IND": "Indianapolis Colts", "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs", "LA": "Los Angeles Rams", "LAC": "Los Angeles Chargers",
    "LV": "Las Vegas Raiders", "MIA": "Miami Dolphins", "MIN": "Minnesota Vikings",
    "NE": "New England Patriots", "NO": "New Orleans Saints", "NYG": "New York Giants",
    "NYJ": "New York Jets", "PHI": "Philadelphia Eagles", "PIT": "Pittsburgh Steelers",
    "SEA": "Seattle Seahawks", "SF": "San Francisco 49ers", "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans", "WAS": "Washington Commanders",
}
NFL_TEAM_COLORS = {
    "ARI": "#97233F", "ATL": "#A71930", "BAL": "#241773", "BUF": "#00338D", "CAR": "#0085CA",
    "CHI": "#0B162A", "CIN": "#FB4F14", "CLE": "#311D00", "DAL": "#003594", "DEN": "#FB4F14",
    "DET": "#0076B6", "GB": "#203731", "HOU": "#03202F", "IND": "#002C5F", "JAX": "#101820",
    "KC": "#E31837", "LA": "#003594", "LAC": "#0080C6", "LV": "#000000", "MIA": "#008E97",
    "MIN": "#4F2683", "NE": "#002244", "NO": "#D3BC8D", "NYG": "#0B2265", "NYJ": "#125740",
    "PHI": "#004C54", "PIT": "#FFB612", "SEA": "#002244", "SF": "#AA0000", "TB": "#D50A0A",
    "TEN": "#4B92DB", "WAS": "#5A1414",
}


def get_current_records(real_games_df, season):
    """{team: {"wins":, "losses":}} as of right now (all completed games this season)."""
    season_games = real_games_df[real_games_df["season"] == season]
    rec = {}
    for _, g in season_games.iterrows():
        for team, won in ((g["home_team"], g["home_won"] == 1), (g["away_team"], g["home_won"] == 0)):
            r = rec.setdefault(team, {"wins": 0, "losses": 0})
            r["wins" if won else "losses"] += 1
    return rec


def build_live_team_stats(real_games_df, season):
    """Current point-in-time win%/pyth% for every team, as of right now -- i.e. entering
    their NEXT (not yet played) game. Same math as ingest_nfl_stats' point-in-time builder,
    just evaluated at "today" instead of at a specific past game's date."""
    season_games = real_games_df[real_games_df["season"] == season]
    out = {}
    for team in set(season_games["home_team"]) | set(season_games["away_team"]):
        games = season_games[(season_games["home_team"] == team) | (season_games["away_team"] == team)]
        if games.empty:
            continue
        wins = pf = pa = 0
        for _, g in games.iterrows():
            is_home = g["home_team"] == team
            won = (g["home_won"] == 1) if is_home else (g["home_won"] == 0)
            wins += int(won)
            pf += g["home_score"] if is_home else g["away_score"]
            pa += g["away_score"] if is_home else g["home_score"]
        n = len(games)
        out[team] = {
            "win_pct": wins / n, "pyth_pct": (pf ** 2) / (pf ** 2 + pa ** 2) if (pf or pa) else 0.5,
            "wins": wins, "losses": n - wins,
            "off_ppg": pf / n, "def_ppg": pa / n,
        }
    return out


def add_rankings(team_stats):
    """Adds 1-32 league rank (1 = best) for win%, point-differential-based Pythagorean%,
    and offense/defense scoring rate, in place -- so a game detail can show "5th in the NFL"
    rather than just a raw number with nothing to compare it against. Offense ranks highest
    points-per-game first; defense ranks FEWEST points allowed first (lower is better)."""
    fields = [("win_pct", "win_pct_rank", True), ("pyth_pct", "pyth_rank", True),
              ("off_ppg", "off_rank", True), ("def_ppg", "def_rank", False)]
    for field, rank_key, best_is_high in fields:
        ordered = sorted(team_stats.items(), key=lambda kv: kv[1][field], reverse=best_is_high)
        for i, (team, _) in enumerate(ordered):
            team_stats[team][rank_key] = i + 1
    return team_stats


def build_injury_report(season):
    """Latest official injury report (QB/RB/WR/TE only), sorted worst-status-first. Returns
    None if the data can't be fetched (e.g. season hasn't started filing reports yet) so the
    caller can show an honest "not available" rather than an empty table."""
    try:
        df = fetch_injuries(season)
    except Exception as e:
        print(f"NFL injuries fetch failed: {e}")
        return None
    df = df[df["position"].isin(INJURY_POSITIONS)]
    if df.empty:
        return None
    latest_week = int(df["week"].max())
    df = df[df["week"] == latest_week].copy()
    df["report_status"] = df["report_status"].fillna("")
    df["_sort"] = df["report_status"].map(INJURY_STATUS_ORDER).fillna(3)
    df = df.sort_values(["_sort", "team", "position"])
    players = []
    for _, r in df.iterrows():
        injury = r.get("report_primary_injury") or r.get("practice_primary_injury") or None
        players.append({
            "team": r["team"], "team_name": NFL_TEAM_NAMES.get(r["team"], r["team"]),
            "player": r["full_name"], "position": r["position"], "player_id": r["gsis_id"],
            "status": r["report_status"] or None,
            "injury": injury if isinstance(injury, str) else None,
            "practice_status": r.get("practice_status") or None,
        })
    return {"week": latest_week, "players": players}


def _eastern_today():
    """Same reasoning as app.py's todays_date(): the server runs on UTC, but "today" for
    an NFL game day has to mean US Eastern, or this fires a day early/late exactly the
    way the MLB live-scores bug did."""
    return datetime.datetime.now(ZoneInfo("America/New_York")).date()


def build_gameday_injury_digest(today=None):
    """Every QB/RB/WR/TE with an actual injury-report status (Out/Doubtful/Questionable),
    grouped by team, for ONLY the teams playing today -- not a full-league dump. Returns
    None if there's no NFL game today at all (nothing to send), or a dict with a human-
    readable "lines" list ready to join into a notification body."""
    today = today or _eastern_today().isoformat()
    todays_games = [p for p in NFL_STATE.get("predictions", {}).values() if p.get("date") == today]
    if not todays_games:
        return None

    teams_today = set()
    for g in todays_games:
        teams_today.add(g["home_team"])
        teams_today.add(g["away_team"])

    injuries = NFL_STATE.get("injuries") or {}
    players = [p for p in injuries.get("players", []) if p["team"] in teams_today and p.get("status")]

    lines = []
    if not players:
        lines.append("No players with an official injury designation for today's games.")
    else:
        by_team = {}
        for p in players:
            by_team.setdefault(p["team"], []).append(p)
        for team in sorted(by_team):
            lines.append(f"{NFL_TEAM_NAMES.get(team, team)}:")
            for p in sorted(by_team[team], key=lambda p: INJURY_STATUS_ORDER.get(p["status"], 9)):
                detail = f" ({p['injury']})" if p.get("injury") else ""
                lines.append(f"  {p['player']} ({p['position']}) -- {p['status']}{detail}")
    return {"date": today, "teams": sorted(teams_today), "lines": lines}


_digest_sent_date = None


def send_gameday_injury_digest():
    digest = build_gameday_injury_digest()
    if digest is None:
        return False  # no NFL game today -- nothing to send
    message = "\n".join(digest["lines"])
    return nfl_live_scores.send_notification(
        title=f"Game day injury report -- {digest['date']}",
        message=message, tags="warning,football", priority="default",
    )


def gameday_digest_loop(send_hour=10):
    """Checks once an hour whether it's past send_hour local (Eastern) time and today's
    digest hasn't gone out yet -- rather than computing an exact sleep-until offset, so
    it keeps working correctly even if the process restarts mid-day. By send_hour, every
    game today (Thursday/Sunday/Monday alike) already has its official injury status
    filed (even a Thursday game's report finalizes the prior day), so there's nothing
    here that's still pending that early."""
    global _digest_sent_date
    while True:
        try:
            now = datetime.datetime.now(ZoneInfo("America/New_York"))
            if now.hour >= send_hour and _digest_sent_date != now.date():
                sent = send_gameday_injury_digest()
                _digest_sent_date = now.date()
                print(f"Gameday injury digest {'sent' if sent else 'skipped (no game today, or NTFY_TOPIC unset)'}")
        except Exception as e:
            print(f"Gameday digest check failed (will retry next cycle): {e}")
        time.sleep(3600)


ROSTER_STATUS_LABELS = {
    "RES": "Reserve (e.g. injured reserve)", "CUT": "Released", "RET": "Retired",
    "DEV": "Practice squad", "EXE": "Exempt list",
}


def build_position_missing_map(db_path, season, injuries, rosters=None):
    """For every team, finds this season's usage leader at QB/RB/WR/TE (same method as
    the historical training feature in ingest_nfl_stats.py, just evaluated as of "now"
    instead of entering a specific past game) and checks two live sources for his status:

    - roster status (ACT/RES/CUT/RET/...) -- posts same-day on a real transaction (e.g.
      placed on injured reserve), so it catches a player who's clearly out well before
      his team has filed a fresh weekly injury report for him (verified live: a player
      who missed last week with no new practice-report entry yet still shows non-'ACT').
    - the official weekly injury report's Out/Doubtful tag -- catches the shorter-term,
      still-on-the-roster case a roster-status check alone would miss.

    qb_missing_diff is the one position proven (via train_on_nfl_data.py's ablation) to
    actually improve the win-probability model, so it feeds the prediction directly;
    rb/wr/te showed no measurable improvement in that same backtest, so they're returned
    for display only -- an honest flag, not a weight we didn't actually verify."""
    injury_by_player = {p["player_id"]: p for p in (injuries or {}).get("players") or []}
    roster_status_by_player = {}
    if rosters is not None and not rosters.empty:
        latest = rosters[rosters["week"] == rosters["week"].max()]
        roster_status_by_player = dict(zip(latest["gsis_id"], latest["status"]))

    conn = sqlite3.connect(db_path)
    pg = pd.read_sql("SELECT player_id, player_display_name, team, position, "
                      "passing_yards, carries, targets FROM player_games WHERE season=?",
                      conn, params=[season])
    conn.close()
    for col in ("passing_yards", "carries", "targets"):
        pg[col] = pg[col].fillna(0.0)

    out = {}
    for team, team_rows in pg.groupby("team"):
        detail = {}
        for pos_key, (positions, stat_col) in STARTER_MISSING_POSITION_GROUPS.items():
            sub = team_rows[team_rows["position"].isin(positions)]
            if sub.empty:
                detail[pos_key] = {"missing": None, "player": None, "status": None}
                continue
            totals = sub.groupby(["player_id", "player_display_name"])[stat_col].sum()
            leader_id, leader_name = totals.idxmax()

            inj = injury_by_player.get(leader_id)
            inj_status = inj["status"] if inj else None
            roster_status = roster_status_by_player.get(leader_id)
            off_roster = roster_status is not None and roster_status != "ACT"

            missing = 1 if (inj_status in ("Out", "Doubtful") or off_roster) else 0
            status = ROSTER_STATUS_LABELS.get(roster_status, roster_status) if off_roster else inj_status
            detail[pos_key] = {"missing": missing, "player": leader_name, "status": status}
        out[team] = detail
    return out


def build_nfl_prediction(g, model, features, team_stats, position_missing=None):
    home, away = g["home_team"], g["away_team"]
    h_stats, a_stats = team_stats.get(home), team_stats.get(away)
    base = {
        "game_id": g["game_id"], "week": int(g["week"]), "date": g["gameday"],
        "weekday": g.get("weekday"), "gametime": g.get("gametime"),
        "home_team": home, "away_team": away,
        "home_name": NFL_TEAM_NAMES.get(home, home), "away_name": NFL_TEAM_NAMES.get(away, away),
        "home_record": f"{h_stats['wins']}-{h_stats['losses']}" if h_stats else None,
        "away_record": f"{a_stats['wins']}-{a_stats['losses']}" if a_stats else None,
        "market": {},
    }
    if not h_stats or not a_stats:
        return {**base, "available": False,
                "reason": "Not enough completed games yet this season for one of these teams."}

    position_missing = position_missing or {}
    home_pm, away_pm = position_missing.get(home, {}), position_missing.get(away, {})
    injury_flags = {pos: {"home": home_pm.get(pos, {}), "away": away_pm.get(pos, {})}
                     for pos in STARTER_MISSING_POSITION_GROUPS}

    def missing_diff(pos):
        h, a = home_pm.get(pos, {}).get("missing"), away_pm.get(pos, {}).get("missing")
        return (a - h) if h is not None and a is not None else None

    values = {"win_pct_diff": h_stats["win_pct"] - a_stats["win_pct"],
              "pyth_diff": h_stats["pyth_pct"] - a_stats["pyth_pct"]}
    for pos in STARTER_MISSING_POSITION_GROUPS:
        md = missing_diff(pos)
        if md is not None:
            values[f"{pos}_missing_diff"] = md
    if any(f not in values for f in features):
        return {**base, "available": False, "reason": "This feature isn't computable live yet.",
                "injury_flags": injury_flags}

    X = pd.DataFrame([[values[f] for f in features]], columns=features)
    prob_home = float(model.predict_proba(X)[0, 1])
    favored = home if prob_home >= 0.5 else away
    favored_prob = prob_home if prob_home >= 0.5 else 1 - prob_home

    qb_note = ""
    for team_name, pm in ((home, home_pm), (away, away_pm)):
        qb = pm.get("qb", {})
        if qb.get("missing") == 1:
            qb_note += f" {NFL_TEAM_NAMES.get(team_name, team_name)}'s starting QB ({qb['player']}) is {qb['status']}, already factored into this number."

    return {
        **base, "available": True, "home_win_prob": prob_home, "favored_team": favored,
        "summary": (f"{NFL_TEAM_NAMES.get(favored, favored)} is favored, {favored_prob:.0%} to win, "
                    f"based on this season's point differential so far ({home}: "
                    f"{h_stats['pyth_pct']:.0%} vs {away}: {a_stats['pyth_pct']:.0%})." + qb_note),
        "injury_flags": injury_flags,
    }


NAME_TO_ABBR = {v: k for k, v in NFL_TEAM_NAMES.items()}
# The NFL model sits much closer to 50% than the sportsbook does (typical gap ~10 points), so a small-gap flag would
# light up most of the slate and mean nothing. Flag only real disagreement: the two pick DIFFERENT winners, or the gap is huge.
BIG_GAP = 0.15


def build_market(pred, line):
    """The sportsbook's numbers for one game, set beside the model's: spread, total, moneylines, the market's own
    (margin-removed) win chance, the gap to ours, and expected profit per $1 on each side if OUR number were right."""
    if not line:
        return {}
    m = {"spread": line.get("spread"), "total": line.get("total"), "home_ml": line.get("home_ml"),
         "away_ml": line.get("away_ml"), "provider": line.get("provider")}
    mh, ma = line.get("home_ml"), line.get("away_ml")
    if mh is None or ma is None:
        return m
    ph, pa = nfl_market.american_to_prob(mh), nfl_market.american_to_prob(ma)
    m["prob_home"] = ph / (ph + pa)
    if pred.get("available"):
        hp = pred["home_win_prob"]
        m["edge_home"] = hp - m["prob_home"]
        m["ev_home"] = nfl_market.ev_of(hp, mh)
        m["ev_away"] = nfl_market.ev_of(1 - hp, ma)
        m["flip"] = (hp >= 0.5) != (m["prob_home"] >= 0.5)
        if m["flip"] or abs(m["edge_home"]) >= BIG_GAP:
            m["value_side"] = "home" if m["edge_home"] > 0 else "away"
    return m


def apply_market():
    """Re-attach the current lines to every prediction already built (no retraining). Cheap; runs every few minutes."""
    lines = nfl_market.get_lines()
    for p in (NFL_STATE.get("predictions") or {}).values():
        p["market"] = build_market(p, lines.get((p["home_team"], p["away_team"])))


def init_nfl_state(db_path, season):
    print("Training NFL model on completed games...")
    try:
        model, _, stats = evaluate(db_path)
    except Exception as e:
        print(f"NFL model training failed ({e}) -- NFL section will show 'not ready'")
        return

    conn = sqlite3.connect(db_path)
    real_games = pd.read_sql("SELECT * FROM real_games", conn)
    upcoming = pd.read_sql("SELECT * FROM upcoming_games", conn)
    conn.close()

    team_stats = build_live_team_stats(real_games, season)
    add_rankings(team_stats)
    records = get_current_records(real_games, season)

    # What the model would give the home team if every feature were exactly tied (0) --
    # isolates the pure home-field-advantage component the logistic regression learned,
    # separate from any real point-differential/win-pct edge either team actually has.
    zero_row = pd.DataFrame([[0.0] * len(stats["features"])], columns=stats["features"])
    home_field_baseline = float(model.predict_proba(zero_row)[0, 1])

    injuries = build_injury_report(season)
    try:
        rosters = fetch_rosters(season)
    except Exception as e:
        print(f"NFL roster-status fetch failed (continuing without it): {e}")
        rosters = None
    position_missing = build_position_missing_map(db_path, season, injuries, rosters)

    today = datetime.date.today().isoformat()
    window_end = (datetime.date.today() + datetime.timedelta(days=28)).isoformat()
    upcoming = upcoming[(upcoming["season"] == season) & (upcoming["gameday"] >= today) &
                        (upcoming["gameday"] <= window_end)]

    predictions = {g["game_id"]: build_nfl_prediction(g, model, stats["features"], team_stats, position_missing)
                   for _, g in upcoming.iterrows()}

    teams = [{"abbr": t, "name": NFL_TEAM_NAMES.get(t, t), "record": records.get(t, {"wins": 0, "losses": 0})}
             for t in sorted(NFL_TEAM_NAMES)]

    try:
        pick_accuracy = compute_season_pick_accuracy(db_path, season, stats["features"], NFL_TEAM_NAMES,
                                                       start_date=NFL_TRACK_START_DATE)
    except Exception as e:
        print(f"NFL pick-accuracy tracking failed (track record will show unavailable): {e}")
        pick_accuracy = {"available": False, "reason": "Track record couldn't be calculated right now."}

    NFL_STATE["pick_accuracy"] = pick_accuracy
    NFL_STATE["model_stats"] = stats
    NFL_STATE["predictions"] = predictions
    NFL_STATE["teams"] = teams
    NFL_STATE["team_stats"] = team_stats
    NFL_STATE["real_games"] = real_games
    NFL_STATE["season"] = season
    NFL_STATE["db_path"] = db_path
    NFL_STATE["home_field_baseline"] = home_field_baseline
    NFL_STATE["position_missing"] = position_missing
    NFL_STATE["injuries"] = injuries
    NFL_STATE["last_refresh"] = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    NFL_STATE["ready"] = True
    apply_market()
    print(f"NFL ready: {len(predictions)} upcoming games, {stats['n_games']} games trained on, "
          f"features {stats['features']}, accuracy {stats['model_accuracy']:.1%}")
    try:
        build_prop_board()
    except Exception as e:
        print(f"NFL prop board build failed (continuing without it): {e}")


def nfl_refresh_loop(db_path, season, interval_hours=24):
    while True:
        time.sleep(interval_hours * 3600)
        try:
            print("NFL: pulling latest games...")
            build_dataset([season], db_path)
            init_nfl_state(db_path, season)
        except Exception as e:
            print(f"NFL refresh failed (keeping previous data): {e}")


def start_nfl_background(db_path, season):
    def _boot():
        # One immediate ingest+init at boot, same reasoning as MLB's catch-up ingest --
        # nfl_refresh_loop below sleeps a full interval_hours before its first run, so
        # without this a fresh deploy would serve whatever was last baked into the seed
        # db (stale schedule/injuries/ranks) for up to a day before anything updated.
        try:
            build_dataset([season], db_path)
        except Exception as e:
            print(f"NFL catch-up ingest failed at boot (using existing data): {e}")
        init_nfl_state(db_path, season)
    threading.Thread(target=_boot, daemon=True).start()
    threading.Thread(target=nfl_refresh_loop, args=(db_path, season), daemon=True).start()
    threading.Thread(target=gameday_digest_loop, daemon=True).start()
    nfl_live_scores.start_live_score_polling()
    nfl_prop_lines.start_prop_refresh(on_update=build_prop_board)
    nfl_market.start(NAME_TO_ABBR, on_update=apply_market)


def team_upcoming_opponents():
    """{team_abbr: (opponent_abbr, game_date)} -- each team's soonest upcoming game, from
    the same predictions already built for the Today page."""
    out = {}
    for p in sorted(NFL_STATE.get("predictions", {}).values(), key=lambda p: p["date"]):
        for team, opp in ((p["home_team"], p["away_team"]), (p["away_team"], p["home_team"])):
            out.setdefault(team, (opp, p["date"]))
    return out


def find_player_team(db_path, player_name, season):
    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT team FROM player_games WHERE season=? AND lower(player_display_name)=lower(?) "
        "ORDER BY week DESC LIMIT 1", (season, player_name)).fetchone()
    conn.close()
    return row[0] if row else None


INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries"
_injury_cache = {"at": 0.0, "data": None}


def fetch_espn_injury_report(max_age=900):
    """{team_abbr: [{'name','position','status','comment'}]} from ESPN's NFL injury report (cached 15 min); the last
    good report if ESPN is unreachable, None if there has never been one."""
    import time as _t
    if _injury_cache["data"] is not None and _t.time() - _injury_cache["at"] < max_age:
        return _injury_cache["data"]
    try:
        r = requests.get(INJURIES_URL, timeout=15, headers={"User-Agent": "Mozilla/5.0 (GametimePicks)"})
        r.raise_for_status()
        by_name = {v: k for k, v in NFL_TEAM_NAMES.items()}
        out = {}
        for t in r.json().get("injuries", []):
            abbr = by_name.get(t.get("displayName"))
            if not abbr:
                continue
            out[abbr] = [{"name": i["athlete"]["displayName"], "position": (i["athlete"].get("position") or {}).get("abbreviation"),
                          "status": i.get("status") or "", "comment": i.get("shortComment") or ""}
                         for i in t.get("injuries", []) if i.get("athlete")]
        _injury_cache.update(at=_t.time(), data=out)
    except Exception as e:
        print(f"NFL injuries fetch failed (using the last report): {e}")
    return _injury_cache["data"]


def absent_players(injuries):
    """{team_abbr: {lower-case names}} of players ruled Out or Doubtful this week."""
    out = {}
    for team, lst in (injuries or {}).items():
        names = {p["name"].lower() for p in lst if p["status"].lower() in nfl_props.OUT_STATUSES}
        if names:
            out[team] = names
    return out


def build_prop_board():
    """Joins every sportsbook prop line (nfl_prop_lines) with OUR projection for the same
    player/stat/opponent. A line only gets a projection if the game hasn't started, the
    player resolves to someone with 3+ games this season, and the matchup the schedule says
    he's in is the same game the line is for (checked by team names, so a name collision or a
    stale "next opponent" can never attach a projection to the wrong game)."""
    if not NFL_STATE.get("ready"):
        return
    lines = nfl_prop_lines.get_lines()
    if not lines:
        NFL_STATE["prop_board"] = []
        return
    db_path, season = NFL_STATE["db_path"], NFL_STATE["season"]
    opponents = team_upcoming_opponents()
    df = nfl_props.load_player_games(db_path, season)
    allowed_cache = {}
    injuries = fetch_espn_injury_report()
    NFL_STATE["injury_report"] = injuries
    absent = absent_players(injuries) if nfl_props.ABSENCE_ENABLED else {}
    board = []
    for l in lines:
        stat = l["stat_type"]
        entry = {**l, "label": nfl_props.STAT_LABELS[stat]}
        resolved = nfl_props.resolve_player(db_path, l["player"], season, stat, df=df)
        if resolved:
            full, team = resolved
            opp = (opponents.get(team) or (None,))[0]
            entry.update(our_name=full, team=team, opponent=opp)
            same_game = (opp and NFL_TEAM_NAMES.get(team, team) in l["game"]
                         and NFL_TEAM_NAMES.get(opp, opp) in l["game"])
            if same_game and l["game_state"] == "pre":
                threshold = l["line"] if nfl_props.STAT_FAMILY[stat] == "yardage" else math.floor(l["line"]) + 1
                r = nfl_props.project_from_df(df, full, stat, threshold, opp, allowed_cache, absent=absent)
                if r:
                    proj = float(r["matchup_adjusted_avg"])
                    # When our number is wildly off the book's, the book usually knows something we
                    # don't (a role change, an injury, a hot start that's mostly noise) -- flag those
                    # instead of letting them rank as the "biggest edges".
                    # Ratio-based so it's symmetric: we can exceed a line by any amount but can't go
                    # below zero, so an absolute-gap rule flagged "we're higher" far more often.
                    big_gap = proj > 1.5 * l["line"] or proj < l["line"] / 1.5
                    entry.update(projection=proj, season_avg=float(r["season_avg"]),
                                 prob_over=float(r["probability"]), games_played=int(r["games_played"]),
                                 big_gap=bool(big_gap), qb_changed=bool(r.get("qb_changed")),
                                 notes=r.get("notes") or [], boost=r.get("boost") or 0.0, boost_for=r.get("boost_for") or [])
        board.append(entry)
    NFL_STATE["prop_board"] = board
    print(f"NFL prop board: {len(board)} lines, {sum(1 for e in board if 'prob_over' in e)} with a projection")
    try:
        nfl_prop_record.update(board, NFL_STATE["predictions"], season, db_path)
    except Exception as e:
        print(f"prop record update failed (continuing): {e}")


def book_line_note(full_name, stat_type):
    """' · DraftKings line 92.5 (we give 47% to go over)' for a player/stat if the book has one."""
    for e in NFL_STATE.get("prop_board") or []:
        if e.get("our_name") == full_name and e["stat_type"] == stat_type and e["game_state"] == "pre":
            note = f" · DraftKings line {e['line']:g}"
            if "prob_over" in e:
                note += f" (we give {e['prob_over']:.0%} to go over)"
            return note
    return ""


def _lean_key(e):
    """Sort key: believable leans first (strongest first), big-gap-vs-the-book lines after."""
    return (bool(e.get("big_gap") or e.get("qb_changed")), -abs(e["prob_over"] - 0.5))


def game_props(pred, limit=10):
    """Comparable props (book line + our projection) for one game, strongest lean first."""
    teams = {pred["home_team"], pred["away_team"]}
    rows = [e for e in NFL_STATE.get("prop_board") or []
            if "prob_over" in e and e.get("team") in teams and e.get("opponent") in teams]
    return sorted(rows, key=_lean_key)[:limit]


def build_nfl_picks_response(mode, count, target_date):
    """Team-level favorite/upset picks for NFL, mirroring app.py's build_picks_response.
    target_date=None means "this week" -- the whole next slate of games (an NFL week spans
    Thursday to Monday, so matching one calendar day answers "this week" with nothing)."""
    if not NFL_STATE.get("ready"):
        return {"picks": [], "message": "NFL data is still loading."}
    available = [p for p in NFL_STATE["predictions"].values() if p.get("available")]
    if target_date is None:
        if not available:
            return {"picks": [], "message": "No NFL games with enough data to predict on yet."}
        week = min(p["week"] for p in available)
        candidates = [p for p in available if p["week"] == week]
        scope = f"Week {week}"
    else:
        candidates = [p for p in available if p["date"] == target_date]
        scope = target_date
    if not candidates and target_date is not None:
        # Nothing on that exact day (NFL plays Thu/Sun/Mon) -- show the week's slate instead of a dead end.
        fallback = build_nfl_picks_response(mode, count, None)
        fallback["message"] = f"No NFL games on {target_date}. " + fallback["message"]
        return fallback
    if not candidates:
        return {"picks": [], "message": f"No NFL games with enough data to predict on {scope}."}
    if mode == "upset":
        ranked = sorted(candidates, key=lambda p: abs(p["home_win_prob"] - 0.5))
    else:
        ranked = sorted(candidates, key=lambda p: max(p["home_win_prob"], 1 - p["home_win_prob"]), reverse=True)
    picks = []
    for p in ranked[:count]:
        # favored_team is the ABBREVIATION -- comparing it to home_name (full name) never matched, so
        # every home favorite showed its opponent's probability (e.g. a 77% favorite as "23%").
        prob = p["home_win_prob"] if p["favored_team"] == p["home_team"] else 1 - p["home_win_prob"]
        picks.append({"pick": NFL_TEAM_NAMES.get(p["favored_team"], p["favored_team"]),
                      "matchup": f"{p['away_name']} @ {p['home_name']}",
                      "date": p["date"], "probability": prob})
    label = "upset shots" if mode == "upset" else "picks"
    return {"picks": picks, "message": f"Best NFL {label} for {scope}."}


def build_best_props_overview(count):
    """"Best nfl props this week" with no stat named: the strongest leans on this week's
    sportsbook board. Lines where our number is far from the book's (likely a role change or
    injury we don't know about) are left out rather than shown as the "best" ones."""
    board = [e for e in NFL_STATE.get("prop_board") or [] if "prob_over" in e and not (e.get("big_gap") or e.get("qb_changed"))]
    if not board:
        return {"picks": [], "message": "No NFL player props are posted yet -- sportsbooks usually put them up a few "
                                        "days before kickoff, and this checks for new ones every hour."}
    picks = []
    for e in sorted(board, key=_lean_key)[:count]:
        over = e["prob_over"] >= 0.5
        picks.append({
            "player": e["our_name"], "team": e["team"],
            "detail": f"{'Over' if over else 'Under'} {e['line']:g} {e['label']} · vs {e['opponent']} · "
                      f"we project {e['projection']:g} (season avg {e['season_avg']:g})",
            "probability": e["prob_over"] if over else 1 - e["prob_over"],
        })
    return {"picks": picks, "message": "Strongest leans against DraftKings' lines this week -- our model's view of "
                                       "each line, not a bet recommendation. Full list on the Props tab."}


_NFL_HINT = re.compile(r"\b(nfl|football|quarterbacks?|qbs?|running backs?|wide receivers?|tight ends?|passing|rushing|"
                       r"receiving|receptions?|catches|touchdown passes|interceptions?)\b", re.I)
_NFL_STAT_PATTERNS = [  # checked in order: TD/INT phrasings before the bare "yards" ones
    ("passing_tds", r"pass(?:ing)?\s*(?:td|touchdown)|td\s*passes|touchdown\s*passes"),
    ("passing_interceptions", r"interception"),
    ("rushing_tds", r"rush(?:ing)?\s*(?:td|touchdown)"),
    ("receiving_tds", r"receiving\s*(?:td|touchdown)"),
    ("passing_yards", r"pass(?:ing)?\s*y(?:ar)?ds|throw\s*for"),
    ("rushing_yards", r"rush(?:ing)?\s*y(?:ar)?ds|run\s*for"),
    ("receiving_yards", r"rec(?:eiving)?\s*y(?:ar)?ds"),
    ("receptions", r"receptions?|catches|catch"),
]


_QUERY_STOPWORDS = {
    "will", "run", "for", "yards", "yard", "yds", "this", "week", "best", "nfl", "props", "prop", "top", "chance",
    "the", "catch", "throw", "pass", "passing", "rushing", "receiving", "receptions", "reception", "touchdowns",
    "touchdown", "tds", "over", "under", "more", "than", "get", "score", "have", "does", "did", "his", "and",
    "football", "players", "player", "picks", "upset", "with", "what", "who", "how", "many", "much", "game",
    "tonight", "today", "tomorrow", "catches", "interceptions", "interception", "rush", "receive", "receives",
}


def _find_player_word(q, stat_type):
    """Keyword-fallback player lookup: the longest word in the question that is exactly a word of some
    real player's name this season (so "Gibbs" -> Jahmyr Gibbs, and team names like "lions" never match).
    resolve_player then settles any tie by who has the most of that stat."""
    if not NFL_STATE.get("ready"):
        return None
    try:
        df = nfl_props.load_player_games(NFL_STATE["db_path"], NFL_STATE["season"])
    except Exception:
        return None
    name_words = {w for n in df["player_display_name"].dropna().unique() for w in nfl_props._norm_name(n).split()}
    tokens = [t for t in re.findall(r"[a-z]{3,}", q) if t not in _QUERY_STOPWORDS and t in name_words]
    return max(tokens, key=len) if tokens else None


def parse_nfl_query_regex(query, assume_nfl=False):
    """Keyword fallback for NFL questions, used only when the AI parser isn't available (no
    credits, network error). Returns the same shape llm_query produces, or None if the question
    doesn't look NFL-related. assume_nfl=True means the user is on the NFL tab, so the question
    doesn't need to say "nfl" itself."""
    q = query.lower()
    if not (assume_nfl or _NFL_HINT.search(q)):
        return None
    stat = next((name for name, pat in _NFL_STAT_PATTERNS if re.search(pat, q)), None)
    if "upset" in q:
        mode = "upset"
    elif stat or re.search(r"\bprops?\b|chance for|best chance", q):
        mode = "prop"
    else:
        mode = "favorite"
    m = re.search(r"(\d+)\s*\+", q) or re.search(
        r"(\d+)\s*(?:passing|rushing|receiving|pass|rush|rec|yds|yards|td|tds|receptions?|catches)", q)
    threshold = int(m.group(1)) if m else 1
    m = re.search(r"\b(\d+)\s+(?:best|top)\b", q) or re.search(r"\btop\s+(\d+)\b", q)
    count = min(10, int(m.group(1))) if m else (5 if (mode == "prop" and not stat) else 3)
    player_name = _find_player_word(q, stat) if stat and mode == "prop" else None
    date = None
    day_words = re.search(r"(today|tonight|tomorrow|yesterday)", q)
    if day_words and not re.search(r"week", q):
        offset = {"tomorrow": 1, "yesterday": -1}.get(day_words.group(1), 0)
        date = (_eastern_today() + datetime.timedelta(days=offset)).isoformat()
    return {"sport": "nfl", "mode": mode, "count": count, "date": date, "date_raw": date,
            "stat_type": stat, "threshold": threshold, "player_name": player_name}


def build_nfl_prop_response(count, threshold, stat_type, player_name=None):
    """Player prop picks for NFL -- a specific named player, or (if none named) the best
    matchup across every player at the relevant position with an upcoming game."""
    if not NFL_STATE.get("ready"):
        return {"picks": [], "message": "NFL data is still loading."}
    if stat_type is None:
        if player_name:
            return {"picks": [], "message": f"Which stat for {player_name}? Try passing yards, rushing yards, "
                                            f"receiving yards, receptions, or touchdowns."}
        return build_best_props_overview(count)
    db_path, season = NFL_STATE["db_path"], NFL_STATE["season"]
    opponents = team_upcoming_opponents()
    label = nfl_props.STAT_LABELS.get(stat_type, stat_type)

    if player_name:
        resolved = nfl_props.resolve_player(db_path, player_name, season, stat_type)
        if not resolved:
            return {"picks": [], "message": f"Couldn't find a player matching \"{player_name}\" in this season's NFL data."}
        full_name, team = resolved
        if team not in opponents:
            return {"picks": [], "message": f"{full_name} ({team}) has no upcoming game on the schedule -- bye week?"}
        opp, _ = opponents[team]
        result = nfl_props.project_player_stat(db_path, full_name, stat_type, threshold, season, opponent_team=opp)
        if result is None:
            return {"picks": [], "message": f"Not enough games played yet this season for {full_name}."}
        return {"picks": [{"player": result["player"], "team": result["team"],
                            "detail": f"vs {opp} · season avg {result['season_avg']}, "
                                      f"matchup-adjusted {result['matchup_adjusted_avg']}"
                                      f"{book_line_note(result['player'], stat_type)}",
                            "probability": result["probability"]}],
                "message": f"Best chance for {threshold}+ {label}."}

    pos_group = nfl_props.STAT_POSITION_GROUP[stat_type]
    members = nfl_props.POSITION_GROUP_MEMBERS[pos_group]
    conn = sqlite3.connect(db_path)
    placeholders = ",".join("?" * len(members))
    df = pd.read_sql(f"SELECT DISTINCT player_display_name, team FROM player_games "
                      f"WHERE season=? AND position IN ({placeholders})",
                      conn, params=[season, *members])
    conn.close()

    candidates = []
    for _, row in df.iterrows():
        team = row["team"]
        if team not in opponents:
            continue
        opp, _ = opponents[team]
        result = nfl_props.project_player_stat(db_path, row["player_display_name"], stat_type,
                                                threshold, season, opponent_team=opp)
        if result:
            candidates.append({"player": result["player"], "team": result["team"],
                                "detail": f"vs {opp} · season avg {result['season_avg']}, "
                                          f"matchup-adjusted {result['matchup_adjusted_avg']}"
                                          f"{book_line_note(result['player'], stat_type)}",
                                "probability": result["probability"]})
    if not candidates:
        return {"picks": [], "message": f"No {pos_group} players had enough games to project {label} yet."}
    ranked = sorted(candidates, key=lambda c: c["probability"], reverse=True)[:count]
    return {"picks": ranked, "message": f"Best chances for {threshold}+ {label} this week, "
                                        f"matched against each opponent's allowed rate."}


def register_nfl_routes(app):
    @app.route("/api/nfl/games")
    def nfl_games():
        if not NFL_STATE.get("ready"):
            return jsonify({"ready": False, "games": []})
        return jsonify({
            "ready": True, "updated": NFL_STATE.get("last_refresh"),
            "team_colors": NFL_TEAM_COLORS,
            "games": list(NFL_STATE["predictions"].values()),
        })

    @app.route("/api/nfl/game/<game_id>")
    def nfl_game_detail(game_id):
        if not NFL_STATE.get("ready"):
            return jsonify({"error": "not ready"}), 503
        pred = NFL_STATE["predictions"].get(game_id)
        if not pred:
            return jsonify({"error": "unknown game"}), 404
        team_stats = NFL_STATE.get("team_stats", {})
        n_teams = len(team_stats) or 32
        h = team_stats.get(pred["home_team"], {})
        a = team_stats.get(pred["away_team"], {})
        return jsonify({
            **pred, "n_teams": n_teams,
            "home_stats": h, "away_stats": a,
            "home_field_baseline": NFL_STATE.get("home_field_baseline"),
            "props": game_props(pred),
            "track": {k: (NFL_STATE.get("pick_accuracy") or {}).get(k)
                      for k in ("vegas_accuracy", "model_on_vegas_games", "vegas_total", "start_date")},
        })

    @app.route("/api/nfl/teams")
    def nfl_teams():
        if not NFL_STATE.get("ready"):
            return jsonify([])
        return jsonify(NFL_STATE["teams"])

    @app.route("/api/nfl/team/<abbr>")
    def nfl_team(abbr):
        if not NFL_STATE.get("ready"):
            return jsonify({"error": "not ready"}), 503
        real_games = NFL_STATE["real_games"]
        season = NFL_STATE["season"]
        games = real_games[(real_games["season"] == season) &
                            ((real_games["home_team"] == abbr) | (real_games["away_team"] == abbr))]
        rows = []
        for _, g in games.sort_values("gameday", ascending=False).iterrows():
            is_home = g["home_team"] == abbr
            team_score = g["home_score"] if is_home else g["away_score"]
            opp_score = g["away_score"] if is_home else g["home_score"]
            opp = g["away_team"] if is_home else g["home_team"]
            rows.append({
                "date": g["gameday"], "week": int(g["week"]), "is_home": bool(is_home),
                "opponent": opp, "opponent_name": NFL_TEAM_NAMES.get(opp, opp),
                "team_score": int(team_score), "opp_score": int(opp_score),
                "result": "W" if team_score > opp_score else "L",
            })
        return jsonify({"team": {"abbr": abbr, "name": NFL_TEAM_NAMES.get(abbr, abbr)}, "games": rows})

    @app.route("/api/nfl/prop", methods=["POST"])
    def nfl_prop():
        if not NFL_STATE.get("ready"):
            return jsonify({"error": "not ready"}), 503
        body = request.get_json(silent=True) or {}
        player, stat, threshold, opponent = (body.get("player"), body.get("stat"),
                                              body.get("threshold", 1), body.get("opponent"))
        if not player or stat not in nfl_props.STAT_FAMILY or not opponent:
            return jsonify({"error": "need player, stat, opponent"}), 400
        try:
            resolved = nfl_props.resolve_player(NFL_STATE["db_path"], player, NFL_STATE["season"], stat)
            if resolved:
                player = resolved[0]
            result = nfl_props.project_player_stat(NFL_STATE["db_path"], player, stat, int(threshold),
                                                     NFL_STATE["season"], opponent_team=opponent)
        except Exception as e:
            return jsonify({"error": f"projection failed: {type(e).__name__}"}), 503
        if result is None:
            return jsonify({"error": "not enough games played yet for this player"}), 404
        return jsonify(result)

    @app.route("/api/nfl/injuries")
    def nfl_injuries():
        if not NFL_STATE.get("ready"):
            return jsonify({"available": False, "reason": "NFL data is still loading.", "players": []})
        inj = NFL_STATE.get("injuries")
        if not inj:
            return jsonify({"available": False,
                            "reason": "No injury report available yet for this season.", "players": []})
        return jsonify({"available": True, "week": inj["week"], "players": inj["players"]})

    @app.route("/api/nfl/gameday_digest_preview")
    def nfl_gameday_digest_preview():
        """Read-only preview of today's game-day injury digest (what the 10am auto-send
        would contain) without actually sending a notification -- for checking the
        content is right before relying on the real scheduled send."""
        if not NFL_STATE.get("ready"):
            return jsonify({"error": "not ready"}), 503
        digest = build_gameday_injury_digest()
        if digest is None:
            return jsonify({"available": False, "reason": "No NFL game today."})
        return jsonify({"available": True, **digest})

    @app.route("/api/nfl/gameday_digest_send", methods=["POST"])
    def nfl_gameday_digest_send():
        """Manually fires today's game-day injury digest notification right now (same
        content/path as the automatic 10am send) -- for testing the real end-to-end
        notification without waiting for the scheduled time."""
        if not NFL_STATE.get("ready"):
            return jsonify({"error": "not ready"}), 503
        sent = send_gameday_injury_digest()
        return jsonify({"sent": sent})

    @app.route("/api/nfl/props")
    def nfl_props_route():
        if not NFL_STATE.get("ready"):
            return jsonify({"available": False, "reason": "NFL data is still loading.", "props": []})
        status = nfl_prop_lines.get_status()
        board = NFL_STATE.get("prop_board") or []
        comparable = sorted([e for e in board if "prob_over" in e], key=_lean_key)
        if not board:
            return jsonify({"available": False, "props": [], **status,
                            "reason": "No player props are posted yet. Sportsbooks usually put them up a few days before "
                                      "kickoff -- this page checks every hour and fills in on its own."})
        record = nfl_prop_record.summary(NFL_STATE["season"], NFL_STATE["db_path"])
        return jsonify({"available": True, "props": comparable, "total_lines": len(board), "record": record, **status})

    @app.route("/api/nfl/sidebar")
    def nfl_sidebar_route():
        articles = nfl_sidebar.fetch_news()
        news, trades = nfl_sidebar.split_news_and_trades(articles)
        odds = nfl_sidebar.build_odds_board(nfl_live_scores.get_games())
        injury_watch = nfl_sidebar.build_injury_watch(NFL_STATE.get("injuries"))
        return jsonify({"news": news, "trades": trades, "odds": odds, "injury_watch": injury_watch})

    @app.route("/api/nfl/pick_accuracy")
    def nfl_pick_accuracy():
        if not NFL_STATE.get("ready"):
            return jsonify({"available": False, "reason": "NFL data is still loading."})
        record = NFL_STATE.get("pick_accuracy") or {"available": False, "reason": "Still calculating."}
        stats = NFL_STATE.get("model_stats") or {}
        return jsonify({**record, "long_run_accuracy": stats.get("model_accuracy"),
                         "long_run_games": stats.get("n_games"),
                         "long_run_range": stats.get("season_range")})

    @app.route("/api/nfl/live")
    def nfl_live():
        games = nfl_live_scores.get_games()
        if not games:
            return jsonify({"available": False,
                             "reason": "No NFL game data available right now.", "games": []})
        return jsonify({"available": True, "games": games})

    @app.route("/api/nfl/scoring_events")
    def nfl_scoring_events():
        touchdowns_only = request.args.get("touchdowns_only") == "1"
        return jsonify({"events": nfl_live_scores.get_recent_events(touchdowns_only=touchdowns_only)})
