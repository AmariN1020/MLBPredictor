"""
ingest_mlb_stats.py

Real ingestion against the public MLB Stats API (statsapi.mlb.com) -- no auth needed.

Every feature here is computed point-in-time: only using information that existed
strictly before the game being featurized, whether that's a team's win% or a pitcher's
ERA. See compute_point_in_time_record (team win%/Pythagorean%), compute_point_in_time_pitcher
(pitcher ERA/FIP from a game log), and compute_point_in_time_team_offense (team OPS,
overall and vs. the opposing starter's throwing hand).

NOT covered here: betting odds. MLB Stats API has no odds data -- you still need
The Odds API (or similar) for home_moneyline / away_moneyline. See odds_ingest.py.

Usage:
    pip install requests pandas
    python3 ingest_mlb_stats.py --seasons 2024,2025,2026 --db mlb_real.db
"""
import argparse
import sqlite3
import time
from datetime import datetime, timedelta
from collections import defaultdict

import requests

BASE = "https://statsapi.mlb.com/api/v1"
SESSION = requests.Session()
SESSION.trust_env = False  # skip netrc/proxy env lookups: no auth needed, and the lazy netrc import can deadlock in threads


def _get(path, **params):
    """Thin wrapper with basic retry -- the API has no published rate limit but
    is unofficial, so back off politely rather than hammering it."""
    for attempt in range(3):
        r = SESSION.get(f"{BASE}{path}", params=params, timeout=15)
        if r.status_code == 200:
            return r.json()
        time.sleep(1.5 * (attempt + 1))
    r.raise_for_status()


def fetch_teams():
    data = _get("/teams", sportId=1)
    return [
        {"team_id": t["id"], "name": t["name"], "abbreviation": t["abbreviation"]}
        for t in data["teams"] if t.get("active")
    ]


POSTSEASON_GAME_TYPES = "F,D,L,W"  # Wild Card, Division Series, League Championship, World Series


def fetch_schedule(start_date, end_date, game_types="R"):
    """
    Pulls every game in the range matching `game_types` (default "R" = regular season
    only -- what real_games/training has always used), with linescore and probable
    pitchers hydrated, and splits it into two disjoint sets:
      - completed: games with a real final score -- these get an outcome
        (home_won) and are the only games allowed to feed standings, hot-streak,
        or h2h computations.
      - upcoming: games that exist on the schedule but haven't been played (or
        are mid-game). Kept around so the pipeline still knows a matchup is
        coming up, but deliberately carry no score/outcome field, so nothing
        downstream can average them into win/loss stats by accident.

    Pass game_types=POSTSEASON_GAME_TYPES for playoff games -- kept as an explicit opt-in
    everywhere so postseason games never silently mix into regular-season training data.
    An undetermined playoff matchup (e.g. a Division Series slot not yet clinched) comes
    back with a placeholder team id in the thousands, not a real MLB team -- callers should
    drop those until the matchup is actually set.
    """
    data = _get("/schedule", sportId=1, startDate=start_date, endDate=end_date,
                hydrate="team,linescore,probablePitcher", gameType=game_types)
    completed, upcoming = [], []
    for date_block in data.get("dates", []):
        for g in date_block.get("games", []):
            home, away = g["teams"]["home"], g["teams"]["away"]
            home_score, away_score = home.get("score"), away.get("score")
            is_final = g["status"]["abstractGameState"] == "Final"
            # Seen in practice: a small number of games carry abstractGameState
            # "Final" with no score attached (suspended/rescheduled edge cases).
            # Without a real score there's no real outcome to train on.
            if is_final and home_score is not None and away_score is not None:
                completed.append({
                    "game_pk": g["gamePk"],
                    "official_date": g["officialDate"],
                    "home_team_id": home["team"]["id"],
                    "away_team_id": away["team"]["id"],
                    "home_score": home_score,
                    "away_score": away_score,
                    "home_won": int(home_score > away_score),
                    "home_probable_pitcher_id": (home.get("probablePitcher") or {}).get("id"),
                    "away_probable_pitcher_id": (away.get("probablePitcher") or {}).get("id"),
                })
            else:
                upcoming.append({
                    "game_pk": g["gamePk"],
                    "official_date": g["officialDate"],
                    "status": g["status"]["detailedState"],
                    "home_team_id": home["team"]["id"],
                    "away_team_id": away["team"]["id"],
                    "home_probable_pitcher_id": (home.get("probablePitcher") or {}).get("id"),
                    "away_probable_pitcher_id": (away.get("probablePitcher") or {}).get("id"),
                })
    return completed, upcoming


def fetch_standings(season, league_ids="103,104"):
    """Current win% and Pythagorean win expectation per team -- the real, live replacement
    for our synthetic true_skill, and the same signals compute_point_in_time_record builds
    historically (this is just that computation as of "now" instead of as of a past date).
    Also carries home/away split records (from the same call's splitRecords) for display."""
    data = _get("/standings", leagueId=league_ids, season=season, standingsTypes="regularSeason")
    out = {}
    for record in data["records"]:
        for tr in record["teamRecords"]:
            splits = {s["type"]: s for s in tr.get("records", {}).get("splitRecords", [])}
            home, away = splits.get("home"), splits.get("away")
            rs, ra = tr.get("runsScored", 0), tr.get("runsAllowed", 0)
            out[tr["team"]["id"]] = {
                "wins": tr["wins"], "losses": tr["losses"],
                "win_pct": tr["wins"] / max(1, tr["wins"] + tr["losses"]),
                "pyth_pct": (rs ** 2) / (rs ** 2 + ra ** 2) if (rs or ra) else 0.5,
                "home_wins": home["wins"] if home else None, "home_losses": home["losses"] if home else None,
                "away_wins": away["wins"] if away else None, "away_losses": away["losses"] if away else None,
            }
    return out


def fetch_live_scoreboard(date):
    """Live score/inning state for every game on a date. Unlike everything else in this
    file (meant to be ingested once into the DB), this is meant to be called fresh on
    every request -- it's for a live-updating scoreboard, not for training data.

    Includes postseason game types alongside regular season -- unlike real_games/training,
    which must stay regular-season-only, a live scoreboard should show whatever is actually
    being played today, and in October that's exclusively postseason games."""
    data = _get("/schedule", sportId=1, date=date, hydrate="linescore",
                gameType=f"R,{POSTSEASON_GAME_TYPES}")
    games = []
    for d in data.get("dates", []):
        for g in d["games"]:
            ls = g.get("linescore", {})
            home, away = g["teams"]["home"], g["teams"]["away"]
            games.append({
                "game_pk": g["gamePk"],
                "status": g["status"]["detailedState"],
                "abstract_state": g["status"]["abstractGameState"],
                "start_time": g.get("gameDate"),  # UTC ISO; the page shows it in the viewer's local time
                "home_team_id": home["team"]["id"], "away_team_id": away["team"]["id"],
                "home_name": home["team"]["name"], "away_name": away["team"]["name"],
                "home_score": home.get("score"), "away_score": away.get("score"),
                "inning_ordinal": ls.get("currentInningOrdinal"),
                "inning_state": ls.get("inningState"),
                "is_top_inning": ls.get("isTopInning"),
            })
    return games


def fetch_lineups_for_date(date):
    """Confirmed starting lineups for every game on a date -- only populated by MLB
    roughly 1-3 hours before first pitch, so most games on a given morning won't have
    one yet. Deliberately does NOT guess a lineup from recent playing time when one
    isn't posted -- callers should skip those games rather than fabricate a lineup."""
    data = _get("/schedule", sportId=1, date=date, hydrate="lineups,probablePitcher")
    games = []
    for d in data.get("dates", []):
        for g in d.get("games", []):
            home, away = g["teams"]["home"], g["teams"]["away"]
            lineups = g.get("lineups", {})
            home_lineup = lineups.get("homePlayers") or []
            away_lineup = lineups.get("awayPlayers") or []
            games.append({
                "game_pk": g["gamePk"], "status": g["status"]["detailedState"],
                "abstract_state": g["status"]["abstractGameState"],
                "home_team_id": home["team"]["id"], "away_team_id": away["team"]["id"],
                "home_name": home["team"]["name"], "away_name": away["team"]["name"],
                "home_probable_pitcher_id": (home.get("probablePitcher") or {}).get("id"),
                "home_probable_pitcher_name": (home.get("probablePitcher") or {}).get("fullName"),
                "away_probable_pitcher_id": (away.get("probablePitcher") or {}).get("id"),
                "away_probable_pitcher_name": (away.get("probablePitcher") or {}).get("fullName"),
                "has_lineup": bool(home_lineup and away_lineup),
                "home_lineup": [{"player_id": p["id"], "name": p["fullName"]} for p in home_lineup],
                "away_lineup": [{"player_id": p["id"], "name": p["fullName"]} for p in away_lineup],
            })
    return games


def fetch_pitcher_stats(pitcher_id, season):
    """Full CURRENT season line for a probable starter -- name, record, ERA, WHIP, FIP,
    strikeouts, innings. Correct for LIVE use (the season is "as of now" by definition
    for an in-progress season), but NOT for historical training rows -- see
    fetch_pitcher_game_log + compute_point_in_time_pitcher for that."""
    if pitcher_id is None:
        return None
    data = _get(f"/people/{pitcher_id}/stats", stats="season", group="pitching", season=season)
    try:
        split = data["stats"][0]["splits"][0]
        stat = split["stat"]
        result = {
            "name": split["player"]["fullName"],
            "era": float(stat["era"]),
            "whip": float(stat["whip"]),
            "wins": stat["wins"],
            "losses": stat["losses"],
            "strikeouts": stat["strikeOuts"],
            "walks": stat.get("baseOnBalls"),
            "home_runs": stat.get("homeRuns"),
            "innings_pitched": stat["inningsPitched"],
            "games_played": stat.get("gamesPlayed"),
            "batters_faced": stat.get("battersFaced"),
            # Opponents' batting average against this pitcher -- already present in the
            # same "season"/pitching response, just wasn't being read before. Used for a
            # real matchup adjustment in the hit-props feature (see app.py's log5 blend).
            "avg_against": float(stat["avg"]) if stat.get("avg") not in (None, ".---") else None,
        }
    except (KeyError, IndexError, ValueError):
        return None

    # FIP isolates what a pitcher actually controls (K/BB/HR), stripping out defense and
    # sequencing luck that contaminate raw ERA. Separate call: the Stats API splits
    # "sabermetrics" into its own stat type from "season".
    try:
        saber = _get(f"/people/{pitcher_id}/stats", stats="sabermetrics", group="pitching", season=season)
        result["fip"] = float(saber["stats"][0]["splits"][0]["stat"]["fip"])
    except (KeyError, IndexError, ValueError, TypeError):
        result["fip"] = None

    # Per-batter-faced rates ("against" rates) for the prop-matchup feature -- HR/K/BB
    # don't have a ready-made "rate against" field the way AVG does, so derive them from
    # the raw counts above.
    bf = result.get("batters_faced")
    result["hr_rate_against"] = (result["home_runs"] / bf) if bf else None
    result["k_rate_against"] = (result["strikeouts"] / bf) if bf else None
    result["bb_rate_against"] = (result["walks"] / bf) if bf else None

    return result


def fetch_pitcher_era(pitcher_id, season):
    """Thin wrapper over fetch_pitcher_stats for callers that only need the ERA number."""
    stats = fetch_pitcher_stats(pitcher_id, season)
    return stats["era"] if stats else None


def fetch_team_offense_live(team_id, season):
    """Current-season team OPS, overall and split vs LHP/RHP -- correct for LIVE use the
    same way fetch_standings/fetch_pitcher_stats are (an in-progress season's cumulative
    stat literally means "as of now"). Historical training uses
    compute_point_in_time_team_offense instead."""
    out = {"ops": None, "ops_vs_l": None, "ops_vs_r": None, "k_rate": None}
    try:
        data = _get(f"/teams/{team_id}/stats", stats="season", group="hitting", season=season)
        stat = data["stats"][0]["splits"][0]["stat"]
        out["ops"] = float(stat["ops"])
        # Team's own tendency to strike out (as a BATTING team) -- used as the opponent
        # side of the pitcher-strikeouts prop's matchup blend (see app.py STAT_CONFIG).
        pa = stat.get("plateAppearances")
        out["k_rate"] = (stat["strikeOuts"] / pa) if pa else None
    except (KeyError, IndexError, ValueError):
        pass
    for hand, key in (("vl", "ops_vs_l"), ("vr", "ops_vs_r")):
        try:
            data = _get(f"/teams/{team_id}/stats", stats="statSplits", group="hitting",
                        season=season, sitCodes=hand)
            out[key] = float(data["stats"][0]["splits"][0]["stat"]["ops"])
        except (KeyError, IndexError, ValueError):
            pass
    return out


def fetch_batter_vs_hand(player_id, season, hand):
    """An individual batter's line facing pitchers of the given hand ('L' or 'R') this
    season -- raw counts (not just AVG) so callers can derive whichever rate a prop
    needs (hits, HR, K, BB), plus the AB/PA counts so small samples can be shrunk --
    a rookie who's faced 8 lefties all year shouldn't be treated as reliably as 315 AB.
    Returns None if the player has no at-bats in that split yet."""
    sit_code = "vl" if hand == "L" else "vr"
    try:
        data = _get(f"/people/{player_id}/stats", stats="statSplits", group="hitting",
                    season=season, sitCodes=sit_code)
        stat = data["stats"][0]["splits"][0]["stat"]
        if stat.get("avg") in (None, ".---"):
            return None
        at_bats, pa = stat.get("atBats", 0), stat.get("plateAppearances", 0)
        return {
            "avg": float(stat["avg"]), "at_bats": at_bats, "plate_appearances": pa,
            "hr_rate": (stat.get("homeRuns", 0) / at_bats) if at_bats else None,
            "k_rate": (stat.get("strikeOuts", 0) / pa) if pa else None,
            "bb_rate": (stat.get("baseOnBalls", 0) / pa) if pa else None,
        }
    except (KeyError, IndexError, ValueError, TypeError):
        return None


def fetch_league_rates(season, team_ids):
    """League-wide per-trial rates this season (AVG, HR rate, K rate, BB rate), computed
    from real totals (sum of all 30 teams' hitting stats) rather than remembered
    constants -- same reasoning as fetch_league_fip_constant. Used as the baseline in
    the log5/odds-ratio method for combining a batter's split with a specific pitcher's
    quality, for whichever stat a prop query is about."""
    totals = {"hits": 0, "ab": 0, "hr": 0, "so": 0, "bb": 0, "pa": 0}
    for tid in team_ids:
        try:
            data = _get(f"/teams/{tid}/stats", stats="season", group="hitting", season=season)
            stat = data["stats"][0]["splits"][0]["stat"]
            totals["hits"] += stat.get("hits", 0)
            totals["ab"] += stat.get("atBats", 0)
            totals["hr"] += stat.get("homeRuns", 0)
            totals["so"] += stat.get("strikeOuts", 0)
            totals["bb"] += stat.get("baseOnBalls", 0)
            totals["pa"] += stat.get("plateAppearances", 0)
        except (KeyError, IndexError):
            continue
        time.sleep(0.03)
    return {
        "avg": totals["hits"] / totals["ab"] if totals["ab"] else 0.245,
        "hr_rate": totals["hr"] / totals["ab"] if totals["ab"] else 0.030,
        "k_rate": totals["so"] / totals["pa"] if totals["pa"] else 0.225,
        "bb_rate": totals["bb"] / totals["pa"] if totals["pa"] else 0.085,
    }


def parse_innings(ip_str):
    """MLB's innings-pitched strings use .1/.2 for a partial inning's OUTS (not decimal
    thirds) -- '6.1' is 6 innings + 1 out (19 outs = 6.333 real innings), '6.2' is 6
    innings + 2 outs (20 outs = 6.667 innings)."""
    if not ip_str:
        return 0.0
    parts = str(ip_str).split(".")
    whole = int(parts[0])
    frac_outs = int(parts[1]) if len(parts) > 1 else 0
    return whole + frac_outs / 3.0


def fetch_pitcher_game_log(pitcher_id, season, game_types="R"):
    """Every start's raw line (IP, ER, HR, BB, HBP, K) for a season, used to compute a
    pitcher's TRUE point-in-time ERA/FIP as of any date -- see compute_point_in_time_pitcher.
    Without this, every start in a season would use that pitcher's season-FINAL ERA, which
    is look-ahead bias (an April start "knowing" September's results).

    game_types defaults to "R" (regular season only, what real_games/training has always
    used) -- the API's gameLog endpoint returns regular-season-only starts unless told
    otherwise. Pass game_types="R,F,D,L,W" for a postseason-inclusive log, so a pitcher's
    point-in-time ERA can update start-to-start across a playoff series instead of staying
    frozen at his last regular-season outing."""
    data = _get(f"/people/{pitcher_id}/stats", stats="gameLog", group="pitching", season=season,
                gameType=game_types)
    try:
        splits = data["stats"][0]["splits"]
    except (KeyError, IndexError):
        return []
    log = []
    for s in splits:
        stat = s["stat"]
        log.append({
            "date": s["date"],
            "ip": parse_innings(stat.get("inningsPitched")),
            "er": stat.get("earnedRuns", 0),
            "hr": stat.get("homeRuns", 0),
            "bb": stat.get("baseOnBalls", 0),
            "hbp": stat.get("hitByPitch", 0),
            "so": stat.get("strikeOuts", 0),
            "h": stat.get("hits", 0),
        })
    log.sort(key=lambda g: g["date"])
    return log


def fetch_team_roster(team_id):
    """Active roster only -- batters and pitchers, no separate fielding-only stats since
    the user only cares about pitching/batting production, not defense."""
    data = _get(f"/teams/{team_id}/roster", rosterType="active")
    roster = []
    for p in data.get("roster", []):
        person, pos = p["person"], p["position"]
        roster.append({
            "player_id": person["id"], "name": person["fullName"],
            "position": pos["abbreviation"], "is_pitcher": pos["type"] == "Pitcher",
        })
    return roster


def fetch_batter_stats(player_id, season):
    """Full current-season batting line -- the season-averages half of the roster
    player view (see fetch_batter_game_log + summarize_last_n_batting for the other
    half, last-10-games form)."""
    data = _get(f"/people/{player_id}/stats", stats="season", group="hitting", season=season)
    try:
        split = data["stats"][0]["splits"][0]
        stat = split["stat"]
        at_bats, pa = stat.get("atBats"), stat.get("plateAppearances")
        return {
            "name": split["player"]["fullName"], "games_played": stat.get("gamesPlayed"),
            "avg": stat.get("avg"), "obp": stat.get("obp"), "slg": stat.get("slg"), "ops": stat.get("ops"),
            "hits": stat.get("hits"), "home_runs": stat.get("homeRuns"), "rbi": stat.get("rbi"),
            "strikeouts": stat.get("strikeOuts"), "walks": stat.get("baseOnBalls"),
            "stolen_bases": stat.get("stolenBases"), "total_bases": stat.get("totalBases"),
            "at_bats": at_bats, "plate_appearances": pa,
            # Per-trial rates for the generalized prop feature (home runs, strikeouts,
            # walks) -- same "rate" concept as AVG, just for a different event.
            "hr_rate": (stat["homeRuns"] / at_bats) if at_bats else None,
            "k_rate": (stat["strikeOuts"] / pa) if pa else None,
            "bb_rate": (stat["baseOnBalls"] / pa) if pa else None,
        }
    except (KeyError, IndexError):
        return None


def fetch_batter_game_log(player_id, season):
    """Every game's raw batting line for one player -- used for the last-10-games form
    of the roster player view."""
    data = _get(f"/people/{player_id}/stats", stats="gameLog", group="hitting", season=season)
    try:
        splits = data["stats"][0]["splits"]
    except (KeyError, IndexError):
        return []
    log = []
    for s in splits:
        stat = s["stat"]
        log.append({
            "date": s["date"], "ab": stat.get("atBats", 0), "h": stat.get("hits", 0),
            "hr": stat.get("homeRuns", 0), "rbi": stat.get("rbi", 0), "bb": stat.get("baseOnBalls", 0),
            "so": stat.get("strikeOuts", 0), "sb": stat.get("stolenBases", 0), "tb": stat.get("totalBases", 0),
            "hbp": stat.get("hitByPitch", 0), "sf": stat.get("sacFlies", 0),
        })
    log.sort(key=lambda g: g["date"])
    return log


def summarize_last_n_batting(game_log, n=10):
    """Aggregate the last N games from a raw batting log into rate stats -- summing raw
    counts first (not averaging per-game rates) so a couple 0-AB entries don't distort
    the result the way naive per-game averaging would."""
    recent = game_log[-n:]
    if not recent:
        return None
    ab = sum(g["ab"] for g in recent)
    h = sum(g["h"] for g in recent)
    bb = sum(g["bb"] for g in recent)
    hbp = sum(g["hbp"] for g in recent)
    sf = sum(g["sf"] for g in recent)
    tb = sum(g["tb"] for g in recent)
    pa_denom = ab + bb + hbp + sf
    obp = (h + bb + hbp) / pa_denom if pa_denom else None
    slg = tb / ab if ab else None
    return {
        "games": len(recent), "avg": (h / ab) if ab else None, "obp": obp, "slg": slg,
        "ops": (obp + slg) if (obp is not None and slg is not None) else None,
        "hits": h, "home_runs": sum(g["hr"] for g in recent), "rbi": sum(g["rbi"] for g in recent),
        "strikeouts": sum(g["so"] for g in recent), "walks": bb,
        "stolen_bases": sum(g["sb"] for g in recent), "total_bases": tb,
    }


def summarize_last_n_pitching(game_log, n=10):
    """Same idea as summarize_last_n_batting but for a pitcher's last N starts."""
    recent = game_log[-n:]
    if not recent:
        return None
    ip = sum(g["ip"] for g in recent)
    er = sum(g["er"] for g in recent)
    h = sum(g["h"] for g in recent)
    bb = sum(g["bb"] for g in recent)
    return {
        "games": len(recent), "innings_pitched": ip,
        "era": (9 * er / ip) if ip else None,
        "whip": ((h + bb) / ip) if ip else None,
        "strikeouts": sum(g["so"] for g in recent), "walks": bb,
        "home_runs": sum(g["hr"] for g in recent), "hits": h,
    }


def compute_point_in_time_pitcher(game_log, before_date, fip_constant):
    """True point-in-time ERA and FIP: only starts strictly before `before_date` count.
    FIP = ((13*HR + 3*(BB+HBP) - 2*K) / IP) + constant."""
    prior = [g for g in game_log if g["date"] < before_date]
    ip = sum(g["ip"] for g in prior)
    if ip <= 0:
        return None
    er = sum(g["er"] for g in prior)
    hr = sum(g["hr"] for g in prior)
    bb = sum(g["bb"] for g in prior)
    hbp = sum(g["hbp"] for g in prior)
    so = sum(g["so"] for g in prior)
    era = 9 * er / ip
    fip = ((13 * hr + 3 * (bb + hbp) - 2 * so) / ip) + fip_constant
    return {"era": era, "fip": fip}


def fetch_league_fip_constant(season, team_ids):
    """FIP is calibrated so its league average matches the league's real ERA that season --
    that calibration constant shifts year to year with league-wide offense levels, so it's
    computed here from real league totals rather than a stale published number."""
    totals = {"er": 0, "ip": 0.0, "hr": 0, "bb": 0, "hbp": 0, "so": 0}
    for tid in team_ids:
        data = _get(f"/teams/{tid}/stats", stats="season", group="pitching", season=season)
        try:
            stat = data["stats"][0]["splits"][0]["stat"]
        except (KeyError, IndexError):
            continue
        totals["er"] += stat.get("earnedRuns", 0)
        totals["ip"] += parse_innings(stat.get("inningsPitched"))
        totals["hr"] += stat.get("homeRuns", 0)
        totals["bb"] += stat.get("baseOnBalls", 0)
        totals["hbp"] += stat.get("hitByPitch", 0)
        totals["so"] += stat.get("strikeOuts", 0)
        time.sleep(0.05)
    if totals["ip"] <= 0:
        return 3.10  # shouldn't happen; sane fallback close to modern-era real values
    lg_era = 9 * totals["er"] / totals["ip"]
    raw_fip = (13 * totals["hr"] + 3 * (totals["bb"] + totals["hbp"]) - 2 * totals["so"]) / totals["ip"]
    return lg_era - raw_fip


def fetch_pitcher_hand(pitcher_id, cache):
    """Cached across the whole ingest run (not just one season) -- a pitcher's throwing
    hand doesn't change year to year, and the same pitcher often appears across multiple
    seasons and as an opponent for many different teams."""
    if pitcher_id in cache:
        return cache[pitcher_id]
    hand = None
    try:
        data = _get(f"/people/{pitcher_id}")
        hand = data["people"][0]["pitchHand"]["code"]
    except (KeyError, IndexError):
        pass
    cache[pitcher_id] = hand
    return hand


def fetch_team_hitting_game_log(team_id, season):
    """Every game's raw batting line for a team, plus the gamePk to join against the
    schedule for that day's opposing probable starter. Used to compute point-in-time
    team OPS overall and split by the opposing starter's throwing hand."""
    data = _get(f"/teams/{team_id}/stats", stats="gameLog", group="hitting", season=season)
    try:
        splits = data["stats"][0]["splits"]
    except (KeyError, IndexError):
        return []
    log = []
    for s in splits:
        stat = s["stat"]
        log.append({
            "date": s["date"], "game_pk": s["game"]["gamePk"],
            "ab": stat.get("atBats", 0), "h": stat.get("hits", 0),
            "bb": stat.get("baseOnBalls", 0), "hbp": stat.get("hitByPitch", 0),
            "sf": stat.get("sacFlies", 0), "tb": stat.get("totalBases", 0),
        })
    log.sort(key=lambda g: g["date"])
    return log


def _ops_from(games):
    ab = sum(g["ab"] for g in games)
    if ab <= 0:
        return None
    h = sum(g["h"] for g in games)
    bb = sum(g["bb"] for g in games)
    hbp = sum(g["hbp"] for g in games)
    sf = sum(g["sf"] for g in games)
    tb = sum(g["tb"] for g in games)
    pa_denom = ab + bb + hbp + sf
    if pa_denom <= 0:
        return None
    obp = (h + bb + hbp) / pa_denom
    slg = tb / ab
    return obp + slg


def compute_point_in_time_team_offense(game_log, before_date, opposing_hand_by_gamepk):
    """Point-in-time team OPS, overall and split by the opposing starter's throwing hand,
    from games strictly before `before_date`."""
    prior = [g for g in game_log if g["date"] < before_date]
    if not prior:
        return None
    vs_l = [g for g in prior if opposing_hand_by_gamepk.get(g["game_pk"]) == "L"]
    vs_r = [g for g in prior if opposing_hand_by_gamepk.get(g["game_pk"]) == "R"]
    return {"ops": _ops_from(prior), "ops_vs_l": _ops_from(vs_l), "ops_vs_r": _ops_from(vs_r)}


def compute_hot_streak(games_by_team, team_id, before_date, window=10):
    """
    Real recent-form signal: win% over the team's last `window` games strictly
    before `before_date`. Replaces synthetic hot_streak_diff.
    """
    team_games = [g for g in games_by_team[team_id] if g["official_date"] < before_date]
    team_games.sort(key=lambda g: g["official_date"])
    recent = team_games[-window:]
    if not recent:
        return None
    wins = sum(
        1 for g in recent
        if (g["home_team_id"] == team_id and g["home_won"]) or
           (g["away_team_id"] == team_id and not g["home_won"])
    )
    return wins / len(recent)


def compute_point_in_time_record(games_by_team, team_id, before_date):
    """
    Real season-to-date signal, computed strictly as of `before_date` -- not the
    team's current/final win_pct applied uniformly to every game all season, which
    would let an April game "know" September's standings (look-ahead bias).

    Also returns Pythagorean win expectation (runs_for^2 / (runs_for^2 + runs_against^2)),
    a standard sabermetric estimate of "true" team strength that's less noisy than
    raw win-loss record over small samples of close games.
    """
    team_games = [g for g in games_by_team[team_id] if g["official_date"] < before_date]
    if not team_games:
        return None
    wins = runs_for = runs_against = 0
    for g in team_games:
        is_home = g["home_team_id"] == team_id
        won = g["home_won"] if is_home else not g["home_won"]
        wins += int(won)
        runs_for += g["home_score"] if is_home else g["away_score"]
        runs_against += g["away_score"] if is_home else g["home_score"]
    n = len(team_games)
    pyth_pct = (runs_for ** 2) / (runs_for ** 2 + runs_against ** 2) if (runs_for or runs_against) else 0.5
    return {"win_pct": wins / n, "pyth_pct": pyth_pct, "games_played": n}


def compute_h2h(games_by_matchup, home_id, away_id, before_date, seasons_back_games=None):
    """
    Real head-to-head signal: home team's win% against this specific opponent,
    using games strictly before `before_date`. Replaces synthetic h2h_diff.
    """
    key = tuple(sorted([home_id, away_id]))
    matchups = [g for g in games_by_matchup[key] if g["official_date"] < before_date]
    if not matchups:
        return None
    home_wins = sum(
        1 for g in matchups
        if (g["home_team_id"] == home_id and g["home_won"]) or
           (g["away_team_id"] == home_id and not g["home_won"])
    )
    return home_wins / len(matchups)


def load_bullpen_cache(db_path):
    """Persistent cache of per-game relief IP, keyed by game_pk. A completed game's
    boxscore never changes, so once fetched it's safe to reuse forever -- this is what
    turns a daily re-ingest from ~1,800 boxscore calls into just the new day's games."""
    try:
        conn = sqlite3.connect(db_path)
        rows = conn.execute("SELECT game_pk, home_ip, away_ip FROM _cache_bullpen_ip").fetchall()
        conn.close()
    except sqlite3.OperationalError:
        return {}
    return {pk: {"home": home_ip, "away": away_ip} for pk, home_ip, away_ip in rows}


def save_bullpen_cache(db_path, cache):
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE IF NOT EXISTS _cache_bullpen_ip "
                 "(game_pk INTEGER PRIMARY KEY, home_ip REAL, away_ip REAL)")
    # Skip entries where BOTH sides are None -- that's fetch_game_bullpen_ip's signature for
    # "the boxscore call itself failed" (network error), not a genuine immutable result, so
    # it shouldn't be cached permanently; it'll just get retried on the next run.
    rows = [(pk, v.get("home"), v.get("away")) for pk, v in cache.items()
            if not (v.get("home") is None and v.get("away") is None)]
    conn.executemany(
        "INSERT OR REPLACE INTO _cache_bullpen_ip (game_pk, home_ip, away_ip) VALUES (?, ?, ?)", rows)
    conn.commit()
    conn.close()


def load_pitcher_hand_cache(db_path):
    """Persistent cache of pitcher throwing hand, keyed by pitcher_id -- permanent, a
    pitcher doesn't change hands between runs or across seasons."""
    try:
        conn = sqlite3.connect(db_path)
        rows = conn.execute("SELECT pitcher_id, hand FROM _cache_pitcher_hand").fetchall()
        conn.close()
    except sqlite3.OperationalError:
        return {}
    return {pid: hand for pid, hand in rows}


def save_pitcher_hand_cache(db_path, cache):
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE IF NOT EXISTS _cache_pitcher_hand (pitcher_id INTEGER PRIMARY KEY, hand TEXT)")
    rows = [(pid, hand) for pid, hand in cache.items() if hand is not None]
    conn.executemany("INSERT OR REPLACE INTO _cache_pitcher_hand (pitcher_id, hand) VALUES (?, ?)", rows)
    conn.commit()
    conn.close()


def process_season(start_date, end_date, season, team_names, team_ids, pitcher_hand_cache,
                    compute_bullpen=False, bullpen_cache=None):
    """
    Build feature rows for ONE season. games_by_team/games_by_matchup are built fresh
    per call, so point-in-time win_pct/pyth_pct/hot_streak/h2h never bleed across a
    season boundary -- a team's May 2024 record shouldn't count as "history" for its
    April 2025 opener given full-season roster turnover between years. Same reasoning
    for pitcher ERA/FIP game logs and team OPS game logs: scoped one season at a time.

    compute_bullpen: bullpen fatigue needs one boxscore call PER GAME (not per team/pitcher
    like everything else here), so it's opt-in and meant only for the current season --
    that's also the only season predict_upcoming.py/app.py ever need it for live use.
    """
    print(f"Fetching schedule {start_date} to {end_date} (season {season})...")
    games, upcoming_games = fetch_schedule(start_date, end_date)
    print(f"  -> {len(games)} completed games, {len(upcoming_games)} upcoming/in-progress games")

    games_by_team = defaultdict(list)
    games_by_matchup = defaultdict(list)
    game_pk_info = {}
    for g in games:
        games_by_team[g["home_team_id"]].append(g)
        games_by_team[g["away_team_id"]].append(g)
        key = tuple(sorted([g["home_team_id"], g["away_team_id"]]))
        games_by_matchup[key].append(g)
        game_pk_info[g["game_pk"]] = g

    print(f"  Computing league FIP constant for {season}...")
    fip_constant = fetch_league_fip_constant(season, team_ids)
    print(f"    -> {fip_constant:.3f}")

    print(f"  Fetching pitcher game logs (ERA/FIP)...")
    pitcher_log_cache = {}
    def get_pitcher_log(pid):
        if pid not in pitcher_log_cache:
            pitcher_log_cache[pid] = fetch_pitcher_game_log(pid, season)
            time.sleep(0.1)
        return pitcher_log_cache[pid]

    print(f"  Fetching team hitting game logs (OPS, {len(team_ids)} teams)...")
    team_hitting_log = {}
    team_opp_hand_by_gamepk = {}
    for tid in team_ids:
        log = fetch_team_hitting_game_log(tid, season)
        team_hitting_log[tid] = log
        opp_hand = {}
        for entry in log:
            pk = entry["game_pk"]
            info = game_pk_info.get(pk)
            if not info:
                continue
            opposing_pid = (info["away_probable_pitcher_id"] if info["home_team_id"] == tid
                            else info["home_probable_pitcher_id"])
            if opposing_pid:
                opp_hand[pk] = fetch_pitcher_hand(opposing_pid, pitcher_hand_cache)
        team_opp_hand_by_gamepk[tid] = opp_hand
        time.sleep(0.1)

    # bullpen_cache (if passed in) is a persistent dict shared/mutated across the whole
    # build_dataset run and written back to the db at the end -- games already in it
    # (from a prior run) are completed and immutable, so skip re-fetching their boxscore.
    game_bullpen_ip = bullpen_cache if bullpen_cache is not None else {}
    if compute_bullpen:
        to_fetch = [g for g in games if g["game_pk"] not in game_bullpen_ip]
        print(f"  Fetching boxscores for bullpen fatigue "
              f"({len(to_fetch)} new, {len(games) - len(to_fetch)} cached, {len(games)} total games)...")
        for i, g in enumerate(to_fetch):
            if i % 100 == 0:
                print(f"    boxscore {i}/{len(to_fetch)}...")
            game_bullpen_ip[g["game_pk"]] = fetch_game_bullpen_ip(g["game_pk"])
            time.sleep(0.1)

    rows = []
    for i, g in enumerate(games):
        if i % 100 == 0:
            print(f"  processing game {i}/{len(games)}...")

        # Point-in-time, not the season's final/current standings applied to every game --
        # an April game only "knows" what happened before it.
        home_pit = compute_point_in_time_record(games_by_team, g["home_team_id"], g["official_date"])
        away_pit = compute_point_in_time_record(games_by_team, g["away_team_id"], g["official_date"])

        home_pitcher = compute_point_in_time_pitcher(
            get_pitcher_log(g["home_probable_pitcher_id"]), g["official_date"], fip_constant) \
            if g["home_probable_pitcher_id"] else None
        away_pitcher = compute_point_in_time_pitcher(
            get_pitcher_log(g["away_probable_pitcher_id"]), g["official_date"], fip_constant) \
            if g["away_probable_pitcher_id"] else None

        home_off = compute_point_in_time_team_offense(
            team_hitting_log[g["home_team_id"]], g["official_date"], team_opp_hand_by_gamepk[g["home_team_id"]])
        away_off = compute_point_in_time_team_offense(
            team_hitting_log[g["away_team_id"]], g["official_date"], team_opp_hand_by_gamepk[g["away_team_id"]])
        away_hand = fetch_pitcher_hand(g["away_probable_pitcher_id"], pitcher_hand_cache) \
            if g["away_probable_pitcher_id"] else None
        home_hand = fetch_pitcher_hand(g["home_probable_pitcher_id"], pitcher_hand_cache) \
            if g["home_probable_pitcher_id"] else None
        # "This team's OPS against pitchers of the same hand as TODAY's opposing starter"
        home_ops_vs_hand = (home_off.get(f"ops_vs_{away_hand.lower()}") if home_off and away_hand else None)
        away_ops_vs_hand = (away_off.get(f"ops_vs_{home_hand.lower()}") if away_off and home_hand else None)

        hot_home = compute_hot_streak(games_by_team, g["home_team_id"], g["official_date"])
        hot_away = compute_hot_streak(games_by_team, g["away_team_id"], g["official_date"])
        h2h_home_win_pct = compute_h2h(games_by_matchup, g["home_team_id"], g["away_team_id"], g["official_date"])

        home_fatigue = away_fatigue = None
        if compute_bullpen:
            home_fatigue = compute_point_in_time_bullpen_fatigue(
                games_by_team, g["home_team_id"], g["official_date"], game_bullpen_ip)
            away_fatigue = compute_point_in_time_bullpen_fatigue(
                games_by_team, g["away_team_id"], g["official_date"], game_bullpen_ip)

        rows.append({
            "game_pk": g["game_pk"],
            "season": season,
            "official_date": g["official_date"],
            "home_team_id": g["home_team_id"], "away_team_id": g["away_team_id"],
            "home_name": team_names.get(g["home_team_id"]), "away_name": team_names.get(g["away_team_id"]),
            "home_won": g["home_won"],
            "home_score": g["home_score"], "away_score": g["away_score"],
            # real features -- None where data wasn't available (e.g. no probable pitcher recorded,
            # team's first game of the season with no prior history, or no prior meetings this season)
            "home_win_pct": home_pit["win_pct"] if home_pit else None,
            "away_win_pct": away_pit["win_pct"] if away_pit else None,
            "home_pyth_pct": home_pit["pyth_pct"] if home_pit else None,
            "away_pyth_pct": away_pit["pyth_pct"] if away_pit else None,
            "home_starter_era": home_pitcher["era"] if home_pitcher else None,
            "away_starter_era": away_pitcher["era"] if away_pitcher else None,
            "home_starter_fip": home_pitcher["fip"] if home_pitcher else None,
            "away_starter_fip": away_pitcher["fip"] if away_pitcher else None,
            "home_team_ops": home_off["ops"] if home_off else None,
            "away_team_ops": away_off["ops"] if away_off else None,
            "home_ops_vs_hand": home_ops_vs_hand,
            "away_ops_vs_hand": away_ops_vs_hand,
            "home_hot_streak": hot_home, "away_hot_streak": hot_away,
            "h2h_home_win_pct": h2h_home_win_pct,
            # Only populated for the season(s) run with compute_bullpen=True (current season
            # only, by convention -- see build_dataset/CLI). None for other seasons, same
            # "honest gap, not bad data" treatment as hot_streak/h2h/ops_vs_hand.
            "home_bullpen_fatigue": home_fatigue, "away_bullpen_fatigue": away_fatigue,
        })

    # Upcoming games get team names attached for display, but nothing derived from an
    # outcome -- no score, no home_won, no win_pct/hot_streak/h2h. They exist only so a
    # "today's games" view has something to show; they must never feed the stats above,
    # which is why they're indexed and computed entirely separately from `games`.
    upcoming_rows = [{
        "game_pk": g["game_pk"],
        "official_date": g["official_date"],
        "status": g["status"],
        "home_team_id": g["home_team_id"], "away_team_id": g["away_team_id"],
        "home_name": team_names.get(g["home_team_id"]), "away_name": team_names.get(g["away_team_id"]),
        "home_probable_pitcher_id": g["home_probable_pitcher_id"],
        "away_probable_pitcher_id": g["away_probable_pitcher_id"],
    } for g in upcoming_games]

    return rows, upcoming_rows


def build_dataset(season_ranges, db_path):
    """season_ranges: list of (start_date, end_date, season) tuples, one per season to pull."""
    print(f"Fetching teams...")
    teams = fetch_teams()
    team_names = {t["team_id"]: t["name"] for t in teams}
    team_ids = [t["team_id"] for t in teams]

    # Persistent caches for data that's immutable once a game is final -- pitcher throwing
    # hand and per-game relief IP. Loaded here (from a prior run, if any), shared/mutated
    # across all seasons in this run, and saved back below so the NEXT run only fetches
    # genuinely new games/pitchers instead of re-pulling everything from scratch. This is
    # what makes a same-day incremental re-ingest fast instead of a full ~15-25 min pull.
    pitcher_hand_cache = load_pitcher_hand_cache(db_path)
    bullpen_cache = load_bullpen_cache(db_path)
    print(f"  Loaded cache: {len(pitcher_hand_cache)} pitcher hands, {len(bullpen_cache)} game boxscores")

    current_year = datetime.now().year
    all_rows, all_upcoming = [], []
    for start_date, end_date, season in season_ranges:
        # Bullpen fatigue's boxscore pull only runs for the current season -- that's the
        # only season live predictions ever need it for, and skipping past seasons avoids
        # ~4800 extra boxscore calls for data that would only ever be used in training.
        rows, upcoming_rows = process_season(start_date, end_date, season, team_names, team_ids,
                                              pitcher_hand_cache, compute_bullpen=(season == current_year),
                                              bullpen_cache=bullpen_cache)
        all_rows.extend(rows)
        all_upcoming.extend(upcoming_rows)

    save_pitcher_hand_cache(db_path, pitcher_hand_cache)
    save_bullpen_cache(db_path, bullpen_cache)

    conn = sqlite3.connect(db_path)
    import pandas as pd

    # Merge by season rather than wholesale replace: re-running just one season (e.g. to
    # pick up a new feature that only applies to the current year) shouldn't require
    # re-pulling every other season's data, which for a full history is by far the most
    # expensive part of this script. Rows for seasons NOT in this run are left untouched;
    # rows for seasons IN this run are fully replaced with the fresh pull.
    updated_seasons = {season for _, _, season in season_ranges}
    if all_rows:
        new_df = pd.DataFrame(all_rows)
        try:
            existing = pd.read_sql("SELECT * FROM real_games", conn)
            kept = existing[~existing["season"].isin(updated_seasons)]
            combined = pd.concat([kept, new_df], ignore_index=True, sort=False)
        except Exception:
            kept, combined = new_df.iloc[0:0], new_df
        combined.to_sql("real_games", conn, if_exists="replace", index=False)
        print(f"real_games: kept {len(kept)} existing rows (other seasons), "
              f"wrote {len(new_df)} fresh rows for {sorted(updated_seasons)} "
              f"-> {len(combined)} total")

    if all_upcoming:
        new_up = pd.DataFrame(all_upcoming)
        try:
            existing_up = pd.read_sql("SELECT * FROM upcoming_games", conn)
            # upcoming_games has no season column -- use the year prefix of official_date
            # as the equivalent grouping.
            existing_years = existing_up["official_date"].str.slice(0, 4).astype(int)
            kept_up = existing_up[~existing_years.isin(updated_seasons)]
            combined_up = pd.concat([kept_up, new_up], ignore_index=True, sort=False)
        except Exception:
            kept_up, combined_up = new_up.iloc[0:0], new_up
        combined_up.to_sql("upcoming_games", conn, if_exists="replace", index=False)
        print(f"upcoming_games: kept {len(kept_up)} existing rows, wrote {len(new_up)} fresh "
              f"rows -> {len(combined_up)} total")

    conn.commit()
    conn.close()
    print(f"Done -- updated season(s) {sorted(updated_seasons)} in {db_path}")


def fetch_game_bullpen_ip(game_pk):
    """One boxscore call gives BOTH teams' relief-pitcher innings for that game -- the
    boxscore's `pitchers` list is in usage order, so the first entry is always the
    starter (more reliable than matching probablePitcher, which occasionally differs
    from who actually started). Everyone after that is a reliever."""
    try:
        data = _get(f"/game/{game_pk}/boxscore")
    except Exception:
        return {"home": None, "away": None}
    result = {}
    for side in ("home", "away"):
        team = data.get("teams", {}).get(side, {})
        pitcher_ids = team.get("pitchers", [])
        if not pitcher_ids:
            result[side] = None
            continue
        relief_ip = 0.0
        for pid in pitcher_ids[1:]:  # skip pitchers[0] -- the starter
            p = team.get("players", {}).get(f"ID{pid}", {})
            ip_str = p.get("stats", {}).get("pitching", {}).get("inningsPitched")
            relief_ip += parse_innings(ip_str)
        result[side] = relief_ip
    return result


def compute_point_in_time_bullpen_fatigue(games_by_team, team_id, before_date, game_bullpen_ip, window=3):
    """Average relief innings thrown per game over the team's last `window` games
    strictly before `before_date` -- higher means a more taxed bullpen heading into
    this game. Same "last N games" window convention as compute_hot_streak."""
    team_games = [g for g in games_by_team[team_id] if g["official_date"] < before_date]
    team_games.sort(key=lambda g: g["official_date"])
    recent = team_games[-window:]
    if not recent:
        return None
    total, n = 0.0, 0
    for g in recent:
        side = "home" if g["home_team_id"] == team_id else "away"
        ip = game_bullpen_ip.get(g["game_pk"], {}).get(side)
        if ip is not None:
            total += ip
            n += 1
    return total / n if n else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", help="YYYY-MM-DD (single-season mode)")
    parser.add_argument("--end", help="YYYY-MM-DD (single-season mode)")
    parser.add_argument("--season", type=int, default=None, help="defaults to start year")
    parser.add_argument("--seasons", help="comma-separated years for a multi-season pull, "
                                           "e.g. --seasons 2024,2025,2026 (overrides --start/--end)")
    parser.add_argument("--db", default="mlb_real.db")
    args = parser.parse_args()

    if args.seasons:
        today = datetime.now().date()
        years = [int(y) for y in args.seasons.split(",")]
        ranges = []
        for year in years:
            start = f"{year}-03-01"
            # Regular season typically ends late Sept/early Oct; Nov 15 is a safe upper
            # bound for a past season. For the current year, extend ~2 weeks past today --
            # querying a future date is fine (those games just aren't "Final" yet, so they
            # land in upcoming_games, never real_games/training); without this, "picks for
            # tomorrow" has literally nothing to look at since the schedule was never fetched
            # that far out.
            end = (today + timedelta(days=14)).isoformat() if year == today.year else f"{year}-11-15"
            ranges.append((start, end, year))
        build_dataset(ranges, args.db)
    else:
        if not (args.start and args.end):
            parser.error("either --seasons, or both --start and --end, are required")
        season = args.season or int(args.start[:4])
        build_dataset([(args.start, args.end, season)], args.db)
