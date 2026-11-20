"""
ingest_nba_stats.py

Builds nba_real.db: every NBA game since 2018-19 with PRE-GAME ("point-in-time") features, the real
result, and -- where ESPN still has them -- the real DraftKings/Caesars/etc. closing line.

Sources (all verified live before building on them):
  * nba_api (stats.nba.com): one LeagueGameLog call per season returns every team's box score
    (and one more returns every player's) -- the raw material for ratings, the "four factors",
    rest and availability.
  * ESPN's public site + core APIs: closing spread / total / moneylines for finished games, and
    the schedule + current lines for upcoming ones. Same family of source the NFL side uses.

The key design rule: a single class, TeamStateEngine, turns "what had happened before this game"
into features. Training calls it game by game in date order (features first, THEN update with the
result), and the live site calls it once on the final state -- so a feature can never mean one
thing in training and another when serving a prediction.

Seasons are named by their start year: 2026 means the 2026-27 season.

Usage:
    python3 ingest_nba_stats.py --seasons 2018,2019,2020,2021,2022,2023,2024,2025,2026 --db nba_real.db
    python3 ingest_nba_stats.py --seasons 2026 --db nba_real.db        # daily refresh: current season only
"""
import argparse
import datetime
import sqlite3
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

ESPN_SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
ESPN_CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba"
HEADERS = {"User-Agent": "Mozilla/5.0 (GametimePicks)"}

# ESPN uses a few different abbreviations than stats.nba.com.
ESPN_TO_NBA_ABBR = {"GS": "GSW", "NO": "NOP", "NY": "NYK", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS"}

# --- Elo settings (FiveThirtyEight-style: margin-of-victory multiplier, carry-over regressed to the mean) ---
ELO_START, ELO_K, ELO_HOME_ADV, ELO_CARRY = 1500.0, 20.0, 70.0, 0.75
PRIOR_GAMES = 15          # how many games' worth of weight last season's rating gets early in a season
ROTATION_LOOKBACK = 10    # a player is "in the rotation" if he played in one of the team's last 10 games
ROTATION_MIN_MINUTES = 12


def _get(url, params=None, tries=3, timeout=25):
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(1.2 * (attempt + 1))
    return None


# ----------------------------------------------------------------------------------------------
# nba_api pulls
# ----------------------------------------------------------------------------------------------
def season_label(year):
    return f"{year}-{str(year + 1)[-2:]}"


def fetch_season_logs(year):
    """(team_log, player_log) DataFrames for one regular season, straight from stats.nba.com."""
    from nba_api.stats.endpoints import leaguegamelog
    out = []
    for kind in ("T", "P"):
        for attempt in range(4):
            try:
                df = leaguegamelog.LeagueGameLog(season=season_label(year), season_type_all_star="Regular Season",
                                                  player_or_team_abbreviation=kind, timeout=40).get_data_frames()[0]
                out.append(df)
                break
            except Exception as e:
                if attempt == 3:
                    raise
                print(f"  nba_api {kind} {year} retry after {type(e).__name__}")
                time.sleep(2 * (attempt + 1))
        time.sleep(0.6)
    return out[0], out[1]


def pair_games(team_log, year):
    """One row per game (home vs away) from the two team rows each game has in the log."""
    t = team_log.copy()
    t["is_home"] = t["MATCHUP"].str.contains(" vs. ")
    cols = ["TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME", "MIN", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB",
            "REB", "AST", "STL", "BLK", "TOV", "PF", "PTS"]
    home = t[t["is_home"]].set_index("GAME_ID")[["GAME_DATE"] + cols]
    away = t[~t["is_home"]].set_index("GAME_ID")[cols]
    g = home.join(away, lsuffix="_h", rsuffix="_a", how="inner").reset_index()
    g["season"] = year
    return g.sort_values(["GAME_DATE", "GAME_ID"]).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# the point-in-time engine
# ----------------------------------------------------------------------------------------------
def possessions(fga, fta, oreb, tov):
    return fga + 0.44 * fta - oreb + tov


class _Team:
    __slots__ = ("elo", "gp", "tot", "opp", "last10", "dates", "last_date", "prior_net", "roster", "game_idx")

    def __init__(self):
        self.elo = ELO_START
        self.prior_net = 0.0
        self.roster = {}      # player_id -> {"min": deque, "val": deque, "last": team game idx}
        self.reset_season()

    def reset_season(self):
        self.gp = 0
        self.tot = defaultdict(float)
        self.opp = defaultdict(float)
        self.last10 = deque(maxlen=10)
        self.dates = deque(maxlen=12)
        self.last_date = None
        self.game_idx = 0
        for p in self.roster.values():       # last season's appearances must not count as "recent": a player who
            p["last"] = -10 ** 6             # left the team would otherwise look "missing" for the whole new season


class TeamStateEngine:
    """Running per-team state. features_for() is read-only; update() folds a finished game in."""

    def __init__(self):
        self.teams = defaultdict(_Team)
        self.season = None

    # ---- season rollover: remember last season's final rating, regress Elo toward the mean ----
    def start_season(self, year):
        for t in self.teams.values():
            if t.gp:
                t.prior_net = self._net(t, blend=False)
            t.elo = ELO_START + ELO_CARRY * (t.elo - ELO_START)
            t.reset_season()
        self.season = year

    @staticmethod
    def _net(t, blend=True):
        if t.gp == 0:
            return t.prior_net if blend else 0.0
        poss = (t.tot["poss"] + t.opp["poss"]) / 2
        raw = 100 * (t.tot["pts"] - t.opp["pts"]) / poss if poss else 0.0
        return (raw * t.gp + t.prior_net * PRIOR_GAMES) / (t.gp + PRIOR_GAMES) if blend else raw

    def _team_profile(self, t):
        """Season-to-date ratings and four factors (offense AND what the defense allows)."""
        if t.gp == 0:
            return None
        o, d = t.tot, t.opp
        poss = (o["poss"] + d["poss"]) / 2
        off_rtg, def_rtg = 100 * o["pts"] / poss, 100 * d["pts"] / poss
        efg = (o["fgm"] + 0.5 * o["fg3m"]) / o["fga"]
        d_efg = (d["fgm"] + 0.5 * d["fg3m"]) / d["fga"]
        tov, d_tov = o["tov"] / o["poss"], d["tov"] / d["poss"]
        orb, d_orb = o["oreb"] / (o["oreb"] + d["dreb"]), d["oreb"] / (d["oreb"] + o["dreb"])
        ftr, d_ftr = o["ftm"] / o["fga"], d["ftm"] / d["fga"]
        return {"off_rtg": off_rtg, "def_rtg": def_rtg, "net_raw": off_rtg - def_rtg, "pace": poss / t.gp,
                "efg": efg - d_efg, "tov": d_tov - tov, "orb": orb - d_orb, "ftr": ftr - d_ftr}

    def _availability(self, t, present=None, absent=None):
        """Share of the rotation's minutes / production that is missing from this game.
        present: set of player ids who actually played (training). absent: set of ids ruled out (live)."""
        if t.gp < 3:
            return 0.0, 0.0
        cands = []
        for pid, p in t.roster.items():
            if t.game_idx - p["last"] > ROTATION_LOOKBACK or not p["min"]:
                continue
            avg_min = sum(p["min"]) / len(p["min"])
            if avg_min < ROTATION_MIN_MINUTES:
                continue
            val = avg_min * (sum(p["val"]) / len(p["val"]))
            cands.append((pid, avg_min, max(val, 0.0)))
        if not cands:
            return 0.0, 0.0
        tot_min, tot_val = sum(c[1] for c in cands), sum(c[2] for c in cands)
        if present is not None:
            miss = [c for c in cands if c[0] not in present]
        else:
            miss = [c for c in cands if c[0] in (absent or ())]
        return (sum(c[1] for c in miss) / tot_min, (sum(c[2] for c in miss) / tot_val) if tot_val else 0.0)

    def side_features(self, team_id, date, present=None, absent=None, extra_dates=()):
        """extra_dates: scheduled/played game dates the engine has not folded in yet (used for upcoming games, so a
        game four days out is not treated as if the team had been resting since its last COMPLETED game)."""
        t = self.teams[team_id]
        prof = self._team_profile(t)
        last = t.last_date
        extra = [d for d in extra_dates if (last is None or d > last) and d < date]
        if extra:
            last = max(extra)
        rest = 7 if last is None else min(7, max(0, (date - last).days - 1))
        density = sum(1 for d in list(t.dates) + extra if 0 < (date - d).days <= 6)
        miss_min, miss_val = self._availability(t, present, absent)
        net = self._net(t)
        l10 = (sum(t.last10) / len(t.last10)) if t.last10 else net
        f = {"elo": t.elo, "gp": t.gp, "win_pct": (t.tot["wins"] / t.gp) if t.gp else 0.5, "net": net,
             "net_l10": (l10 * len(t.last10) + net * 5) / (len(t.last10) + 5),   # shrink short samples toward the season rating
             "rest": rest, "b2b": 1.0 if (last is not None and rest == 0) else 0.0, "density": density,
             "miss_min": miss_min, "miss_val": miss_val}
        for k in ("off_rtg", "def_rtg", "efg", "tov", "orb", "ftr", "pace"):
            f[k] = prof[k] if prof else 0.0
        return f

    def features_for(self, home_id, away_id, date, home_present=None, away_present=None, home_absent=None, away_absent=None,
                     home_extra_dates=(), away_extra_dates=()):
        h = self.side_features(home_id, date, home_present, home_absent, home_extra_dates)
        a = self.side_features(away_id, date, away_present, away_absent, away_extra_dates)
        row = {"h_" + k: v for k, v in h.items()}
        row.update({"a_" + k: v for k, v in a.items()})
        for k in ("elo", "net", "net_l10", "win_pct", "efg", "tov", "orb", "ftr", "off_rtg", "def_rtg", "rest", "b2b",
                  "density", "miss_min", "miss_val", "pace"):
            row[k + "_diff"] = h[k] - a[k]
        # Elo difference including home court, expressed the way Elo wants it
        row["elo_home_diff"] = h["elo"] - a["elo"] + ELO_HOME_ADV
        return row

    def update(self, g, home_players, away_players):
        """Fold a finished game into the state. g is a row from pair_games; *_players are lists of
        (player_id, minutes, production_per_minute) for who played."""
        date = pd.Timestamp(g["GAME_DATE"]).date()
        h, a = self.teams[g["TEAM_ID_h"]], self.teams[g["TEAM_ID_a"]]
        # Elo (before touching anything else)
        mov = g["PTS_h"] - g["PTS_a"]
        diff = h.elo + ELO_HOME_ADV - a.elo
        exp_h = 1 / (1 + 10 ** (-diff / 400))
        win_h = 1.0 if mov > 0 else 0.0
        winner_diff = diff if mov > 0 else -diff
        mult = ((abs(mov) + 3) ** 0.8) / (7.5 + 0.006 * winner_diff)
        shift = ELO_K * mult * (win_h - exp_h)
        h.elo += shift
        a.elo -= shift

        for me, opp, sfx, osfx, players, won in ((h, a, "_h", "_a", home_players, mov > 0), (a, h, "_a", "_h", away_players, mov < 0)):
            for key in ("fgm", "fga", "fg3m", "ftm", "fta", "oreb", "dreb", "tov", "pts"):
                col = {"fgm": "FGM", "fga": "FGA", "fg3m": "FG3M", "ftm": "FTM", "fta": "FTA", "oreb": "OREB", "dreb": "DREB",
                       "tov": "TOV", "pts": "PTS"}[key]
                me.tot[key] += g[col + sfx]
                me.opp[key] += g[col + osfx]
            mp = possessions(g["FGA" + sfx], g["FTA" + sfx], g["OREB" + sfx], g["TOV" + sfx])
            op = possessions(g["FGA" + osfx], g["FTA" + osfx], g["OREB" + osfx], g["TOV" + osfx])
            me.tot["poss"] += mp
            me.opp["poss"] += op
            me.tot["wins"] += 1.0 if won else 0.0
            me.gp += 1
            me.game_idx += 1
            avg_poss = (mp + op) / 2
            me.last10.append(100 * (g["PTS" + sfx] - g["PTS" + osfx]) / avg_poss if avg_poss else 0.0)
            me.dates.append(date)
            me.last_date = date
            for pid, minutes, val in players:
                p = me.roster.setdefault(pid, {"min": deque(maxlen=15), "val": deque(maxlen=15), "last": 0})
                p["min"].append(minutes)
                p["val"].append(val)
                p["last"] = me.game_idx


def player_rows_by_game(player_log):
    """{game_id: {team_id: [(player_id, minutes, production_per_min), ...]}} from the player log."""
    out = defaultdict(lambda: defaultdict(list))
    pl = player_log
    mins = pl["MIN"].fillna(0).astype(float)
    prod = (pl["PTS"] + 0.7 * pl["REB"] + 0.7 * pl["AST"] + pl["STL"] + pl["BLK"] - pl["TOV"]).astype(float)
    for gid, tid, pid, m, pr in zip(pl["GAME_ID"], pl["TEAM_ID"], pl["PLAYER_ID"], mins, prod):
        if m <= 0:
            continue
        out[gid][tid].append((int(pid), float(m), float(pr) / float(m)))
    return out


def build_feature_rows(games_by_season, players_by_season, engine=None, existing_engine_state=None):
    """Walk every season in order, emitting one feature row per game."""
    engine = engine or TeamStateEngine()
    rows = []
    for year in sorted(games_by_season):
        engine.start_season(year)
        pmap = players_by_season.get(year, {})
        for _, g in games_by_season[year].iterrows():
            date = pd.Timestamp(g["GAME_DATE"]).date()
            hp = pmap.get(g["GAME_ID"], {}).get(g["TEAM_ID_h"], [])
            ap = pmap.get(g["GAME_ID"], {}).get(g["TEAM_ID_a"], [])
            feats = engine.features_for(g["TEAM_ID_h"], g["TEAM_ID_a"], date,
                                        home_present={p[0] for p in hp} if hp else None,
                                        away_present={p[0] for p in ap} if ap else None)
            rows.append({
                "game_id": g["GAME_ID"], "season": int(year), "game_date": str(date),
                "home_team_id": int(g["TEAM_ID_h"]), "away_team_id": int(g["TEAM_ID_a"]),
                "home_abbr": g["TEAM_ABBREVIATION_h"], "away_abbr": g["TEAM_ABBREVIATION_a"],
                "home_score": int(g["PTS_h"]), "away_score": int(g["PTS_a"]),
                "home_won": int(g["PTS_h"] > g["PTS_a"]), **feats,
            })
            engine.update(g, hp, ap)
    return rows, engine


# ----------------------------------------------------------------------------------------------
# ESPN: event ids + closing odds
# ----------------------------------------------------------------------------------------------
def espn_events_for_date(d):
    """[(event_id, home_abbr, away_abbr)] for one date (YYYY-MM-DD), abbreviations converted to NBA's."""
    j = _get(ESPN_SITE + "/scoreboard", {"dates": d.replace("-", "")})
    out = []
    for e in (j or {}).get("events", []):
        comp = e["competitions"][0]
        sides = {c["homeAway"]: ESPN_TO_NBA_ABBR.get(c["team"]["abbreviation"], c["team"]["abbreviation"])
                 for c in comp["competitors"]}
        if "home" in sides and "away" in sides:
            out.append((e["id"], sides["home"], sides["away"]))
    return out


def _american(node):
    """ESPN gives prices as {'american': '-110', ...} or a plain number."""
    if node is None:
        return None
    if isinstance(node, dict):
        node = node.get("american")
    try:
        return float(str(node).replace("+", ""))
    except (TypeError, ValueError):
        return None


def fetch_event_odds(event_id):
    """Closing (or current) spread / total / moneylines for one event, from the book ESPN ranks first."""
    j = _get(f"{ESPN_CORE}/events/{event_id}/competitions/{event_id}/odds")
    items = (j or {}).get("items") or []
    if not items:
        return None
    it = items[0]
    home, away = it.get("homeTeamOdds") or {}, it.get("awayTeamOdds") or {}
    close_h, close_a = home.get("close") or {}, away.get("close") or {}
    ml_h = _american(close_h.get("moneyLine")) if close_h.get("moneyLine") is not None else home.get("moneyLine")
    ml_a = _american(close_a.get("moneyLine")) if close_a.get("moneyLine") is not None else away.get("moneyLine")
    spread = it.get("spread")
    if spread is None or (ml_h is None and ml_a is None):
        return None
    # "spread" is a magnitude; the favorite flag says which side it belongs to.
    if home.get("favorite"):
        home_spread = -abs(float(spread))
    elif away.get("favorite"):
        home_spread = abs(float(spread))
    else:
        home_spread = 0.0
    total = it.get("overUnder")
    close_total = ((it.get("close") or {}).get("total") or {}).get("american")
    try:
        total = float(close_total) if close_total is not None else (float(total) if total is not None else None)
    except (TypeError, ValueError):
        pass
    return {"home_spread": home_spread, "total": total, "home_ml": ml_h, "away_ml": ml_a,
            "odds_provider": (it.get("provider") or {}).get("name")}


def load_stored_odds(db_path):
    """{game_id: {odds fields}} already saved in the DB, so a rebuild only fetches what is new."""
    try:
        conn = sqlite3.connect(db_path)
        df = pd.read_sql("SELECT game_id, espn_event_id, home_spread, total, home_ml, away_ml, odds_provider FROM real_games "
                         "WHERE espn_event_id IS NOT NULL", conn)
        conn.close()
    except Exception:
        return {}
    return {r["game_id"]: {k: (None if pd.isna(v) else v) for k, v in r.items() if k != "game_id"}
            for r in df.to_dict("records")}


def attach_odds(rows, odds_from_year, workers=8, stored=None):
    """Adds spread/total/moneylines (and the ESPN event id) to every finished game from odds_from_year on."""
    stored = stored or {}
    targets = []
    for r in rows:
        if r["season"] < odds_from_year:
            continue
        if r["game_id"] in stored and stored[r["game_id"]].get("home_ml") is not None:
            r.update(stored[r["game_id"]])      # already have this game's closing line
        else:
            targets.append(r)
    dates = sorted({r["game_date"] for r in targets})
    print(f"  odds: {len(rows) - len(targets)} games already have lines; looking up ESPN events for {len(dates)} dates...")
    with ThreadPoolExecutor(workers) as ex:
        per_date = dict(zip(dates, ex.map(espn_events_for_date, dates)))
    key_to_event = {}
    for d, evs in per_date.items():
        for eid, h, a in evs:
            key_to_event[(d, h, a)] = eid
    jobs = []
    for r in targets:
        eid = key_to_event.get((r["game_date"], r["home_abbr"], r["away_abbr"]))
        r["espn_event_id"] = eid
        if eid:
            jobs.append(r)
    print(f"  odds: matched {len(jobs)}/{len(targets)} games to ESPN events; pulling lines...")
    with ThreadPoolExecutor(workers) as ex:
        results = list(ex.map(lambda r: fetch_event_odds(r["espn_event_id"]), jobs))
    got = 0
    for r, o in zip(jobs, results):
        if o:
            r.update(o)
            got += 1
    print(f"  odds: {got} games have a usable line")


# ----------------------------------------------------------------------------------------------
# main build
# ----------------------------------------------------------------------------------------------
def _merge_by_season(df, table, conn, seasons):
    exists = conn.execute("SELECT name FROM sqlite_master WHERE name=?", (table,)).fetchone()
    if exists:
        conn.execute(f"DELETE FROM {table} WHERE season IN ({','.join('?' * len(seasons))})", list(seasons))
        df.to_sql(table, conn, if_exists="append", index=False)
    else:
        df.to_sql(table, conn, if_exists="replace", index=False)


def build_dataset(seasons, db_path, odds_from_year=2023, player_seasons_kept=3):
    seasons = sorted(seasons)
    games_by_season, players_by_season, team_logs, player_logs = {}, {}, {}, {}

    # The engine needs the full history (Elo and the season-to-season carry-over depend on it), so always
    # replay from 2018-19 even when only the current season is being refreshed -- about a second per pull.
    pull = list(range(2018, max(seasons) + 1))
    for y in pull:
        print(f"Fetching {season_label(y)} from nba_api...")
        tl, pl = fetch_season_logs(y)
        if tl.empty:
            continue
        team_logs[y], player_logs[y] = tl, pl
        games_by_season[y] = pair_games(tl, y)
        players_by_season[y] = player_rows_by_game(pl)
    rows, engine = build_feature_rows(games_by_season, players_by_season)
    keep = [r for r in rows if r["season"] in seasons]
    if odds_from_year is not None:
        attach_odds(keep, odds_from_year, stored=load_stored_odds(db_path))

    df = pd.DataFrame(keep)
    for c in ("espn_event_id", "home_spread", "total", "home_ml", "away_ml", "odds_provider"):
        if c not in df.columns:
            df[c] = None

    tg = pd.concat([team_logs[y].assign(season=y) for y in seasons if y in team_logs], ignore_index=True)
    recent = [y for y in seasons if y in player_logs and y > max(seasons) - player_seasons_kept]
    pg = pd.concat([player_logs[y].assign(season=y) for y in recent], ignore_index=True) if recent else pd.DataFrame()

    conn = sqlite3.connect(db_path)
    _merge_by_season(df, "real_games", conn, seasons)
    _merge_by_season(tg, "team_games", conn, seasons)
    if len(pg):
        _merge_by_season(pg, "player_games", conn, recent)
    conn.commit()
    conn.close()
    print(f"Saved {len(df)} games for seasons {seasons} to {db_path}")
    return engine


# ----------------------------------------------------------------------------------------------
# catch-up from ESPN (no stats.nba.com)
# ----------------------------------------------------------------------------------------------
# stats.nba.com blocks most cloud hosts, so the hosted site could never pull new games with nba_api and its
# ratings, records and props froze at the day the seed database was built. ESPN's box scores are reachable
# from anywhere and carry the same numbers, so new games are appended from there; the engine then replays the
# stored history exactly as it does for training.
def _int(x, default=0):
    try:
        return int(float(str(x).strip().replace("+", "")))
    except (TypeError, ValueError):
        return default


def _made_att(x):
    a, _, b = str(x or "0-0").partition("-")
    return _int(a), _int(b)


def _et_date(iso_utc):
    from zoneinfo import ZoneInfo
    d = datetime.datetime.fromisoformat(iso_utc.replace("Z", "+00:00"))
    return d.astimezone(ZoneInfo("America/New_York")).date().isoformat()


def fetch_espn_box(event_id):
    """{abbr: {"players": [...], "team_stats": {...}}} for one finished game, or None if ESPN has no box score."""
    j = _get(ESPN_SITE + "/summary", {"event": event_id})
    box = (j or {}).get("boxscore") or {}
    stats_by_abbr = {}
    for t in box.get("teams", []):
        stats_by_abbr[ESPN_TO_NBA_ABBR.get(t["team"]["abbreviation"], t["team"]["abbreviation"])] = {
            x.get("name"): x.get("displayValue") for x in t.get("statistics", [])}
    out = {}
    for blk in box.get("players", []):
        abbr = ESPN_TO_NBA_ABBR.get(blk["team"]["abbreviation"], blk["team"]["abbreviation"])
        sec = (blk.get("statistics") or [{}])[0]
        keys = sec.get("keys") or []
        players = []
        for a in sec.get("athletes", []):
            if a.get("didNotPlay") or not a.get("stats"):
                continue
            v = dict(zip(keys, a["stats"]))
            mins = _int(v.get("minutes"))
            if mins <= 0:
                continue
            fgm, fga = _made_att(v.get("fieldGoalsMade-fieldGoalsAttempted"))
            f3m, f3a = _made_att(v.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted"))
            ftm, fta = _made_att(v.get("freeThrowsMade-freeThrowsAttempted"))
            players.append({"espn_id": a["athlete"]["id"], "name": a["athlete"]["displayName"], "MIN": mins, "PTS": _int(v.get("points")),
                            "FGM": fgm, "FGA": fga, "FG3M": f3m, "FG3A": f3a, "FTM": ftm, "FTA": fta,
                            "OREB": _int(v.get("offensiveRebounds")), "DREB": _int(v.get("defensiveRebounds")),
                            "REB": _int(v.get("rebounds")), "AST": _int(v.get("assists")), "STL": _int(v.get("steals")),
                            "BLK": _int(v.get("blocks")), "TOV": _int(v.get("turnovers")), "PF": _int(v.get("fouls")),
                            "PLUS_MINUS": _int(v.get("plusMinus"))})
        out[abbr] = {"players": players, "team_stats": stats_by_abbr.get(abbr, {})}
    return out if len(out) == 2 else None


def _team_totals(players, ts):
    """Team box-score row from the player lines, with the team-level extras (team rebounds / turnovers) taken from
    ESPN's team stats so the totals match what stats.nba.com reports."""
    t = {k: sum(p[k] for p in players) for k in ("PTS", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "AST", "STL",
                                                  "BLK", "TOV", "PF")}
    t["MIN"] = int(round(sum(p["MIN"] for p in players) / 5.0) * 5)   # player minutes are rounded; a team plays 240 (+25 per overtime)
    if ts.get("totalRebounds"):
        t["REB"] = _int(ts["totalRebounds"])
    if ts.get("offensiveRebounds"):
        t["OREB"] = _int(ts["offensiveRebounds"])
    if ts.get("defensiveRebounds"):
        t["DREB"] = _int(ts["defensiveRebounds"])
    if ts.get("totalTurnovers"):
        t["TOV"] = _int(ts["totalTurnovers"])
    return t


def catch_up_from_espn(db_path, season, through=None, verbose=True):
    """Append every finished game of `season` that the database doesn't have yet (box scores from ESPN), then add
    its point-in-time feature row + closing odds to real_games. Returns the number of games added."""
    conn = sqlite3.connect(db_path)
    tg = pd.read_sql("SELECT * FROM team_games", conn)
    pg = pd.read_sql("SELECT PLAYER_ID, PLAYER_NAME, TEAM_ABBREVIATION, GAME_DATE FROM player_games", conn)
    cur = tg[tg["season"] == season]
    have = set()
    if len(cur):
        for _, g in pair_games(cur, season).iterrows():
            have.add((str(g["GAME_DATE"])[:10], g["TEAM_ABBREVIATION_h"], g["TEAM_ABBREVIATION_a"]))
        start = datetime.date.fromisoformat(str(cur["GAME_DATE"].max())[:10]) - datetime.timedelta(days=1)
    else:
        start = datetime.date(season, 10, 1)
    end = through or datetime.date.today()
    team_meta = {r["TEAM_ABBREVIATION"]: (int(r["TEAM_ID"]), r["TEAM_NAME"])
                 for _, r in tg.sort_values("GAME_DATE").drop_duplicates("TEAM_ID", keep="last").iterrows()}

    from nba_props import norm_name
    pg = pg.sort_values("GAME_DATE")
    by_name_team, by_name = {}, {}
    for r in pg.itertuples():
        k = norm_name(r.PLAYER_NAME)
        by_name_team[(k, r.TEAM_ABBREVIATION)] = int(r.PLAYER_ID)
        by_name[k] = int(r.PLAYER_ID)

    def pid_for(p, abbr):
        k = norm_name(p["name"])
        return by_name_team.get((k, abbr)) or by_name.get(k) or 9_000_000 + int(p["espn_id"])   # new player: stable synthetic id

    new_team, new_player, added_ids = [], [], []
    d = start
    while d <= end:
        j = _get(ESPN_SITE + "/scoreboard", {"dates": d.isoformat().replace("-", "")})
        for e in (j or {}).get("events", []):
            if e["status"]["type"]["name"] != "STATUS_FINAL" or (e.get("season") or {}).get("type") != 2:
                continue                                   # unfinished, or preseason / playoffs
            if e["competitions"][0].get("neutralSite"):
                continue    # neutral-site games (Mexico City, Paris...) have no home team; the stats.nba.com build drops them too
            sides = {c["homeAway"]: ESPN_TO_NBA_ABBR.get(c["team"]["abbreviation"], c["team"]["abbreviation"])
                     for c in e["competitions"][0]["competitors"]}
            h, a, gdate, eid = sides.get("home"), sides.get("away"), _et_date(e["date"]), e["id"]
            if not h or not a or (gdate, h, a) in have or h not in team_meta or a not in team_meta:
                continue
            box = fetch_espn_box(eid)
            if not box or h not in box or a not in box:
                continue
            gid = f"E{eid}"
            tot = {ab: _team_totals(box[ab]["players"], box[ab]["team_stats"]) for ab in (h, a)}
            for ab, opp in ((h, a), (a, h)):
                tid, tname = team_meta[ab]
                row = {"SEASON_ID": f"2{season}", "TEAM_ID": tid, "TEAM_ABBREVIATION": ab, "TEAM_NAME": tname, "GAME_ID": gid,
                       "GAME_DATE": gdate, "MATCHUP": f"{ab} vs. {opp}" if ab == h else f"{ab} @ {opp}",
                       "WL": "W" if tot[ab]["PTS"] > tot[opp]["PTS"] else "L", **tot[ab],
                       "PLUS_MINUS": tot[ab]["PTS"] - tot[opp]["PTS"], "VIDEO_AVAILABLE": 0, "season": season}
                row["FG_PCT"] = round(row["FGM"] / row["FGA"], 3) if row["FGA"] else 0.0
                row["FG3_PCT"] = round(row["FG3M"] / row["FG3A"], 3) if row["FG3A"] else 0.0
                row["FT_PCT"] = round(row["FTM"] / row["FTA"], 3) if row["FTA"] else 0.0
                new_team.append(row)
                for p in box[ab]["players"]:
                    pr = {"SEASON_ID": f"2{season}", "PLAYER_ID": pid_for(p, ab), "PLAYER_NAME": p["name"], "TEAM_ID": tid,
                          "TEAM_ABBREVIATION": ab, "TEAM_NAME": tname, "GAME_ID": gid, "GAME_DATE": gdate, "MATCHUP": row["MATCHUP"],
                          "WL": row["WL"], "VIDEO_AVAILABLE": 0, "season": season,
                          **{k: p[k] for k in ("MIN", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "AST", "STL",
                                               "BLK", "TOV", "PF", "PTS", "PLUS_MINUS")}}
                    pr["FG_PCT"] = round(pr["FGM"] / pr["FGA"], 3) if pr["FGA"] else 0.0
                    pr["FG3_PCT"] = round(pr["FG3M"] / pr["FG3A"], 3) if pr["FG3A"] else 0.0
                    pr["FT_PCT"] = round(pr["FTM"] / pr["FTA"], 3) if pr["FTA"] else 0.0
                    pr["FANTASY_PTS"] = round(pr["PTS"] + 1.2 * pr["REB"] + 1.5 * pr["AST"] + 3 * pr["STL"] + 3 * pr["BLK"] - pr["TOV"], 1)
                    new_player.append(pr)
            added_ids.append(gid)
            time.sleep(0.15)
        d += datetime.timedelta(days=1)
    if not added_ids:
        conn.close()
        if verbose:
            print("NBA catch-up: no new finished games.")
        return 0

    tcols = [r[1] for r in conn.execute("PRAGMA table_info(team_games)")]
    pcols = [r[1] for r in conn.execute("PRAGMA table_info(player_games)")]
    pd.DataFrame(new_team).reindex(columns=tcols).to_sql("team_games", conn, if_exists="append", index=False)
    pd.DataFrame(new_player).reindex(columns=pcols).to_sql("player_games", conn, if_exists="append", index=False)
    conn.commit()

    # feature rows for the new games: replay the stored history through the same engine, keep only the new rows
    tg = pd.read_sql("SELECT * FROM team_games", conn)
    pg_all = pd.read_sql("SELECT * FROM player_games", conn)
    games_by_season = {int(y): pair_games(t, int(y)) for y, t in tg.groupby("season")}
    players_by_season = {int(y): player_rows_by_game(p) for y, p in pg_all.groupby("season")}
    rows, _ = build_feature_rows(games_by_season, players_by_season)
    added = set(added_ids)
    keep = [r for r in rows if r["game_id"] in added]
    attach_odds(keep, season, stored=load_stored_odds(db_path))
    df = pd.DataFrame(keep)
    for c in ("espn_event_id", "home_spread", "total", "home_ml", "away_ml", "odds_provider"):
        if c not in df.columns:
            df[c] = None
    rcols = [r[1] for r in conn.execute("PRAGMA table_info(real_games)")]
    df.reindex(columns=rcols).to_sql("real_games", conn, if_exists="append", index=False)
    conn.commit()
    conn.close()
    if verbose:
        print(f"NBA catch-up: added {len(added_ids)} games from ESPN ({len(new_player)} player lines).")
    return len(added_ids)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", required=True, help="comma-separated start years, e.g. 2023,2024,2025,2026")
    ap.add_argument("--db", default="nba_real.db")
    ap.add_argument("--odds-from", type=int, default=2023, help="first season to fetch ESPN odds for (0 = skip)")
    args = ap.parse_args()
    build_dataset([int(s) for s in args.seasons.split(",")], args.db, odds_from_year=args.odds_from or None)
