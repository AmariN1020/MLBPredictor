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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", required=True, help="comma-separated start years, e.g. 2023,2024,2025,2026")
    ap.add_argument("--db", default="nba_real.db")
    ap.add_argument("--odds-from", type=int, default=2023, help="first season to fetch ESPN odds for (0 = skip)")
    args = ap.parse_args()
    build_dataset([int(s) for s in args.seasons.split(",")], args.db, odds_from_year=args.odds_from or None)
