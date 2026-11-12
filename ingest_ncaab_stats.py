"""
ingest_ncaab_stats.py

Builds ncaab_real.db: every Division I men's college basketball game since 2018-19 with PRE-GAME features, the real
result, and -- where ESPN still has them -- the real closing spread / total / moneylines.

Source: ESPN's public site + core APIs only (verified live: the scoreboard lists every D1 game for a date with scores,
neutral-site and conference flags and the AP rank at game time; the core odds endpoint keeps closing lines for finished
games back to 2019). No box scores are used -- that would be one call per game (~6,000 a season) -- so the model is
score-based: Elo, opponent-adjusted margin, recent form, rest, rank, neutral site and conference play.

Design (same rule as the NBA side): every raw result is stored once in `results`; a single CbbEngine replays them in date
order, computing each game's features BEFORE folding the result in. Training and live predictions use that same engine, so
a feature can never mean one thing in training and another when serving a prediction. A refresh only fetches the last few
days of scoreboards, then replays.

Seasons are named by their start year: 2026 means the 2026-27 season.

Usage:
    python3 ingest_ncaab_stats.py --db ncaab_real.db                  # full build (all seasons) or incremental refresh
    python3 ingest_ncaab_stats.py --db ncaab_real.db --odds-from 2024  # first season to fetch closing lines for
"""
import argparse
import datetime
import sqlite3
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

ESPN_SITE = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"
ESPN_V2 = "https://site.api.espn.com/apis/v2/sports/basketball/mens-college-basketball"
ESPN_CORE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/mens-college-basketball"
HEADERS = {"User-Agent": "Mozilla/5.0 (GametimePicks)"}
FIRST_SEASON = 2018

ELO_START, ELO_K, ELO_HOME_ADV, ELO_CARRY = 1500.0, 32.0, 100.0, 0.65   # carry is low: rosters turn over heavily
PRIOR_GAMES = 8        # how many games' worth of weight last season's margin gets early in a season
FORM_GAMES = 5

_local = threading.local()


def _session():
    s = getattr(_local, "s", None)
    if s is None:
        s = _local.s = requests.Session()
        s.headers.update(HEADERS)
    return s


def _get(url, params=None, tries=3, timeout=30):
    for attempt in range(tries):
        try:
            r = _session().get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(1.0 * (attempt + 1))
    return None


def season_of(d):
    return d.year if d.month >= 8 else d.year - 1


def season_label(year):
    return f"{year}-{str(year + 1)[-2:]}"


# ----------------------------------------------------------------------------------------------
# teams + conferences
# ----------------------------------------------------------------------------------------------
def fetch_teams():
    """DataFrame of every D1 team: id, name, short name, abbreviation, color, logo, conference."""
    j = _get(ESPN_SITE + "/teams", {"limit": 500, "groups": 50})
    rows = {}
    for t in j["sports"][0]["leagues"][0]["teams"]:
        t = t["team"]
        rows[str(t["id"])] = {"team_id": str(t["id"]), "name": t["displayName"], "short": t.get("shortDisplayName") or t["displayName"],
                              "abbr": t.get("abbreviation") or "", "color": "#" + (t.get("color") or "64748b"),
                              "logo": (t.get("logos") or [{}])[0].get("href"), "conference": None}
    s = _get(ESPN_V2 + "/standings", {"group": 50, "level": 3}) or {}
    for conf in s.get("children", []):
        for e in conf.get("standings", {}).get("entries", []):
            tid = str(e["team"]["id"])
            if tid in rows:
                rows[tid]["conference"] = conf["name"].replace(" Conference", "")
    return pd.DataFrame(list(rows.values()))


# ----------------------------------------------------------------------------------------------
# results
# ----------------------------------------------------------------------------------------------
def parse_event(e):
    comp = e["competitions"][0]
    sides = {c["homeAway"]: c for c in comp["competitors"]}
    if "home" not in sides or "away" not in sides:
        return None

    def rank(c):
        r = (c.get("curatedRank") or {}).get("current")
        return r if isinstance(r, int) and 1 <= r <= 25 else None

    return {
        "game_id": str(e["id"]), "start": e["date"], "state": comp["status"]["type"]["state"],
        "home_id": str(sides["home"]["team"]["id"]), "away_id": str(sides["away"]["team"]["id"]),
        "home_score": sides["home"].get("score"), "away_score": sides["away"].get("score"),
        "neutral": int(bool(comp.get("neutralSite"))), "conf_game": int(bool(comp.get("conferenceCompetition"))),
        "h_rank": rank(sides["home"]), "a_rank": rank(sides["away"]),
        "name": e.get("shortName"),
    }


def fetch_day(d):
    """Parsed events for one date (YYYY-MM-DD), all D1 games ESPN lists."""
    j = _get(ESPN_SITE + "/scoreboard", {"groups": 50, "limit": 400, "dates": d.replace("-", "")})
    out = []
    for e in (j or {}).get("events", []):
        p = parse_event(e)
        if p:
            p["game_date"] = d
            out.append(p)
    return out


def date_range(a, b):
    d = a
    while d <= b:
        yield d
        d += datetime.timedelta(days=1)


def season_dates(year, today=None):
    today = today or datetime.date.today()
    return [d.isoformat() for d in date_range(datetime.date(year, 11, 1), min(datetime.date(year + 1, 4, 12), today))]


def fetch_results(dates, team_ids, workers=8):
    """Finished D1-vs-D1 games with real scores on the given dates."""
    with ThreadPoolExecutor(workers) as ex:
        days = list(ex.map(fetch_day, dates))
    rows = []
    for day in days:
        for g in day:
            if g["state"] != "post" or g["home_id"] not in team_ids or g["away_id"] not in team_ids:
                continue
            try:
                hs, as_ = int(g["home_score"]), int(g["away_score"])
            except (TypeError, ValueError):
                continue
            if hs == as_:
                continue
            rows.append({**g, "home_score": hs, "away_score": as_, "season": season_of(datetime.date.fromisoformat(g["game_date"]))})
    return rows


# ----------------------------------------------------------------------------------------------
# the point-in-time engine (scores only)
# ----------------------------------------------------------------------------------------------
class _T:
    __slots__ = ("elo", "gp", "wins", "margin_sum", "opp_elo_sum", "form", "dates", "last_date", "prior_margin")

    def __init__(self):
        self.elo = ELO_START
        self.prior_margin = 0.0
        self.reset_season()

    def reset_season(self):
        self.gp = 0
        self.wins = 0
        self.margin_sum = 0.0
        self.opp_elo_sum = 0.0
        self.form = deque(maxlen=FORM_GAMES)
        self.dates = deque(maxlen=10)
        self.last_date = None


def _margin(t):
    """Season-to-date average margin, shrunk toward last season's final margin (itself shrunk) early on."""
    return (t.margin_sum + PRIOR_GAMES * t.prior_margin) / (t.gp + PRIOR_GAMES)


class CbbEngine:
    def __init__(self):
        self.teams = defaultdict(_T)
        self.season = None

    def start_season(self, year):
        for t in self.teams.values():
            if t.gp:
                t.prior_margin = 0.5 * _margin(t)        # last year's team is only half of this year's
            t.elo = ELO_START + ELO_CARRY * (t.elo - ELO_START)
            t.reset_season()
        self.season = year

    def side(self, team_id, date, rank, extra_dates=()):
        """extra_dates: scheduled game dates the engine hasn't folded in yet (for upcoming games, so a game four days out
        isn't treated as if the team had been resting since its last COMPLETED game)."""
        t = self.teams[team_id]
        last = t.last_date
        extra = [d for d in extra_dates if (last is None or d > last) and d < date]
        if extra:
            last = max(extra)
        rest = 7 if last is None else min(7, max(0, (date - last).days - 1))
        m = _margin(t)
        n = len(t.form)
        form = ((sum(t.form) + 3 * m) / (n + 3)) if n else m
        return {"elo": t.elo, "gp": t.gp, "margin": m, "form": form, "rest": rest,
                "win_pct": (t.wins + 2) / (t.gp + 4),                              # shrunk toward .500
                "sos": (t.opp_elo_sum / t.gp - ELO_START) if t.gp else 0.0,
                "rank": (26 - rank) if (rank is not None and rank == rank and rank > 0) else 0, "dens": sum(1 for d in list(t.dates) + extra if 0 < (date - d).days <= 6)}

    def features_for(self, home_id, away_id, date, neutral, conf_game, h_rank=None, a_rank=None, home_extra=(), away_extra=()):
        h, a = self.side(home_id, date, h_rank, home_extra), self.side(away_id, date, a_rank, away_extra)
        row = {"h_" + k: v for k, v in h.items()}
        row.update({"a_" + k: v for k, v in a.items()})
        for k in ("elo", "margin", "form", "rest", "win_pct", "sos", "rank", "dens"):
            row[k + "_diff"] = h[k] - a[k]
        row["neutral"] = float(neutral)
        row["conf_game"] = float(conf_game)
        row["min_gp"] = min(h["gp"], a["gp"])
        return row

    def update(self, home_id, away_id, date, hs, as_, neutral):
        h, a = self.teams[home_id], self.teams[away_id]
        mov = hs - as_
        diff = h.elo + (0 if neutral else ELO_HOME_ADV) - a.elo
        exp_h = 1 / (1 + 10 ** (-diff / 400))
        win_h = 1.0 if mov > 0 else 0.0
        winner_diff = diff if mov > 0 else -diff
        mult = ((abs(mov) + 3) ** 0.8) / (7.5 + 0.006 * winner_diff)
        shift = ELO_K * mult * (win_h - exp_h)
        h_elo_before, a_elo_before = h.elo, a.elo
        h.elo += shift
        a.elo -= shift
        for me, opp_elo, m, won in ((h, a_elo_before, mov, mov > 0), (a, h_elo_before, -mov, mov < 0)):
            me.gp += 1
            me.wins += 1 if won else 0
            me.margin_sum += max(-25, min(25, m))                  # a 40-point blowout says little more than a 25-point one
            me.opp_elo_sum += opp_elo
            me.form.append(max(-25, min(25, m)))
            me.dates.append(date)
            me.last_date = date


def build_feature_rows(results):
    """Replay every stored result in date order. results: list of dicts (see fetch_results)."""
    eng = CbbEngine()
    rows = []
    for year in sorted({r["season"] for r in results}):
        eng.start_season(year)
        for r in sorted((x for x in results if x["season"] == year), key=lambda x: (x["game_date"], x["game_id"])):
            date = datetime.date.fromisoformat(r["game_date"])
            feats = eng.features_for(r["home_id"], r["away_id"], date, r["neutral"], r["conf_game"], r["h_rank"], r["a_rank"])
            rows.append({"game_id": r["game_id"], "season": int(year), "game_date": r["game_date"], "home_id": r["home_id"],
                         "away_id": r["away_id"], "home_score": r["home_score"], "away_score": r["away_score"],
                         "home_won": int(r["home_score"] > r["away_score"]), "neutral": r["neutral"], "conf_game": r["conf_game"],
                         "h_rank_raw": r["h_rank"], "a_rank_raw": r["a_rank"], **{k: v for k, v in feats.items() if k not in ("neutral", "conf_game")},
                         "neutral_f": feats["neutral"], "conf_game_f": feats["conf_game"]})
            eng.update(r["home_id"], r["away_id"], date, r["home_score"], r["away_score"], r["neutral"])
    return rows, eng


# ----------------------------------------------------------------------------------------------
# closing lines
# ----------------------------------------------------------------------------------------------
def _american(node):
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
    ch, ca = home.get("close") or {}, away.get("close") or {}
    ml_h = _american(ch.get("moneyLine")) if ch.get("moneyLine") is not None else home.get("moneyLine")
    ml_a = _american(ca.get("moneyLine")) if ca.get("moneyLine") is not None else away.get("moneyLine")
    spread = it.get("spread")
    if spread is None or (ml_h is None and ml_a is None):
        return None
    home_spread = -abs(float(spread)) if home.get("favorite") else (abs(float(spread)) if away.get("favorite") else 0.0)
    total = it.get("overUnder")
    close_total = ((it.get("close") or {}).get("total") or {}).get("american")
    try:
        total = float(close_total) if close_total is not None else (float(total) if total is not None else None)
    except (TypeError, ValueError):
        pass
    return {"home_spread": home_spread, "total": total, "home_ml": ml_h, "away_ml": ml_a,
            "odds_provider": (it.get("provider") or {}).get("name")}


def load_stored_odds(db_path):
    try:
        conn = sqlite3.connect(db_path)
        df = pd.read_sql("SELECT game_id, home_spread, total, home_ml, away_ml, odds_provider, odds_checked FROM real_games "
                         "WHERE odds_checked = 1", conn)
        conn.close()
    except Exception:
        return {}
    return {r["game_id"]: {k: (None if pd.isna(v) else v) for k, v in r.items() if k != "game_id"} for r in df.to_dict("records")}


def attach_odds(rows, odds_from_year, stored, workers=8):
    """Closing lines for finished games from odds_from_year on. A game ESPN has no line for is remembered
    (odds_checked=1, no numbers) so a refresh doesn't ask for it again."""
    todo = []
    for r in rows:
        r.setdefault("odds_checked", 0)
        if r["game_id"] in stored:
            r.update(stored[r["game_id"]])           # ALWAYS keep lines we already have, whatever season they are from --
            continue                                  # real_games is rewritten whole on every refresh, so dropping them would erase them
        if r["season"] >= odds_from_year:             # odds_from_year only limits what we go and FETCH
            todo.append(r)
    print(f"  odds: {len(rows) - len(todo)} games already handled; fetching lines for {len(todo)} new games...")
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for r, o in zip(todo, ex.map(lambda r: fetch_event_odds(r["game_id"]), todo)):
            r["odds_checked"] = 1
            if o:
                r.update(o)
                done += 1
    print(f"  odds: {done} of {len(todo)} had a usable line")


# ----------------------------------------------------------------------------------------------
# build
# ----------------------------------------------------------------------------------------------
def build_dataset(db_path, odds_from_year=2024, full=False):
    teams = fetch_teams()
    team_ids = set(teams["team_id"])
    conn = sqlite3.connect(db_path)
    have = conn.execute("SELECT name FROM sqlite_master WHERE name='results'").fetchone()
    if have and not full:
        stored = pd.read_sql("SELECT * FROM results", conn)
        last = stored["game_date"].max()
        start = datetime.date.fromisoformat(last) - datetime.timedelta(days=4)       # re-read recent days (late finals, corrections)
        dates = [d.isoformat() for d in date_range(start, datetime.date.today())]
        print(f"Incremental: fetching scoreboards {dates[0]} .. {dates[-1]}")
        fresh = fetch_results(dates, team_ids)
        keep = stored[~stored["game_id"].isin({g["game_id"] for g in fresh})].to_dict("records")
        for r in keep:
            for k in ("h_rank", "a_rank"):
                r[k] = None if pd.isna(r[k]) else int(r[k])
            r["neutral"], r["conf_game"] = int(r["neutral"]), int(r["conf_game"])
        results = keep + fresh
    else:
        dates = []
        for y in range(FIRST_SEASON, season_of(datetime.date.today()) + 1):
            dates += season_dates(y)
        print(f"Full build: fetching {len(dates)} scoreboard days for {FIRST_SEASON}-{season_label(season_of(datetime.date.today()))}...")
        results = fetch_results(dates, team_ids)
    print(f"  {len(results)} finished D1 games")
    rows, _ = build_feature_rows(results)
    stored_odds = load_stored_odds(db_path) if have else {}
    attach_odds(rows, odds_from_year, stored_odds)
    df = pd.DataFrame(rows)
    for c in ("home_spread", "total", "home_ml", "away_ml", "odds_provider"):
        if c not in df.columns:
            df[c] = None
    pd.DataFrame(results).to_sql("results", conn, if_exists="replace", index=False)
    df.to_sql("real_games", conn, if_exists="replace", index=False)
    teams.to_sql("teams", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()
    print(f"Saved {len(df)} games and {len(teams)} teams to {db_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="ncaab_real.db")
    ap.add_argument("--odds-from", type=int, default=2024, help="first season to fetch closing lines for (0 = skip)")
    ap.add_argument("--full", action="store_true", help="refetch every scoreboard instead of just the recent days")
    a = ap.parse_args()
    build_dataset(a.db, odds_from_year=a.odds_from or 9999, full=a.full)
