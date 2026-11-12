"""
nba_live_scores.py

Live scores, the upcoming schedule, and current betting lines for the NBA -- all from ESPN's
public scoreboard / core-odds endpoints (verified live: the scoreboard carries each game's state,
score, period and clock, plus DraftKings' spread and total; the core odds endpoint adds the
moneylines). Same family of source the NFL side of this site already uses.

Two jobs:
  * a light poller that keeps today's scoreboard fresh (fast while a game is on, slow otherwise)
  * fetch_schedule(): the next few days of games with current lines, for the picks page

Everything is in memory and ephemeral, like the NFL/MLB live feeds.
"""
import datetime
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from ingest_nba_stats import ESPN_CORE, ESPN_SITE, ESPN_TO_NBA_ABBR, _american

POLL_SECONDS_LIVE = 10
POLL_SECONDS_IDLE = 120

_lock = threading.Lock()
_games_cache = []
_last_error = None
_headers = {"User-Agent": "Mozilla/5.0 (GametimePicks)"}


def _get(url, **params):
    r = requests.get(url, params=params or None, headers=_headers, timeout=12)
    r.raise_for_status()
    return r.json()


def _abbr(a):
    return ESPN_TO_NBA_ABBR.get(a, a)


def game_snapshot(event):
    comp = event["competitions"][0]
    status = comp["status"]
    home = next(c for c in comp["competitors"] if c["homeAway"] == "home")
    away = next(c for c in comp["competitors"] if c["homeAway"] == "away")
    odds = None
    if comp.get("odds"):
        o = comp["odds"][0]
        odds = {"provider": (o.get("provider") or {}).get("name"), "details": o.get("details"),
                "over_under": o.get("overUnder"), "spread": o.get("spread")}
    return {
        "event_id": event["id"], "date": event["date"],            # UTC ISO start time
        "home_team": _abbr(home["team"]["abbreviation"]), "away_team": _abbr(away["team"]["abbreviation"]),
        "home_espn_id": str(home["team"]["id"]), "away_espn_id": str(away["team"]["id"]),
        "home_name": home["team"]["displayName"], "away_name": away["team"]["displayName"],
        "home_record": next((r["summary"] for r in home.get("records", []) if r.get("type") == "total"), None),
        "away_record": next((r["summary"] for r in away.get("records", []) if r.get("type") == "total"), None),
        "home_score": int(home.get("score") or 0), "away_score": int(away.get("score") or 0),
        "state": status["type"]["state"],                          # 'pre' | 'in' | 'post'
        "detail": status["type"]["shortDetail"], "period": status.get("period"), "clock": status.get("displayClock"),
        "odds": odds,
    }


def _poll_once():
    global _last_error
    games = [game_snapshot(e) for e in _get(ESPN_SITE + "/scoreboard").get("events", [])]
    with _lock:
        _games_cache[:] = games
    _last_error = None
    return any(g["state"] == "in" for g in games)


def poll_loop():
    global _last_error
    while True:
        try:
            any_live = _poll_once()
        except Exception as e:
            _last_error = str(e)
            print(f"NBA live-score poll failed (will retry): {e}")
            any_live = False
        time.sleep(POLL_SECONDS_LIVE if any_live else POLL_SECONDS_IDLE)


def start_live_score_polling():
    threading.Thread(target=poll_loop, daemon=True).start()


def get_games():
    with _lock:
        return list(_games_cache)


def fetch_moneylines(event_id):
    """Current (home, away) moneylines for an event from the book ESPN ranks first, or (None, None)."""
    try:
        j = _get(f"{ESPN_CORE}/events/{event_id}/competitions/{event_id}/odds")
        it = (j.get("items") or [None])[0]
        if not it:
            return None, None
        h, a = it.get("homeTeamOdds") or {}, it.get("awayTeamOdds") or {}
        return _american(h.get("moneyLine")), _american(a.get("moneyLine"))
    except Exception:
        return None, None


def fetch_schedule(days_ahead=6, with_moneylines=True):
    """Games from today through days_ahead, each a game_snapshot plus current moneylines when posted.
    Today's already-finished games are included (state 'post') -- callers filter as they need."""
    today = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=-5))).date()   # Eastern-ish "today"
    dates = [(today + datetime.timedelta(days=i)).strftime("%Y%m%d") for i in range(days_ahead + 1)]

    def one(d):
        try:
            return [game_snapshot(e) for e in _get(ESPN_SITE + "/scoreboard", dates=d).get("events", [])]
        except Exception as ex:
            print(f"NBA schedule fetch failed for {d}: {ex}")
            return []

    with ThreadPoolExecutor(6) as ex:
        games = [g for day in ex.map(one, dates) for g in day]
    if with_moneylines:
        pre = [g for g in games if g["state"] == "pre"]
        with ThreadPoolExecutor(8) as ex:
            for g, (mh, ma) in zip(pre, ex.map(lambda g: fetch_moneylines(g["event_id"]), pre)):
                g["home_ml"], g["away_ml"] = mh, ma
    return games
