"""
ncaab_live_scores.py

Live scores, the upcoming schedule with current betting lines, and the AP Top 25 for men's college basketball -- from ESPN's
public scoreboard / core-odds / rankings endpoints (verified live). Same approach as nba_live_scores.py, with two
college-specific wrinkles: a single day can have 150+ games (so most come with no betting line at all), and many have
neutral-site and conference flags that matter to the model.

Everything is in memory and ephemeral, like the other live feeds.
"""
import datetime
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import requests

from ingest_ncaab_stats import ESPN_CORE, ESPN_SITE, _american

POLL_SECONDS_LIVE = 20
POLL_SECONDS_IDLE = 180
RANKINGS_TTL = 3600

_lock = threading.Lock()
_games_cache = []
_rank_cache = {"at": 0, "ranks": []}
_headers = {"User-Agent": "Mozilla/5.0 (GametimePicks)"}
_PARAMS = {"groups": 50, "limit": 400}


def _get(url, **params):
    r = requests.get(url, params=params or None, headers=_headers, timeout=20)
    r.raise_for_status()
    return r.json()


def eastern_today():
    return datetime.datetime.now(ZoneInfo("America/New_York")).date()


def game_snapshot(event):
    comp = event["competitions"][0]
    status = comp["status"]
    sides = {c["homeAway"]: c for c in comp["competitors"]}
    if "home" not in sides or "away" not in sides:
        return None
    home, away = sides["home"], sides["away"]
    odds = None
    if comp.get("odds"):
        o = comp["odds"][0]
        odds = {"provider": (o.get("provider") or {}).get("name"), "details": o.get("details"),
                "over_under": o.get("overUnder"), "spread": o.get("spread")}

    def rank(c):
        r = (c.get("curatedRank") or {}).get("current")
        return r if isinstance(r, int) and 1 <= r <= 25 else None

    def record(c):
        return next((r["summary"] for r in c.get("records", []) if r.get("type") == "total"), None)

    return {
        "event_id": str(event["id"]), "date": event["date"],
        "home_id": str(home["team"]["id"]), "away_id": str(away["team"]["id"]),
        "home_abbr": home["team"].get("abbreviation"), "away_abbr": away["team"].get("abbreviation"),
        "home_name": home["team"]["displayName"], "away_name": away["team"]["displayName"],
        "home_short": home["team"].get("shortDisplayName"), "away_short": away["team"].get("shortDisplayName"),
        "home_logo": home["team"].get("logo"), "away_logo": away["team"].get("logo"),
        "home_color": "#" + (home["team"].get("color") or "64748b"), "away_color": "#" + (away["team"].get("color") or "64748b"),
        "home_record": record(home), "away_record": record(away), "home_rank": rank(home), "away_rank": rank(away),
        "home_score": int(home.get("score") or 0), "away_score": int(away.get("score") or 0),
        "state": status["type"]["state"], "detail": status["type"]["shortDetail"],
        "period": status.get("period"), "clock": status.get("displayClock"),
        "neutral": bool(comp.get("neutralSite")), "conf_game": bool(comp.get("conferenceCompetition")),
        "odds": odds,
    }


def _poll_once():
    games = [g for g in (game_snapshot(e) for e in _get(ESPN_SITE + "/scoreboard", **_PARAMS).get("events", [])) if g]
    with _lock:
        _games_cache[:] = games
    return any(g["state"] == "in" for g in games)


def poll_loop():
    while True:
        try:
            any_live = _poll_once()
        except Exception as e:
            print(f"NCAAB live-score poll failed (will retry): {e}")
            any_live = False
        time.sleep(POLL_SECONDS_LIVE if any_live else POLL_SECONDS_IDLE)


def start_live_score_polling():
    threading.Thread(target=poll_loop, daemon=True).start()


def get_games():
    with _lock:
        return list(_games_cache)


def fetch_moneylines(event_id):
    try:
        it = (_get(f"{ESPN_CORE}/events/{event_id}/competitions/{event_id}/odds").get("items") or [None])[0]
        if not it:
            return None, None
        return _american((it.get("homeTeamOdds") or {}).get("moneyLine")), _american((it.get("awayTeamOdds") or {}).get("moneyLine"))
    except Exception:
        return None, None


def fetch_schedule(days_ahead=6):
    """Every D1 game from today through days_ahead, as snapshots, plus moneylines for the games that have a line at all."""
    today = eastern_today()
    dates = [(today + datetime.timedelta(days=i)).strftime("%Y%m%d") for i in range(days_ahead + 1)]

    def one(d):
        try:
            return [g for g in (game_snapshot(e) for e in _get(ESPN_SITE + "/scoreboard", dates=d, **_PARAMS).get("events", [])) if g]
        except Exception as ex:
            print(f"NCAAB schedule fetch failed for {d}: {ex}")
            return []

    with ThreadPoolExecutor(6) as ex:
        games = [g for day in ex.map(one, dates) for g in day]
    lined = [g for g in games if g["state"] == "pre" and g.get("odds")]
    with ThreadPoolExecutor(8) as ex:
        for g, (mh, ma) in zip(lined, ex.map(lambda g: fetch_moneylines(g["event_id"]), lined)):
            g["home_ml"], g["away_ml"] = mh, ma
    return games


def fetch_rankings():
    """AP Top 25: [{'rank','team_id','name','abbr','logo','record','trend','points'}] (cached for an hour)."""
    with _lock:
        if time.time() - _rank_cache["at"] < RANKINGS_TTL and _rank_cache["ranks"]:
            return list(_rank_cache["ranks"])
    try:
        j = _get(ESPN_SITE + "/rankings")
        ap = next(r for r in j.get("rankings", []) if "AP" in r.get("name", ""))
        out = []
        for e in ap["ranks"]:
            t = e["team"]
            out.append({"rank": e["current"], "previous": e.get("previous"), "team_id": str(t["id"]), "name": t.get("location") or t.get("nickname"),
                        "abbr": t.get("abbreviation"), "logo": (t.get("logos") or [{}])[0].get("href"), "record": e.get("recordSummary"),
                        "trend": e.get("trend"), "points": e.get("points")})
        with _lock:
            _rank_cache.update(at=time.time(), ranks=out)
        return out
    except Exception as e:
        print(f"NCAAB rankings fetch failed: {e}")
        with _lock:
            return list(_rank_cache["ranks"])
