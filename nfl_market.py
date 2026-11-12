"""
nfl_market.py

Current NFL betting lines -- spread, total and both moneylines -- from ESPN's public scoreboard + core
odds endpoints (DraftKings by default). Same sources the NBA side uses; verified live: the scoreboard
carries each game's spread text and total, and the core odds endpoint adds the moneylines (all 14 games
of the current week had all of them).

Only the games ESPN currently lists (the current week) have lines. Later weeks show no market numbers
rather than a guess. Lines move, so a background loop refreshes them every few minutes WITHOUT retraining
anything; nfl_site re-attaches them to the existing predictions.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
CORE = "https://sports.core.api.espn.com/v2/sports/football/leagues/nfl"
REFRESH_SECONDS = 900
HEADERS = {"User-Agent": "Mozilla/5.0 (GametimePicks)"}

_lock = threading.Lock()
_lines = {}      # (home_abbr, away_abbr) -> line dict
_updated = None


def american_to_prob(price):
    if price is None:
        return None
    return 100 / (price + 100) if price > 0 else -price / (-price + 100)


def payout(price):
    """Profit on a 1-unit stake if the bet wins."""
    return price / 100 if price > 0 else 100 / -price


def ev_of(prob, price):
    """Expected profit per 1 unit staked at an American price, if the true win chance were `prob`."""
    if prob is None or price is None:
        return None
    return prob * payout(price) - (1 - prob)


def _get(url, **params):
    r = requests.get(url, params=params or None, headers=HEADERS, timeout=15)
    r.raise_for_status()
    return r.json()


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _moneylines(event_id):
    try:
        it = (_get(f"{CORE}/events/{event_id}/competitions/{event_id}/odds").get("items") or [None])[0]
        if not it:
            return None, None
        return (_num((it.get("homeTeamOdds") or {}).get("moneyLine")), _num((it.get("awayTeamOdds") or {}).get("moneyLine")))
    except Exception:
        return None, None


def fetch_lines(name_to_abbr):
    """{(home_abbr, away_abbr): {'spread','total','home_ml','away_ml','provider','event_id'}} for games not yet started."""
    events = _get(SCOREBOARD).get("events", [])
    games = []
    for e in events:
        comp = e["competitions"][0]
        if comp["status"]["type"]["state"] != "pre":
            continue
        home = next(c for c in comp["competitors"] if c["homeAway"] == "home")["team"]["displayName"]
        away = next(c for c in comp["competitors"] if c["homeAway"] == "away")["team"]["displayName"]
        h, a = name_to_abbr.get(home), name_to_abbr.get(away)
        if not h or not a:
            continue                       # can't place the teams: skip rather than guess
        o = (comp.get("odds") or [{}])[0]
        games.append(((h, a), e["id"], o))
    with ThreadPoolExecutor(6) as ex:
        mls = list(ex.map(lambda g: _moneylines(g[1]), games))
    out = {}
    for (key, eid, o), (mh, ma) in zip(games, mls):
        if not o and mh is None:
            continue
        out[key] = {"spread": o.get("details"), "total": o.get("overUnder"), "home_ml": mh, "away_ml": ma,
                    "provider": (o.get("provider") or {}).get("name") or "DraftKings", "event_id": eid}
    return out


def refresh(name_to_abbr):
    global _updated
    lines = fetch_lines(name_to_abbr)
    with _lock:
        _lines.clear()
        _lines.update(lines)
        _updated = time.time()
    return len(lines)


def get_lines():
    with _lock:
        return dict(_lines)


def _loop(name_to_abbr, on_update):
    while True:
        try:
            n = refresh(name_to_abbr)
            print(f"NFL market: lines for {n} upcoming games")
            if on_update:
                on_update()
            time.sleep(REFRESH_SECONDS)
        except Exception as e:
            print(f"NFL market refresh failed (keeping previous lines): {e}")
            time.sleep(60)


def start(name_to_abbr, on_update=None):
    threading.Thread(target=_loop, args=(name_to_abbr, on_update), daemon=True).start()
