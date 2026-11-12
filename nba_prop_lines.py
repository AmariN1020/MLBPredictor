"""
nba_prop_lines.py

Real sportsbook player-prop lines AND prices for NBA games (DraftKings, via ESPN's public core API --
the same source nfl_prop_lines.py uses for the NFL). Verified live before building on it:

  GET .../events/{id}/competitions/{id}/odds/100/propBets
    returns every prop for a game: for each player and stat a pair of entries (the over, then the
    under), each with an American price and the line, plus "Milestones" ladders ("20+ points").

How the over and under are told apart: the entries carry no label, so I checked the order against the
one-sided milestone ladders ("17+ points" is exactly "over 16.5"). Over 4 games / 161 decisive pairs the FIRST
entry matched the over's price every time, so first = over, second = under. (Pairs that don't come in
exactly twos are skipped rather than guessed.)

Only each player's MAIN over/under line per stat is kept -- one comparable line per player per stat; the
milestone ladders are used only for that ordering check.

Unlike the NFL feed, ESPN gives NBA prices too, so the page can show the real over/under odds and the
break-even probability they imply (and the market's de-vigged view) next to our projection.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

import nba_live_scores
from ingest_nba_stats import ESPN_CORE

PROVIDER_ID = "100"  # DraftKings
REFRESH_SECONDS = 1800
RETRY_SECONDS = 60

MAIN_LINE_TYPES = {
    "Total Points": "points",
    "Total Rebounds": "rebounds",
    "Total Assists": "assists",
    "Total 3-Point Field Goals": "threes",
    "Total Points, Rebounds, and Assists": "pra",
    "Total Points and Rebounds": "pr",
    "Total Points and Assists": "pa",
    "Total Assists and Rebounds": "ra",
    "Total Steals": "steals",
    "Total Blocks": "blocks",
}
STAT_LABELS = {"points": "Points", "rebounds": "Rebounds", "assists": "Assists", "threes": "3-pointers made",
               "pra": "Pts + Reb + Ast", "pr": "Pts + Reb", "pa": "Pts + Ast", "ra": "Reb + Ast",
               "steals": "Steals", "blocks": "Blocks"}

_lock = threading.Lock()
_athletes = {}   # athlete id -> {"name":..., "team_espn_id":...}  (names and teams change rarely; cached for the process)
_state = {"updated": None, "lines": [], "games_total": 0, "games_with_props": 0}
_headers = {"User-Agent": "Mozilla/5.0 (GametimePicks)"}


def _get_json(url, params=None):
    r = requests.get(url, params=params, headers=_headers, timeout=20)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()


def _athlete_id(ref):
    return ref.split("/athletes/")[1].split("?")[0].split("/")[0]


def resolve_athlete(aid):
    """{'name','team_espn_id'} for an ESPN athlete id (cached)."""
    if aid in _athletes:
        return _athletes[aid]
    j = _get_json(f"{ESPN_CORE}/athletes/{aid}", {"lang": "en", "region": "us"})
    info = None
    if j:
        team_ref = (j.get("team") or {}).get("$ref", "")
        team_id = team_ref.split("/teams/")[1].split("?")[0] if "/teams/" in team_ref else None
        info = {"name": j.get("fullName") or j.get("displayName"), "team_espn_id": team_id}
    _athletes[aid] = info
    return info


def _num(node):
    try:
        return float(node)
    except (TypeError, ValueError):
        return None


def _price(item):
    """American price of one prop entry: item['odds']['american'] is {'value': '-103', 'open': '-104'}."""
    try:
        return float(str(item["odds"]["american"]["value"]).replace("+", ""))
    except (KeyError, TypeError, ValueError):
        return None


def fetch_game_props(event_id):
    """Main over/under lines for one game: [{'athlete_id','stat_type','line','open_line','over_price','under_price','updated'}]."""
    j = _get_json(f"{ESPN_CORE}/events/{event_id}/competitions/{event_id}/odds/{PROVIDER_ID}/propBets",
                  {"lang": "en", "region": "us", "limit": 1000})
    if not j:
        return []
    groups = {}
    for item in j.get("items", []):
        stat = MAIN_LINE_TYPES.get((item.get("type") or {}).get("name"))
        ref = (item.get("athlete") or {}).get("$ref")
        if not stat or not ref:
            continue
        groups.setdefault((_athlete_id(ref), stat), []).append(item)
    out = []
    for (aid, stat), pair in groups.items():
        if len(pair) != 2:
            continue                       # not a clean over/under pair -- skip rather than guess
        over, under = pair                 # first = over, second = under (verified against milestone ladders)
        line = _num(((over.get("current") or {}).get("target") or {}).get("value"))
        if line is None:
            continue
        out.append({"athlete_id": aid, "stat_type": stat, "line": line,
                    "open_line": _num(((over.get("open") or {}).get("target") or {}).get("value")),
                    "over_price": _price(over), "under_price": _price(under),
                    "updated": over.get("lastUpdated")})
    return out


def refresh():
    games = [g for g in nba_live_scores.fetch_schedule(days_ahead=2, with_moneylines=False) if g["state"] == "pre"]
    if not games:
        with _lock:
            _state.update(updated=time.time(), lines=[], games_total=0, games_with_props=0)
        return 0

    with ThreadPoolExecutor(6) as ex:
        per_game = list(ex.map(lambda g: fetch_game_props(g["event_id"]), games))
    athletes = sorted({l["athlete_id"] for ls in per_game for l in ls})
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(resolve_athlete, [a for a in athletes if a not in _athletes]))

    lines, with_props = [], 0
    for g, ls in zip(games, per_game):
        if ls:
            with_props += 1
        side_by_espn_id = {g["home_espn_id"]: ("home", g["home_team"], g["away_team"]),
                           g["away_espn_id"]: ("away", g["away_team"], g["home_team"])}
        for l in ls:
            info = _athletes.get(l["athlete_id"])
            if not info or info["team_espn_id"] not in side_by_espn_id:
                continue                   # can't place the player on one of the two teams: drop, never guess
            side, team, opp = side_by_espn_id[info["team_espn_id"]]
            lines.append({**l, "player": info["name"], "event_id": g["event_id"], "game_date": g["date"],
                          "team": team, "opponent": opp, "is_home": side == "home",
                          "game": f"{g['away_name']} @ {g['home_name']}", "game_state": g["state"],
                          "label": STAT_LABELS[l["stat_type"]]})
    with _lock:
        _state.update(updated=time.time(), lines=lines, games_total=len(games), games_with_props=with_props)
    return len(lines)


def get_lines():
    with _lock:
        return list(_state["lines"])


def get_status():
    with _lock:
        return {k: _state[k] for k in ("updated", "games_total", "games_with_props")}


def _loop(on_update):
    while True:
        try:
            n = refresh()
            print(f"NBA props: {n} main lines across {get_status()['games_with_props']} games")
            if on_update:
                on_update()
            time.sleep(REFRESH_SECONDS)
        except Exception as e:
            print(f"NBA prop refresh failed (will retry): {e}")
            time.sleep(RETRY_SECONDS)


def start_prop_refresh(on_update=None):
    threading.Thread(target=_loop, args=(on_update,), daemon=True).start()
