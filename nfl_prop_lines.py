"""
nfl_prop_lines.py

Real sportsbook player-prop lines (DraftKings, via ESPN's public core API -- same unofficial-
but-widely-used family of source as the scoreboard/news feeds already in this app).
Verified live before building on it: GET .../events/{id}/competitions/{id}/odds/100/propBets
returns every prop for a game in one request, each with the player (as an API reference to
resolve into a name), a stat type, the current line and the opening line.

Only each player's MAIN over/under line is kept ("Total Rushing Yards", etc. -- one line per
player per stat). The "milestone" ladders (40+, 50+, 60+...) and touchdown-scorer markets
are skipped: the main line is the one comparable to a single projection.

Known limits, shown on the page too: ESPN gives the LINE only, not the price (-110 etc.), so
nothing here can say a bet has positive expected value; and these are pre-game lines -- a
game's lines are refreshed only while it's still "pre", then kept as-is.

"Each week" is automatic: a background loop re-checks every hour, picks up a game's props
the moment they're posted (games with none yet just contribute nothing), and rolls onto the
next week by itself because it follows ESPN's current scoreboard.
"""
import datetime
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

import nfl_live_scores

CORE = "https://sports.core.api.espn.com/v2/sports/football/leagues/nfl"
PROVIDER_ID = "100"  # DraftKings
REFRESH_SECONDS = 3600
RETRY_SECONDS = 60   # when the scoreboard snapshot isn't loaded yet at boot

MAIN_LINE_TYPES = {
    "Total Passing Yards (incl. overtime)": "passing_yards",
    "Total Rushing Yards (incl. overtime)": "rushing_yards",
    "Total Receiving Yards (incl. overtime)": "receiving_yards",
    "Total Receptions (incl. overtime)": "receptions",
    "Total Passing Touchdowns (incl. overtime)": "passing_tds",
    "Total Passing Interceptions (incl. overtime)": "passing_interceptions",
}

_lock = threading.Lock()
_athlete_names = {}  # athlete $ref -> display name (names never change; cached for the process)
_state = {"updated": None, "lines": [], "games_total": 0, "games_with_props": 0}


def _fetch_game_props(event_id):
    r = requests.get(f"{CORE}/events/{event_id}/competitions/{event_id}/odds/{PROVIDER_ID}/propBets",
                     params={"lang": "en", "region": "us", "limit": 1000}, timeout=20)
    if r.status_code == 404:
        return []  # no props posted for this game yet
    r.raise_for_status()
    out = []
    for item in r.json().get("items", []):
        stat = MAIN_LINE_TYPES.get((item.get("type") or {}).get("name"))
        ref = (item.get("athlete") or {}).get("$ref")
        target = ((item.get("current") or {}).get("target") or {}).get("value")
        if not stat or not ref or target is None:
            continue
        open_target = ((item.get("open") or {}).get("target") or {}).get("value")
        out.append({"athlete_ref": ref, "stat_type": stat, "line": float(target),
                    "open_line": float(open_target) if open_target is not None else None,
                    "last_updated": item.get("lastUpdated")})
    return out


def _resolve_athlete(ref):
    try:
        r = requests.get(ref.replace("http://", "https://"), timeout=15)
        r.raise_for_status()
        name = r.json().get("displayName")
        if name:
            _athlete_names[ref] = name
    except Exception as e:
        print(f"prop lines: couldn't resolve athlete {ref[-40:]} ({e})")


def refresh_props():
    """One full pass over this week's scoreboard. Returns False if the scoreboard snapshot
    isn't available yet (caller retries soon), True otherwise -- even if zero props are posted."""
    games = nfl_live_scores.get_games()
    if not games:
        return False
    pre = [g for g in games if g["state"] == "pre"]

    def one(g):
        try:
            return g, _fetch_game_props(g["event_id"])
        except Exception as e:
            print(f"prop lines: fetch failed for {g['event_id']} ({e})")
            return g, []

    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(one, pre))

    need = {it["athlete_ref"] for _, items in results for it in items} - set(_athlete_names)
    if need:
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(_resolve_athlete, need))

    lines, seen = [], set()
    for g, items in results:
        for it in items:
            name = _athlete_names.get(it["athlete_ref"])
            key = (g["event_id"], name, it["stat_type"])
            if not name or key in seen:
                continue
            seen.add(key)
            lines.append({
                "event_id": g["event_id"], "game": f"{g['away_name']} at {g['home_name']}",
                "kickoff": g.get("detail"), "game_state": g["state"], "player": name,
                "stat_type": it["stat_type"], "line": it["line"], "open_line": it["open_line"],
                "last_updated": it["last_updated"],
            })

    # Games that already started/finished keep whatever lines they had (no point re-fetching
    # a pulled market) -- but only while ESPN still lists them as part of this week.
    current_ids = {g["event_id"] for g in games}
    pre_ids = {g["event_id"] for g in pre}
    with _lock:
        kept = [l for l in _state["lines"] if l["event_id"] in current_ids and l["event_id"] not in pre_ids]
        all_lines = lines + kept
        _state.update(lines=all_lines, games_total=len(games),
                      games_with_props=len({l["event_id"] for l in all_lines}),
                      updated=datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z")
    print(f"prop lines: {len(all_lines)} lines across {_state['games_with_props']}/{len(games)} games")
    return True


def refresh_loop(on_update=None):
    while True:
        delay = REFRESH_SECONDS
        try:
            if refresh_props():
                if on_update:
                    on_update()
            else:
                delay = RETRY_SECONDS
        except Exception as e:
            print(f"prop lines refresh failed (will retry): {e}")
            delay = RETRY_SECONDS * 5
        time.sleep(delay)


def start_prop_refresh(on_update=None):
    threading.Thread(target=refresh_loop, args=(on_update,), daemon=True).start()


def get_lines():
    with _lock:
        return list(_state["lines"])


def get_status():
    with _lock:
        return {"updated": _state["updated"], "games_total": _state["games_total"],
                "games_with_props": _state["games_with_props"]}
