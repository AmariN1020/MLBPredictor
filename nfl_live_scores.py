"""
nfl_live_scores.py

Live score polling and touchdown detection via ESPN's public scoreboard/summary
endpoints -- same category of source as the MLB Stats API already used elsewhere in
this app (unofficial/undocumented, no auth, free, but widely relied upon by the
sports-app community for exactly this purpose). Verified live before building on it:
checked a real completed game's /summary response and confirmed scoringPlays carries
a stable unique id, an explicit type (abbreviation "TD"/"FG"/...), the exact player
text, and period/clock -- enough to detect "a touchdown was just scored" directly,
not by guessing from a raw score delta.

Two-tier polling to keep request volume down:
  - every _poll_interval() seconds, fetch the ONE lightweight scoreboard (covers
    every game for the week in a single request) and diff each live game's score
    against what was seen last poll.
  - only for a game whose score just changed do we fetch that game's heavier
    /summary endpoint (full scoring-play list) to find out exactly what happened.
The interval adapts: 15s while any game is actually in progress, 5 minutes otherwise
(no point hammering the endpoint on a random Tuesday with nothing live).

Ephemeral, in-memory only (not persisted to a db) -- same spirit as app.py's
/api/live for MLB. Not wired to any notification/texting yet; that's a separate,
later piece (needs an SMS provider). This module only answers "what just happened,"
kept as a rolling event log something else can read from.
"""
import datetime
import threading
import time

import requests

SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard"
SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary"

POLL_SECONDS_LIVE = 15
POLL_SECONDS_IDLE = 300
MAX_EVENTS = 100

_lock = threading.Lock()
_last_scores = {}       # event_id -> (home_score, away_score), across poll cycles
_seen_play_ids = set()  # scoring play ids already emitted -- never re-announce one
_events = []            # rolling list of detected scoring events, newest first
_games_cache = []       # latest scoreboard snapshot, for a live-scores page
_last_error = None


def _get(url, **params):
    r = requests.get(url, params=params, timeout=10)
    r.raise_for_status()
    return r.json()


def _game_snapshot(event):
    comp = event["competitions"][0]
    status = comp["status"]
    home = next(c for c in comp["competitors"] if c["homeAway"] == "home")
    away = next(c for c in comp["competitors"] if c["homeAway"] == "away")
    return {
        "event_id": event["id"],
        "home_team": home["team"]["abbreviation"], "away_team": away["team"]["abbreviation"],
        "home_name": home["team"]["displayName"], "away_name": away["team"]["displayName"],
        "home_score": int(home.get("score") or 0), "away_score": int(away.get("score") or 0),
        "state": status["type"]["state"],  # 'pre' | 'in' | 'post'
        "detail": status["type"]["shortDetail"],
        "period": status.get("period"), "clock": status.get("displayClock"),
    }


def _check_scoring_plays(game):
    try:
        summary = _get(SUMMARY_URL, event=game["event_id"])
    except Exception as e:
        print(f"NFL live: summary fetch failed for {game['event_id']}: {e}")
        return
    for play in summary.get("scoringPlays", []):
        play_id = play.get("id")
        if play_id is None or play_id in _seen_play_ids:
            continue
        _seen_play_ids.add(play_id)
        ptype = play.get("type") or {}
        event = {
            "play_id": play_id, "event_id": game["event_id"],
            "home_team": game["home_team"], "away_team": game["away_team"],
            "home_name": game["home_name"], "away_name": game["away_name"],
            "home_score": game["home_score"], "away_score": game["away_score"],
            "period": (play.get("period") or {}).get("number"),
            "clock": (play.get("clock") or {}).get("displayValue"),
            "play_type": ptype.get("text"), "is_touchdown": ptype.get("abbreviation") == "TD",
            "text": play.get("text"),
            "detected_at": datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        }
        with _lock:
            _events.insert(0, event)
            del _events[MAX_EVENTS:]
        if event["is_touchdown"]:
            print(f"TD DETECTED: {event['text']} ({game['away_team']} @ {game['home_team']}, "
                  f"{event['away_score']}-{event['home_score']})")


def _poll_once():
    global _last_error
    data = _get(SCOREBOARD_URL)
    games = [_game_snapshot(e) for e in data.get("events", [])]
    with _lock:
        _games_cache[:] = games
    _last_error = None

    live_games = [g for g in games if g["state"] == "in"]
    for g in live_games:
        key = g["event_id"]
        prev = _last_scores.get(key)
        cur = (g["home_score"], g["away_score"])
        if prev is not None and cur != prev:
            _check_scoring_plays(g)
        _last_scores[key] = cur
    return any(g["state"] == "in" for g in games)


def poll_loop():
    global _last_error
    while True:
        try:
            any_live = _poll_once()
        except Exception as e:
            _last_error = str(e)
            print(f"NFL live-score poll failed (will retry): {e}")
            any_live = False
        time.sleep(POLL_SECONDS_LIVE if any_live else POLL_SECONDS_IDLE)


def start_live_score_polling():
    threading.Thread(target=poll_loop, daemon=True).start()


def get_games():
    with _lock:
        return list(_games_cache)


def get_recent_events(limit=20, touchdowns_only=False):
    with _lock:
        events = list(_events)
    if touchdowns_only:
        events = [e for e in events if e["is_touchdown"]]
    return events[:limit]
