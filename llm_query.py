"""
llm_query.py

Optional LLM-based query parser for the picks chat -- turns a free-text question into a
structured request, so the chat can handle much broader phrasing/questions than the
hand-written regex parser (parse_pick_query in app.py) ever could, especially now that
there are two sports and many stat/position combinations.

Deliberately opt-in and side-effect-free on failure: if ANTHROPIC_API_KEY isn't set, or the
call fails for any reason, `parse_query_with_llm` returns None and the caller (app.py's
api_ask) falls back to the regex parser -- the chat never breaks because of this, it just
loses the "broader questions" ability.

The model's output is NEVER trusted blindly -- every field is validated against a known
set of values server-side before being used for anything (a stat_type or position the model
invents that we don't recognize is dropped, not passed through).
"""
import datetime
import json
import os

import requests

API_URL = "https://api.anthropic.com/v1/messages"
MODEL = "claude-haiku-4-5-20251001"  # cheapest current model -- this is a small classification task

MLB_STAT_TYPES = ["hits", "home_runs", "strikeouts", "walks", "rbi", "total_bases", "pitcher_strikeouts"]
NFL_STAT_TYPES = ["passing_yards", "passing_tds", "passing_interceptions",
                  "rushing_yards", "rushing_tds", "receiving_yards", "receiving_tds", "receptions"]
NBA_STAT_TYPES = ["points", "rebounds", "assists", "threes", "steals", "blocks", "pra", "pr", "pa", "ra"]

SYSTEM_PROMPT = f"""You turn a sports betting/picks question into JSON describing what to look up. \
Output ONLY a single JSON object, no other text, matching this exact shape:

{{
  "sport": "mlb" or "nfl" or "nba" or "ncaab" (men's college basketball -- team picks only, there are no college props),
  "mode": "prop" (asking about a specific player's stat) or "favorite" (asking for best team picks) or "upset" (asking for underdogs) or "value" (NBA and college basketball only: where the model disagrees most with the sportsbook moneyline),
  "count": integer 1-10, how many results were asked for (default 3 if not stated),
  "date": "today", "tomorrow", "yesterday", an explicit "YYYY-MM-DD", or null if not stated. For NFL, "this week" / no day named means null (the whole week's slate),
  "stat_type": for prop mode only, one of {MLB_STAT_TYPES} for MLB or {NFL_STAT_TYPES} for NFL or {NBA_STAT_TYPES} for NBA (pra = points+rebounds+assists, pr = points+rebounds, pa = points+assists, ra = rebounds+assists, threes = 3-pointers made) -- pick the closest match, or null. For NFL, a GENERAL props request that names no specific stat ("best nfl props this week") is mode "prop" with stat_type null,
  "threshold": for prop mode only, the number asked about (e.g. "250+ yards" -> 250, "a home run" -> 1, "25 points" -> 25), default 1; null for an NBA question that names no number,
  "player_name": for prop mode only, the player's name if one specific player was named, else null
}}

Examples:
"3 best picks for today" -> {{"sport":"mlb","mode":"favorite","count":3,"date":"today","stat_type":null,"threshold":1,"player_name":null}}
"will mahomes throw for 250 yards this week" -> {{"sport":"nfl","mode":"prop","count":1,"date":null,"stat_type":"passing_yards","threshold":250,"player_name":"Mahomes"}}
"best wr matchups for receiving yards" -> {{"sport":"nfl","mode":"prop","count":3,"date":null,"stat_type":"receiving_yards","threshold":1,"player_name":null}}
"chance judge hits a home run today" -> {{"sport":"mlb","mode":"prop","count":1,"date":"today","stat_type":"home_runs","threshold":1,"player_name":"Judge"}}

"best nfl props this week" -> {{"sport":"nfl","mode":"prop","count":5,"date":null,"stat_type":null,"threshold":1,"player_name":null}}
"3 best nfl picks this week" -> {{"sport":"nfl","mode":"favorite","count":3,"date":null,"stat_type":null,"threshold":1,"player_name":null}}
"will jokic get 12 rebounds tonight" -> {{"sport":"nba","mode":"prop","count":1,"date":"today","stat_type":"rebounds","threshold":12,"player_name":"Jokic"}}
"best nba props tonight" -> {{"sport":"nba","mode":"prop","count":5,"date":"today","stat_type":null,"threshold":null,"player_name":null}}
"best college basketball picks tonight" -> {{"sport":"ncaab","mode":"favorite","count":5,"date":"today","stat_type":null,"threshold":null,"player_name":null}}
"where is the model different from vegas tonight" -> {{"sport":"nba","mode":"value","count":3,"date":"today","stat_type":null,"threshold":null,"player_name":null}}

If the question doesn't name a sport, assume the sport named in the note appended to it (the section of the site the user is viewing).
If the question doesn't clearly fit, make your best guess rather than refusing."""


def _validate(parsed):
    if not isinstance(parsed, dict):
        return None
    sport = parsed.get("sport")
    if sport not in ("mlb", "nfl", "nba", "ncaab"):
        return None
    mode = parsed.get("mode")
    if mode not in ("prop", "favorite", "upset", "value"):
        mode = "favorite"
    if mode == "value" and sport not in ("nba", "ncaab"):
        mode = "favorite"

    try:
        count = max(1, min(10, int(parsed.get("count") or 3)))
    except (TypeError, ValueError):
        count = 3
    try:
        raw_t = parsed.get("threshold")
        if sport in ("nba", "ncaab"):
            threshold = None if raw_t in (None, "") else max(0.5, min(999.0, float(raw_t)))   # keep decimals / "no number named"
        else:
            threshold = max(1, min(999, int(raw_t or 1)))
    except (TypeError, ValueError):
        threshold = None if sport in ("nba", "ncaab") else 1

    valid_stats = {"mlb": MLB_STAT_TYPES, "nfl": NFL_STAT_TYPES, "nba": NBA_STAT_TYPES, "ncaab": []}[sport]
    stat_type = parsed.get("stat_type")
    if stat_type not in valid_stats:
        stat_type = None
    if mode == "prop" and stat_type is None and sport == "mlb":
        return None  # MLB can't do anything useful with a prop request and no recognized stat
    # (NFL can: a general "best props this week" request is answered from the sportsbook board)

    date_raw = parsed.get("date")
    date = date_raw if isinstance(date_raw, str) and date_raw else None

    player_name = parsed.get("player_name")
    player_name = player_name.strip() if isinstance(player_name, str) and player_name.strip() else None

    return {"sport": sport, "mode": mode, "count": count, "date": date, "date_raw": date,
            "stat_type": stat_type, "threshold": threshold, "player_name": player_name}


def parse_query_with_llm(query, today, sport_hint=None):
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        r = requests.post(
            API_URL,
            headers={"x-api-key": api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={
                "model": MODEL, "max_tokens": 300, "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": query + (
                    f"\n\n(Note: the user is currently viewing the {sport_hint.upper()} section of the site.)"
                    if sport_hint in ("mlb", "nfl", "nba", "ncaab") else "")}],
            },
            timeout=12,
        )
        r.raise_for_status()
        text = r.json()["content"][0]["text"].strip()
        # Models sometimes wrap JSON in a code fence despite instructions -- strip it.
        if text.startswith("```"):
            text = text.strip("`").split("\n", 1)[-1]
        parsed = json.loads(text)
    except Exception as e:
        detail = ""
        resp = getattr(e, "response", None)
        if resp is not None:
            # Anthropic's error body says exactly what was wrong (bad model name, malformed
            # key, over quota, etc.) and never echoes the key itself, so it's safe to log.
            detail = f" | response body: {resp.text[:500]}"
        print(f"LLM query parse failed (falling back to the regex parser): {type(e).__name__}: {e}{detail}")
        return None

    result = _validate(parsed)
    if result is None:
        return None

    # Resolve the date keyword to an actual date the same way parse_pick_query does.
    d = result["date"]
    if d == "today" or d is None:
        target = today
    elif d == "tomorrow":
        target = today + datetime.timedelta(days=1)
    elif d == "yesterday":
        target = today - datetime.timedelta(days=1)
    else:
        try:
            target = datetime.date.fromisoformat(d)
        except ValueError:
            target = today
    result["date"] = target.isoformat()
    return result
