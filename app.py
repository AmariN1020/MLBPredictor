"""
app.py

Local web front-end for the model: see today's real games priced automatically,
or ask about any other real scheduled/postponed game, and get a plain-English
explanation of what's driving the number.

Trains once at startup (same model as train_on_real_data.py), fetches live
standings/pitcher ERA once at startup too, and precomputes every prediction up
front -- so every click in the browser is instant, no per-click API calls or
retraining.

Usage:
    python3 app.py --db mlb_real.db
    then open http://127.0.0.1:5000
"""
import argparse
import datetime
import hmac
import requests
import os
import re
import sqlite3
import threading
import time
from math import comb, exp, factorial

import pandas as pd
from flask import Flask, Response, jsonify, render_template_string, request

from ingest_mlb_stats import (fetch_standings, fetch_pitcher_stats, fetch_teams,
                               fetch_live_scoreboard, fetch_team_offense_live, fetch_pitcher_hand,
                               fetch_team_roster, fetch_batter_stats, fetch_batter_game_log,
                               fetch_pitcher_game_log, summarize_last_n_batting, summarize_last_n_pitching,
                               fetch_game_bullpen_ip, compute_point_in_time_bullpen_fatigue,
                               fetch_lineups_for_date, fetch_batter_vs_hand, fetch_league_rates)
from concurrent.futures import ThreadPoolExecutor

from train_on_real_data import evaluate, FEATURE_SETS
from analyze_win_drivers import run_once as run_win_driver_analysis
from team_form_features import compute_live_form_all
from pick_accuracy_tracker import compute_rolling_pick_accuracy
from ingest_mlb_stats import _get as mlb_get, SESSION as mlb_session

app = Flask(__name__)

# Simple HTTP Basic auth on every route (pages and /api/*). Defaults are the credentials
# requested for this site; override with SITE_USER / SITE_PASSWORD env vars when deploying
# so the password doesn't have to live in the source file.
SITE_USER = os.environ.get("SITE_USER", "Amari")
SITE_PASSWORD = os.environ.get("SITE_PASSWORD", "REMOVED")


@app.before_request
def require_login():
    _maybe_start_boot()
    if request.path in ("/healthz", "/status"):
        return None
    auth = request.authorization
    if auth and auth.username is not None and auth.password is not None:
        user_ok = hmac.compare_digest(auth.username.encode(), SITE_USER.encode())
        pass_ok = hmac.compare_digest(auth.password.encode(), SITE_PASSWORD.encode())
        if user_ok and pass_ok:
            return None
    return Response("Login required.", 401, {"WWW-Authenticate": 'Basic realm="MLB Predictor"'})


@app.before_request
def warming_up_guard():
    """Hosted mode binds the port immediately and builds STATE in the background (takes a
    few minutes) -- until then, show a self-refreshing page instead of KeyError-ing."""
    if request.path in ("/healthz", "/status"):
        return None
    if not STATE.get("ready"):
        return Response('<meta http-equiv="refresh" content="15"><body style="font-family:sans-serif;'
                        'padding:40px">Warming up -- loading live MLB data, this takes a few minutes. '
                        'This page refreshes on its own.</body>', 503)


@app.route("/healthz")
def healthz():
    return "ok"


@app.route("/status")
def status():
    rss = None
    try:
        with open("/proc/self/status") as f:
            rss = next(l.split(":")[1].strip() for l in f if l.startswith("VmRSS"))
    except Exception:
        pass
    import sys, traceback as _tb
    stacks = {}
    for tid, frame in sys._current_frames().items():
        stack = _tb.extract_stack(frame)
        stacks[str(tid)] = [f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in stack[-4:]]
    net = {}
    try:
        t0 = time.time()
        r = mlb_session.get("https://statsapi.mlb.com/api/v1/teams?sportId=1", timeout=10)
        net = {"mlb_api_status": r.status_code, "seconds": round(time.time() - t0, 2)}
    except Exception as e:
        net = {"mlb_api_error": f"{type(e).__name__}: {e}"[:200]}
    return jsonify({**BOOT, "net": net, "stacks": stacks, "ready": bool(STATE.get("ready")), "uptime_s": int(time.time() - BOOT["started"]),
                    "memory": rss, "pid": os.getpid(), "threads": threading.active_count()})


BOOT = {"stage": "process started", "error": None, "started": time.time(), "events": []}
BOOT_FN = None            # set by wsgi.py; started lazily on the first request (see _maybe_start_boot)
_BOOT_LOCK = threading.Lock()
_BOOT_STARTED = False


def boot_event(msg):
    BOOT["events"].append(f"{time.strftime('%H:%M:%S')} {msg}")
    BOOT["events"] = BOOT["events"][-25:]


def _maybe_start_boot():
    """Launch the boot thread from a request thread, i.e. only after gunicorn has finished
    importing everything -- starting threads during import was getting lost on Render."""
    global _BOOT_STARTED
    if _BOOT_STARTED or BOOT_FN is None:
        return
    with _BOOT_LOCK:
        if _BOOT_STARTED:
            return
        _BOOT_STARTED = True
        boot_event("launching boot thread")
        threading.Thread(target=BOOT_FN, daemon=True, name="boot").start()
STATE = {}  # populated by init_state(): model, upcoming, standings, era_cache, season, stats, predictions

# Public MLB Stats API team ids -> primary brand color, used for logo tinting and
# card accents. Logos themselves are pulled client-side from mlbstatic.com's public
# team-logo CDN (https://www.mlbstatic.com/team-logos/{team_id}.svg).
TEAM_COLORS = {
    108: "#BA0021", 109: "#A71930", 110: "#DF4601", 111: "#BD3039", 112: "#0E3386",
    113: "#C6011F", 114: "#00385D", 115: "#333366", 116: "#0C2C56", 117: "#EB6E1F",
    118: "#004687", 119: "#005A9C", 120: "#AB0003", 121: "#002D72", 133: "#003831",
    134: "#FDB827", 135: "#2F241D", 136: "#005C5C", 137: "#FD5A1E", 138: "#C41E3A",
    139: "#092C5C", 140: "#C0111F", 141: "#134A8E", 142: "#002B5C", 143: "#E81828",
    144: "#CE1141", 145: "#27251F", 146: "#00A3E0", 147: "#003087", 158: "#12284B",
}


def get_record(team_id):
    rec = STATE["standings"].get(team_id)
    if not rec:
        return None
    return f"{rec['wins']}-{rec['losses']}"


def get_full_record(team_id):
    rec = STATE["standings"].get(team_id)
    if not rec:
        return None
    home = f"{rec['home_wins']}-{rec['home_losses']}" if rec.get("home_wins") is not None else None
    away = f"{rec['away_wins']}-{rec['away_losses']}" if rec.get("away_wins") is not None else None
    return {"overall": f"{rec['wins']}-{rec['losses']}", "home": home, "away": away}


def build_prediction(g):
    """g: a row (dict-like) from the upcoming_games table."""
    standings = STATE["standings"]
    home_st = standings.get(g["home_team_id"], {})
    away_st = standings.get(g["away_team_id"], {})
    home_win_pct, away_win_pct = home_st.get("win_pct"), away_st.get("win_pct")
    home_pyth_pct, away_pyth_pct = home_st.get("pyth_pct"), away_st.get("pyth_pct")

    home_pitcher = STATE["pitcher_cache"].get(g["home_probable_pitcher_id"])
    away_pitcher = STATE["pitcher_cache"].get(g["away_probable_pitcher_id"])
    home_era = home_pitcher["era"] if home_pitcher else None
    away_era = away_pitcher["era"] if away_pitcher else None
    home_fip = home_pitcher["fip"] if home_pitcher else None
    away_fip = away_pitcher["fip"] if away_pitcher else None

    home_off = STATE["team_offense"].get(g["home_team_id"], {})
    away_off = STATE["team_offense"].get(g["away_team_id"], {})
    home_ops, away_ops = home_off.get("ops"), away_off.get("ops")
    away_hand = STATE["pitcher_hand_cache"].get(g["away_probable_pitcher_id"])
    home_hand = STATE["pitcher_hand_cache"].get(g["home_probable_pitcher_id"])
    home_ops_vs_hand = home_off.get(f"ops_vs_{away_hand.lower()}") if away_hand else None
    away_ops_vs_hand = away_off.get(f"ops_vs_{home_hand.lower()}") if home_hand else None

    home_fatigue = STATE["bullpen_fatigue"].get(g["home_team_id"])
    away_fatigue = STATE["bullpen_fatigue"].get(g["away_team_id"])

    home_form = STATE["team_form"].get(g["home_team_id"], {})
    away_form = STATE["team_form"].get(g["away_team_id"], {})
    home_rest, away_rest = home_form.get("rest_days"), away_form.get("rest_days")
    home_streak, away_streak = home_form.get("streak"), away_form.get("streak")
    home_runs_trend, away_runs_trend = home_form.get("runs_trend"), away_form.get("runs_trend")

    base = {
        "game_pk": int(g["game_pk"]),
        "matchup": f"{g['away_name']} @ {g['home_name']}",
        "date": g["official_date"],
        "status": g["status"],
        "home_name": g["home_name"], "away_name": g["away_name"],
        "home_team_id": int(g["home_team_id"]), "away_team_id": int(g["away_team_id"]),
        "home_record": get_record(g["home_team_id"]), "away_record": get_record(g["away_team_id"]),
        "home_split": get_full_record(g["home_team_id"]), "away_split": get_full_record(g["away_team_id"]),
    }

    # Build every feature the model might want, then check only whichever ones the
    # ablation in evaluate() actually picked (STATE["stats"]["features"]) -- so this
    # degrades gracefully regardless of which feature set won (e.g. ops_vs_hand can be
    # missing without blocking a prediction that doesn't use it).
    values = {
        "win_pct_diff": home_win_pct - away_win_pct if None not in (home_win_pct, away_win_pct) else None,
        "pyth_diff": home_pyth_pct - away_pyth_pct if None not in (home_pyth_pct, away_pyth_pct) else None,
        "era_diff": away_era - home_era if None not in (home_era, away_era) else None,
        "fip_diff": away_fip - home_fip if None not in (home_fip, away_fip) else None,
        "team_ops_diff": home_ops - away_ops if None not in (home_ops, away_ops) else None,
        "ops_vs_hand_diff": (home_ops_vs_hand - away_ops_vs_hand
                              if None not in (home_ops_vs_hand, away_ops_vs_hand) else None),
        "bullpen_fatigue_diff": (away_fatigue - home_fatigue
                                  if None not in (home_fatigue, away_fatigue) else None),
        "rest_days_diff": (home_rest - away_rest if None not in (home_rest, away_rest) else None),
        "streak_diff": (home_streak - away_streak if None not in (home_streak, away_streak) else None),
        "runs_trend_diff": (home_runs_trend - away_runs_trend
                             if None not in (home_runs_trend, away_runs_trend) else None),
    }

    features = STATE["stats"]["features"]
    missing = [f for f in features if values.get(f) is None]
    if missing:
        return {**base, "available": False,
                "reason": f"Missing data for this matchup ({', '.join(missing)}) -- probable "
                          f"starter likely hasn't been announced yet."}

    X = pd.DataFrame([[values[f] for f in features]], columns=features)

    model = STATE["model"]
    prob_home = float(model.predict_proba(X)[0, 1])

    # Decompose into each feature's contribution on the standardized scale the
    # model actually learned on, so "why" reflects what the model weighed, not
    # just raw stat size (these features live on very different scales).
    scaler = model.named_steps["standardscaler"]
    clf = model.named_steps["logisticregression"]
    contributions = dict(zip(features, scaler.transform(X)[0] * clf.coef_[0]))

    favored_team = g["home_name"] if prob_home >= 0.5 else g["away_name"]
    favored_prob = prob_home if prob_home >= 0.5 else 1 - prob_home

    driver_desc = {
        "era_diff": f"the starting-pitcher ERA matchup ({g['home_name']}'s starter "
                    f"{home_era:.2f} vs {g['away_name']}'s {away_era:.2f})",
        "fip_diff": f"the starting-pitcher FIP matchup ({g['home_name']}'s starter "
                    f"{home_fip:.2f} vs {g['away_name']}'s {away_fip:.2f})",
        "win_pct_diff": f"the season records ({g['home_name']} {home_win_pct:.3f} vs "
                        f"{g['away_name']} {away_win_pct:.3f})",
        "pyth_diff": f"run differential ({g['home_name']}'s Pythagorean win% {home_pyth_pct:.3f} vs "
                     f"{g['away_name']}'s {away_pyth_pct:.3f})",
        "team_ops_diff": f"team offense ({g['home_name']}'s OPS {home_ops:.3f} vs "
                         f"{g['away_name']}'s {away_ops:.3f})",
        "ops_vs_hand_diff": f"matchup-specific offense (each team's OPS vs. today's opposing "
                            f"starter's throwing hand: {g['home_name']} {home_ops_vs_hand:.3f} vs "
                            f"{g['away_name']} {away_ops_vs_hand:.3f})",
        "bullpen_fatigue_diff": f"bullpen fatigue (avg. relief innings/game over each team's last 3: "
                                f"{g['home_name']} {home_fatigue:.2f} vs {g['away_name']} {away_fatigue:.2f})",
        "rest_days_diff": f"rest (days since last game: {g['home_name']} {home_rest} vs "
                          f"{g['away_name']} {away_rest})",
        "streak_diff": f"current streak ({g['home_name']} {home_streak:+d} vs {g['away_name']} {away_streak:+d})",
        "runs_trend_diff": f"recent scoring (avg. runs/game over each team's last 5: "
                           f"{g['home_name']} {home_runs_trend:.2f} vs {g['away_name']} {away_runs_trend:.2f})",
    }
    top_feature = max(contributions, key=lambda f: abs(contributions[f]))
    driver = driver_desc[top_feature]

    return {
        **base, "available": True,
        "home_win_prob": prob_home,
        "favored_team": favored_team,
        "summary": f"{favored_team} favored, {favored_prob:.0%} to win. Mainly driven by {driver}.",
        "stats": {
            "home_win_pct": home_win_pct, "away_win_pct": away_win_pct,
            "home_pyth_pct": home_pyth_pct, "away_pyth_pct": away_pyth_pct,
            "home_era": home_era, "away_era": away_era,
            "home_fip": home_fip, "away_fip": away_fip,
            "home_ops": home_ops, "away_ops": away_ops,
            "home_ops_vs_hand": home_ops_vs_hand, "away_ops_vs_hand": away_ops_vs_hand,
            "home_hand": home_hand, "away_hand": away_hand,
            "home_bullpen_fatigue": home_fatigue, "away_bullpen_fatigue": away_fatigue,
            "home_rest_days": home_rest, "away_rest_days": away_rest,
            "home_streak": home_streak, "away_streak": away_streak,
            "home_runs_trend": home_runs_trend, "away_runs_trend": away_runs_trend,
        },
        "home_pitcher": home_pitcher, "away_pitcher": away_pitcher,
    }


def _with_lineup_status(pred):
    status = STATE["lineup_status"].get(pred["game_pk"], {})
    return {**pred, "lineup_confirmed": status.get("has_lineup", False)}


@app.route("/api/games")
def api_games():
    games = [_with_lineup_status({k: v for k, v in p.items() if k not in ("stats",)})
             for p in STATE["predictions"].values()]
    return jsonify({"today": datetime.date.today().isoformat(), "games": games,
                     "team_colors": TEAM_COLORS})


@app.route("/api/predict/<int:game_pk>")
def api_predict(game_pk):
    result = STATE["predictions"].get(game_pk)
    if result is None:
        return jsonify({"error": "unknown game_pk"}), 404
    return jsonify(_with_lineup_status(result))


@app.route("/api/stats")
def api_stats():
    return jsonify(STATE["stats"])


@app.route("/api/pick_accuracy")
def api_pick_accuracy():
    return jsonify(STATE["pick_accuracy"])


_PITCHER_NAME_CACHE = {}


@app.route("/api/game_pitchers/<int:game_pk>")
def api_game_pitchers(game_pk):
    """Starting-pitcher names for a completed game, fetched on click (names aren't stored
    in real_games) and cached -- a finished game's starters never change. Uses the same
    probable-pitcher field the ERA in real_games was computed for."""
    if game_pk in _PITCHER_NAME_CACHE:
        return jsonify(_PITCHER_NAME_CACHE[game_pk])
    try:
        data = mlb_get("/schedule", sportId=1, gamePk=game_pk, hydrate="probablePitcher")
        game = data["dates"][0]["games"][0]
        result = {side: ((game["teams"][side].get("probablePitcher") or {}).get("fullName"))
                  for side in ("home", "away")}
    except Exception as e:
        return jsonify({"error": f"MLB Stats API request failed ({type(e).__name__}) -- try again."}), 503
    _PITCHER_NAME_CACHE[game_pk] = result
    return jsonify(result)


@app.route("/api/teams")
def api_teams():
    return jsonify(sorted(STATE["team_games"].values(), key=lambda t: t["team"]["name"]))


@app.route("/api/team/<int:team_id>")
def api_team(team_id):
    result = STATE["team_games"].get(team_id)
    if result is None:
        return jsonify({"error": "unknown team_id"}), 404
    return jsonify(result)


@app.route("/api/live")
def api_live():
    """Fetched fresh on every call (not cached in STATE like everything else) -- this
    is specifically for a live-updating scoreboard, so stale data would defeat the point."""
    today = datetime.date.today().isoformat()
    return jsonify({"date": today, "games": fetch_live_scoreboard(today)})


@app.route("/api/team/<int:team_id>/roster")
def api_team_roster(team_id):
    """Active roster only, split into batters/pitchers -- no fielding-only players are
    filtered out separately since every active player is either a batter or a pitcher
    (or both) in the stats that matter here."""
    roster = STATE["rosters"].get(team_id)
    if roster is None:
        return jsonify({"error": "unknown team_id"}), 404
    return jsonify({
        "team_id": team_id,
        "updated": STATE["rosters_updated"],
        "batters": [p for p in roster if not p["is_pitcher"]],
        "pitchers": [p for p in roster if p["is_pitcher"]],
    })


@app.route("/api/player/<int:player_id>")
def api_player(player_id):
    """Fetched live, on demand -- not precomputed at startup like predictions, since most
    of a 30-team x ~26-player roster will never actually get clicked. is_pitcher comes
    from the roster cache built at startup; if a player isn't on any active roster we
    fetched (rare -- recently released/DFA'd player), default to batter stats."""
    info = STATE["player_index"].get(player_id)
    is_pitcher = info["is_pitcher"] if info else False
    name = info["name"] if info else None
    season = STATE["season"]

    # This is a live, on-demand call to an external API (unlike everything else in
    # STATE, which is fetched once at startup) -- a transient timeout/network blip here
    # is normal and shouldn't 500 the request, just report it as temporarily unavailable.
    try:
        if is_pitcher:
            game_log = fetch_pitcher_game_log(player_id, season)
            season_stats = fetch_pitcher_stats(player_id, season)
            last10 = summarize_last_n_pitching(game_log)
        else:
            game_log = fetch_batter_game_log(player_id, season)
            season_stats = fetch_batter_stats(player_id, season)
            last10 = summarize_last_n_batting(game_log)
    except Exception as e:
        return jsonify({"error": f"MLB Stats API request failed ({type(e).__name__}) -- try again."}), 503

    if season_stats is None and last10 is None:
        return jsonify({"error": "no stats found for this player"}), 404

    return jsonify({
        "player_id": player_id, "name": name or (season_stats or {}).get("name"),
        "is_pitcher": is_pitcher, "season": season_stats, "last10": last10,
    })


# (stat_type, regex matching the stat's name(s), default threshold if no number is given).
# Checked in this order -- first match wins, so more specific phrases (e.g. "total
# bases") are listed ahead of anything that could be a substring of a different stat.
STAT_PATTERNS = [
    ("home_runs", r"home\s*runs?|\bhrs?\b", 1),
    ("total_bases", r"total\s*bases|\bbases\b", 2),
    ("rbi", r"\brbis?\b|runs?\s*batted\s*in", 1),
    ("strikeouts", r"strike\s*outs?|\bk'?s\b|whiffs?", 1),
    ("walks", r"\bwalks?\b|\bbb'?s\b", 1),
    ("hits", r"\bhits?\b", 2),
]


def parse_pick_query(query, today):
    """Lightweight pattern parser, not an LLM call -- covers count/date/mode/stat
    directly against our own data with no external dependency, extra latency, or API
    key. Handles: a count ('3 best picks'), a mode (favorite / upset / player prop), a
    stat type + threshold for props ('2+ hits', 'a home run', '3+ total bases'), and a
    date (M/D, M/D/YYYY, 'today', 'tomorrow' -- defaults to today if nothing matches)."""
    q = query.lower()

    count = 3
    m = re.search(r"(\d+)\s*(?:best|top|picks?|teams?|games?|players?)", q) or re.search(r"(?:top|best)\s*(\d+)", q)
    if m:
        count = max(1, min(10, int(m.group(1))))

    stat_type, threshold = None, None
    for name, pattern, default_threshold in STAT_PATTERNS:
        if re.search(pattern, q):
            stat_type = name
            m2 = re.search(r"(\d+)\s*\+?\s*(?:" + pattern + ")", q)
            threshold = max(1, min(6, int(m2.group(1)))) if m2 else default_threshold
            break

    if stat_type:
        mode = "prop"
    elif re.search(r"upset|underdog|longshot", q):
        mode = "upset"
    else:
        mode = "favorite"

    target_date = today
    m = re.search(r"(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?", query)
    if m:
        month, day = int(m.group(1)), int(m.group(2))
        year = int(m.group(3)) if m.group(3) else today.year
        if year < 100:
            year += 2000
        try:
            target_date = datetime.date(year, month, day)
        except ValueError:
            pass
    elif "tomorrow" in q:
        target_date = today + datetime.timedelta(days=1)
    elif "yesterday" in q:
        target_date = today - datetime.timedelta(days=1)

    return {"count": count, "mode": mode, "date": target_date.isoformat(),
            "stat_type": stat_type or "hits", "threshold": threshold or 2}


def build_picks_response(mode, count, target_date):
    candidates = [p for p in STATE["predictions"].values()
                  if p.get("available") and p["date"] == target_date
                  and not re.search("postponed", p.get("status", ""), re.I)]

    if not candidates:
        return {"picks": [], "message": f"No games with enough data to predict on {target_date} "
                                         f"(either nothing's scheduled, or probable starters aren't announced yet)."}

    if mode == "upset":
        # "Best upset shot" = the underdog whose win probability sits closest to a
        # toss-up -- not just any underdog, the one with the most realistic chance.
        def upset_margin(p):
            return 0.5 - min(p["home_win_prob"], 1 - p["home_win_prob"])
        ranked = sorted(candidates, key=upset_margin)
        picks = []
        for p in ranked[:count]:
            prob = p["home_win_prob"]
            underdog = p["home_name"] if prob < 0.5 else p["away_name"]
            picks.append({"matchup": p["matchup"], "date": p["date"], "pick": underdog,
                           "probability": min(prob, 1 - prob), "summary": p["summary"]})
        message = f"Best upset shots for {target_date} -- underdogs with the closest odds to a toss-up."
    else:
        ranked = sorted(candidates, key=lambda p: max(p["home_win_prob"], 1 - p["home_win_prob"]), reverse=True)
        picks = []
        for p in ranked[:count]:
            prob = p["home_win_prob"]
            picks.append({"matchup": p["matchup"], "date": p["date"], "pick": p["favored_team"],
                           "probability": max(prob, 1 - prob), "summary": p["summary"]})
        message = f"Top {len(picks)} favorites for {target_date}, ranked by win probability."

    return {"picks": picks, "message": message}


def prob_n_plus_hits(p, ab, n):
    """P(X >= n) for X ~ Binomial(ab, p) -- treats each at-bat as an independent trial
    with a per-AB probability p of the event (hit, HR, K, or walk -- whichever the
    caller passes in). Doesn't model park factor -- that's the one input to this
    feature we don't have; everything else (batter skill, pitcher quality, handedness)
    is folded into p itself before this function ever runs, via blend_matchup_probability."""
    if ab <= 0 or not (0 <= p <= 1):
        return None
    prob_less_than_n = sum(comb(ab, k) * (p ** k) * ((1 - p) ** (ab - k)) for k in range(0, min(n, ab + 1)))
    return max(0.0, min(1.0, 1 - prob_less_than_n))


def poisson_prob_n_plus(lam, n):
    """P(X >= n) for X ~ Poisson(lam) -- used for counting stats (RBI, total bases)
    that don't fit the binary per-AB framework above (whether you drive in a run
    depends heavily on who's on base when you hit, not just your own skill), so those
    are modeled as a per-game rate instead."""
    if lam is None or lam < 0:
        return None
    if n <= 0:
        return 1.0
    cdf_less_n = sum((lam ** k) * exp(-lam) / factorial(k) for k in range(0, n))
    return max(0.0, min(1.0, 1 - cdf_less_n))


def log5_blend(batter_p, pitcher_p, league_p):
    """The standard sabermetric method (Bill James' log5 / odds-ratio method) for
    combining a batter's rate and a pitcher's rate against a league baseline into one
    matchup-specific probability -- not an improvised formula. Converts both to odds
    relative to league average, multiplies, converts back."""
    if not (0 < league_p < 1) or not (0 <= batter_p <= 1) or not (0 <= pitcher_p <= 1):
        return batter_p
    num = (batter_p * pitcher_p) / league_p
    den = num + ((1 - batter_p) * (1 - pitcher_p)) / (1 - league_p)
    return num / den if den > 0 else batter_p


PITCHER_WEIGHT = 0.35  # see blend_matchup_probability


def blend_matchup_probability(batter_p, pitcher_p, league_p, pitcher_weight=PITCHER_WEIGHT):
    """Full log5 treats the pitcher and batter symmetrically -- which, in practice, means
    one pitcher having a genuinely bad season (this isn't small-sample noise; a pitcher
    can post a .290+ AVG-against over 500+ batters faced, a real full-season sized
    number) ends up dominating the probability for every single batter who faces them,
    swamping any individual difference between batters. A pitcher is still just one of
    many things that determine whether a specific batter gets a hit, so this dampens
    the pitcher's influence rather than giving it full symmetric weight: pitcher_weight=1.0
    is full log5, 0.0 ignores the pitcher entirely and uses only the batter's own
    (hand-adjusted, shrunk) rate. 0.35 is a real, intentional design choice, not a bug."""
    full_log5 = log5_blend(batter_p, pitcher_p, league_p)
    return batter_p * (1 - pitcher_weight) + full_log5 * pitcher_weight


def shrink_rate(split, season_rate, rate_field, k=50):
    """A batter's vs-LHP/vs-RHP split can be a handful of at-bats early in the season --
    shrink it toward their stable season rate, weighted by how much of that split's
    sample we actually have (k=50 is the shrinkage midpoint: at a 50-trial sample it's
    weighted equally with the season rate; at 300 it's trusted almost fully; at 5 it's
    barely used). Generalized version of the original hits-only shrink_split -- works
    for any rate field (avg, hr_rate, k_rate, bb_rate)."""
    if not split or split.get(rate_field) is None:
        return season_rate
    n = split["at_bats"] if rate_field in ("avg", "hr_rate") else split["plate_appearances"]
    if not n:
        return season_rate
    return (split[rate_field] * n + season_rate * k) / (n + k)


# Two families of prop: "binomial" stats are a per-AB/PA yes-or-no event (hit, HR, K,
# walk) -- modeled with prob_n_plus_hits + the matchup-adjusted rate. "poisson" stats
# are counting stats that depend on team/situational context, not just batter skill
# (RBI needs runners on base; total bases mixes singles/doubles/etc.) -- modeled as a
# per-game rate instead, with no pitcher-matchup adjustment (disclosed in the message).
STAT_CONFIG = {
    "hits":        {"family": "binomial", "batter_rate": "avg", "pitcher_rate": "avg_against",
                     "league_rate": "avg", "label": "hits"},
    "home_runs":   {"family": "binomial", "batter_rate": "hr_rate", "pitcher_rate": "hr_rate_against",
                     "league_rate": "hr_rate", "label": "home runs"},
    "strikeouts":  {"family": "binomial", "batter_rate": "k_rate", "pitcher_rate": "k_rate_against",
                     "league_rate": "k_rate", "label": "strikeouts"},
    "walks":       {"family": "binomial", "batter_rate": "bb_rate", "pitcher_rate": "bb_rate_against",
                     "league_rate": "bb_rate", "label": "walks"},
    "rbi":         {"family": "poisson", "log_field": "rbi", "label": "RBI"},
    "total_bases": {"family": "poisson", "log_field": "total_bases", "label": "total bases"},
}


def build_prop_response(count, target_date, threshold, stat_type, season):
    """Player-level picks, unlike build_picks_response's team-level ones. Deliberately
    restricted to games with a CONFIRMED starting lineup (fetch_lineups_for_date returns
    has_lineup=False for anything not posted yet, usually ~1-3 hours before first pitch)
    -- guessing a lineup from recent playing time would mean occasionally pricing a
    player who isn't even playing today. Also excludes games already Live/Final -- a
    pregame projection is meaningless once at-bats have actually happened.

    Two families, see STAT_CONFIG: "binomial" stats (hits/HR/K/walks) get a real
    matchup adjustment -- the batter's own rate vs the opposing starter's throwing hand
    (shrunk toward their season rate for small samples), blended via a dampened log5
    with that specific pitcher's own rate-against. "poisson" stats (RBI/total bases)
    use a per-game rate instead, with NO pitcher-matchup adjustment (disclosed in the
    message) since those depend on team/situational context a rate stat can't capture.
    Neither family accounts for ballpark."""
    config = STAT_CONFIG[stat_type]
    games = fetch_lineups_for_date(target_date)
    # "Preview" = not started yet (Scheduled/Pre-Game/Warmup all count). A pregame
    # projection is meaningless once a game is already Live (some at-bats have already
    # happened) or Final (the outcome already exists) -- exclude those regardless of
    # whether a lineup was posted for them.
    lineup_games = [g for g in games if g["has_lineup"] and g["abstract_state"] == "Preview"]
    not_yet_posted = sum(1 for g in games if g["abstract_state"] == "Preview" and not g["has_lineup"])

    if not lineup_games:
        return {"picks": [], "message": f"No confirmed lineups for not-yet-started games on {target_date} yet "
                                         f"({not_yet_posted} game(s) still waiting on a lineup -- MLB usually posts "
                                         f"1-3 hours before first pitch). Try again closer to game time."}

    league_rates = STATE["league_rates"]
    stats_cache, log_cache, pitcher_cache, hand_cache = {}, {}, {}, {}

    def get_batter(pid):
        if pid not in stats_cache:
            stats_cache[pid] = fetch_batter_stats(pid, season)
            log_cache[pid] = fetch_batter_game_log(pid, season)
        return stats_cache[pid], log_cache[pid]

    def get_pitcher(pid):
        if pid not in pitcher_cache:
            pitcher_cache[pid] = fetch_pitcher_stats(pid, season)
            fetch_pitcher_hand(pid, hand_cache)
        return pitcher_cache[pid]

    candidates = []
    for g in lineup_games:
        for side, lineup, team_name, opp_pid, opp_name in (
            ("home", g["home_lineup"], g["home_name"], g["away_probable_pitcher_id"], g["away_probable_pitcher_name"]),
            ("away", g["away_lineup"], g["away_name"], g["home_probable_pitcher_id"], g["home_probable_pitcher_name"]),
        ):
            opp_stats, opp_hand = None, None
            if config["family"] == "binomial" and opp_pid:
                opp_stats = get_pitcher(opp_pid)
                opp_hand = hand_cache.get(opp_pid)
                if not opp_stats or opp_stats.get(config["pitcher_rate"]) is None or not opp_hand:
                    opp_stats = None  # matchup data unavailable -- these batters get skipped below

            for player in lineup:
                pid = player["player_id"]
                season_stats, game_log = get_batter(pid)
                if not season_stats:
                    continue
                # A player with 1-2 games played can post a "2.00 RBI/game" or "1.000
                # AVG" that's really just one hot game, not a real rate -- require a
                # real sample before trusting any per-game or per-AB rate from them.
                if (season_stats.get("games_played") or 0) < 10:
                    continue
                last10 = summarize_last_n_batting(game_log)
                if not last10 or not last10.get("games"):
                    continue

                if config["family"] == "binomial":
                    if not opp_stats:
                        continue
                    season_rate = season_stats.get(config["batter_rate"])
                    if season_rate is None:
                        continue
                    try:
                        season_rate = float(season_rate)  # "avg" comes back as a string (".271") from the API
                    except (TypeError, ValueError):
                        continue
                    ab_per_game = sum(gg["ab"] for gg in game_log[-10:]) / max(1, len(game_log[-10:]))
                    vs_hand = fetch_batter_vs_hand(pid, season, opp_hand)
                    matchup_rate = shrink_rate(vs_hand, season_rate, config["batter_rate"])
                    adjusted_p = blend_matchup_probability(
                        matchup_rate, opp_stats[config["pitcher_rate"]], league_rates[config["league_rate"]])
                    prob = prob_n_plus_hits(adjusted_p, round(ab_per_game), threshold)
                    if prob is None:
                        continue
                    detail = (f"vs {opp_name} ({opp_hand}) &middot; matchup rate .{round(adjusted_p*1000):03d} "
                              f"(season .{round(season_rate*1000):03d}) &middot; {ab_per_game:.1f} AB/g (L10)")
                else:
                    recent_total = sum(gg[config["log_field"] if config["log_field"] != "total_bases" else "tb"]
                                        for gg in game_log[-10:])
                    recent_pg = recent_total / max(1, len(game_log[-10:]))
                    season_val = season_stats.get(config["log_field"])
                    games_played = season_stats.get("games_played")
                    season_pg = (season_val / games_played) if season_val is not None and games_played else recent_pg
                    lam = recent_pg * 0.6 + season_pg * 0.4
                    prob = poisson_prob_n_plus(lam, threshold)
                    if prob is None:
                        continue
                    detail = f"season {season_pg:.2f}/g &middot; last 10 avg {recent_pg:.2f}/g (no pitcher adjustment)"

                candidates.append({
                    "player": player["name"], "team": team_name,
                    "opponent_pitcher": (opp_name or "TBD") if config["family"] == "binomial" else None,
                    "probability": prob, "detail": detail,
                })

    if not candidates:
        return {"picks": [], "message": f"Lineups are posted for {target_date} but no players had "
                                         f"enough recent/matchup data to project {config['label']}."}

    ranked = sorted(candidates, key=lambda c: c["probability"], reverse=True)[:count]
    pool_note = (f"Only {len(lineup_games)} game(s) have a posted lineup and haven't started yet as of "
                 f"right now, so picks may cluster on one matchup -- check back later as more lineups post."
                 if len(lineup_games) <= 2 else f"Drawing from {len(lineup_games)} not-yet-started games with posted lineups.")
    if config["family"] == "binomial":
        method_note = (f"Each player's probability starts from their rate vs the opposing starter's throwing "
                        f"hand, then gets a partial (not full) adjustment for that specific pitcher's own rate "
                        f"-- so one extreme pitcher performance doesn't dominate every batter facing them.")
    else:
        method_note = "Based on recent and season per-game rate -- no pitcher-matchup adjustment for this stat."
    message = (f"Best shots at {threshold}+ {config['label']} for {target_date}. {method_note} "
               f"Doesn't account for ballpark. {pool_note}")
    return {"picks": ranked, "message": message}


@app.route("/api/ask", methods=["POST"])
def api_ask():
    body = request.get_json(silent=True) or {}
    query = (body.get("query") or "").strip()
    if not query:
        return jsonify({"error": "empty query"}), 400
    parsed = parse_pick_query(query, datetime.date.today())
    try:
        if parsed["mode"] == "prop":
            result = build_prop_response(parsed["count"], parsed["date"], parsed["threshold"],
                                          parsed["stat_type"], STATE["season"])
        else:
            result = build_picks_response(parsed["mode"], parsed["count"], parsed["date"])
    except Exception as e:
        # Prop queries hit the live MLB API on every request (unlike team picks, which
        # are precomputed) -- a transient timeout/network blip is normal and shouldn't
        # 500 the request.
        return jsonify({"error": f"MLB Stats API request failed ({type(e).__name__}) -- try again.",
                         "picks": [], "message": "Request failed, try again."}), 503
    result.update(query=query, mode=parsed["mode"], date=parsed["date"], stat_type=parsed.get("stat_type"))
    return jsonify(result)


def build_team_games(teams, season_games_df, upcoming_df, season):
    """Per-team schedule + results, current season only (per user request -- the
    3-season pull is for model training volume, not for what a team-history view
    should show). Each row is one game: opponent, home/away, final score if played,
    W/L, or status if still upcoming/postponed."""
    team_games = {}
    for t in teams:
        tid = t["team_id"]
        rows = []
        played = season_games_df[(season_games_df["home_team_id"] == tid) |
                                  (season_games_df["away_team_id"] == tid)]
        for _, g in played.iterrows():
            is_home = g["home_team_id"] == tid
            team_score = g["home_score"] if is_home else g["away_score"]
            opp_score = g["away_score"] if is_home else g["home_score"]
            rows.append({
                "date": g["official_date"], "is_home": bool(is_home),
                "opponent_id": int(g["away_team_id"] if is_home else g["home_team_id"]),
                "opponent_name": g["away_name"] if is_home else g["home_name"],
                "team_score": int(team_score), "opp_score": int(opp_score),
                "result": "W" if team_score > opp_score else "L", "status": "Final",
            })
        wins = sum(1 for r in rows if r["result"] == "W")
        losses = len(rows) - wins

        upcoming_for_team = upcoming_df[(upcoming_df["home_team_id"] == tid) |
                                         (upcoming_df["away_team_id"] == tid)]
        for _, g in upcoming_for_team.iterrows():
            is_home = g["home_team_id"] == tid
            rows.append({
                "date": g["official_date"], "is_home": bool(is_home),
                "opponent_id": int(g["away_team_id"] if is_home else g["home_team_id"]),
                "opponent_name": g["away_name"] if is_home else g["home_name"],
                "team_score": None, "opp_score": None,
                "result": None, "status": g["status"],
            })

        rows.sort(key=lambda r: r["date"], reverse=True)
        team_games[tid] = {
            "team": {"team_id": tid, "name": t["name"], "abbreviation": t["abbreviation"]},
            "season": season,
            "record": {"wins": wins, "losses": losses,
                       "win_pct": wins / max(1, wins + losses)},
            "games": rows,
        }
    return team_games


INDEX_HTML = """
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MLB Win Predictor</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22><text y=%22.9em%22 font-size=%2290%22>&#9918;</text></svg>">
<style>
  :root {
    --bg: #f0f1f6; --bg-elevated: #f7f8fb; --card-bg: #ffffff;
    --text: #14161f; --text-muted: #676c7a; --text-faint: #9297a6;
    --border: #e3e5ec; --accent: #2454ff; --accent-soft: #eaf0ff;
    --away-fill: #d8dbe6; --good: #1a8a4a; --bad: #c22b3a; --shadow: 0 1px 2px rgba(20,22,31,0.04), 0 10px 30px rgba(20,22,31,0.06);
    --radius: 14px; --radius-sm: 10px;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0b0d13; --bg-elevated: #12141d; --card-bg: #171a25;
      --text: #e9eaf0; --text-muted: #9498a8; --text-faint: #666b7a;
      --border: #262a38; --accent: #6690ff; --accent-soft: #1c2540;
      --away-fill: #2c3142; --good: #34d17c; --bad: #ef5a68; --shadow: 0 1px 2px rgba(0,0,0,0.3), 0 10px 30px rgba(0,0,0,0.35);
    }
  }
  * { box-sizing: border-box; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif;
    background: var(--bg); color: var(--text); margin: 0; padding: 0 20px 80px;
  }
  .wrap { max-width: 900px; margin: 0 auto; }
  header { padding: 48px 0 28px; }
  header .kicker { font-size: 0.78rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
    color: var(--accent); margin-bottom: 6px; }
  h1 { font-size: 1.8rem; margin: 0 0 6px; letter-spacing: -0.02em; }
  p.sub { color: var(--text-muted); margin: 0; font-size: 0.95rem; line-height: 1.5; max-width: 560px; }

  h2.section-title { font-size: 1.02rem; margin: 40px 0 14px; display: flex; align-items: baseline; gap: 10px; }
  h2.section-title .count { font-size: 0.8rem; font-weight: 500; color: var(--text-faint); }

  /* ---- stat strip ---- */
  .stat-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 12px; }
  .stat-tile { background: var(--card-bg); border: 1px solid var(--border); border-radius: var(--radius-sm);
               box-shadow: var(--shadow); padding: 14px 16px; }
  .stat-tile .label { font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;
                       color: var(--text-faint); margin-bottom: 6px; }
  .stat-tile .value { font-size: 1.35rem; font-weight: 700; }
  .stat-tile .value.up { color: var(--good); }
  .stat-tile .delta { font-size: 0.78rem; color: var(--text-muted); margin-top: 2px; }

  /* ---- date nav ---- */
  .date-nav { display: flex; align-items: center; gap: 8px; margin-bottom: 16px; }
  .date-nav button:not(.chip) { margin-top: 0; width: 34px; height: 34px; padding: 0; border-radius: 8px;
    background: var(--card-bg); color: var(--text); border: 1px solid var(--border); font-size: 1.1rem;
    display: flex; align-items: center; justify-content: center; }
  .date-nav button:not(.chip):hover { border-color: var(--accent); color: var(--accent); }
  .date-nav input[type="date"] { font-size: 0.88rem; padding: 8px 10px; border-radius: 8px;
    border: 1px solid var(--border); background: var(--bg-elevated); color: var(--text); }
  .date-nav .chip { margin-top: 0; }

  /* ---- game grid ---- */
  .game-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 14px; }
  .game-card { background: var(--card-bg); border: 1px solid var(--border); border-radius: var(--radius);
               box-shadow: var(--shadow); padding: 18px; position: relative; overflow: hidden;
               cursor: pointer; transition: transform 0.12s, box-shadow 0.12s; }
  .game-card:hover { transform: translateY(-2px); box-shadow: 0 2px 4px rgba(20,22,31,0.06), 0 14px 34px rgba(20,22,31,0.1); }
  .game-card:active { transform: translateY(0); }
  .game-card .accent-edge { position: absolute; left: 0; top: 0; bottom: 0; width: 4px; }
  .team-row { display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; }
  .team-id { display: flex; align-items: center; gap: 9px; }
  .team-id img { width: 26px; height: 26px; object-fit: contain; }
  .team-id .names { line-height: 1.2; }
  .team-id .name { font-size: 0.88rem; font-weight: 600; }
  .team-id .record { font-size: 0.72rem; color: var(--text-faint); }
  .team-id .split { font-size: 0.68rem; color: var(--text-faint); opacity: 0.8; }
  .team-id .prob { font-size: 0.95rem; font-weight: 700; font-variant-numeric: tabular-nums; }
  .at-sign { text-align: center; font-size: 0.7rem; color: var(--text-faint); margin: 2px 0; }

  .mini-bar { height: 6px; border-radius: 4px; background: var(--away-fill); overflow: hidden; display: flex;
              margin: 10px 0 10px; }
  .mini-bar .fill { height: 100%; }
  .card-why { font-size: 0.78rem; color: var(--text-muted); line-height: 1.4; }
  .card-nodata { font-size: 0.8rem; color: var(--text-faint); font-style: italic; }
  .card-date { font-size: 0.7rem; color: var(--text-faint); position: absolute; top: 16px; right: 16px; }

  /* ---- explorer ---- */
  details.explorer { margin-top: 40px; background: var(--card-bg); border: 1px solid var(--border);
                      border-radius: var(--radius); box-shadow: var(--shadow); }
  details.explorer summary { cursor: pointer; padding: 16px 20px; font-weight: 600; font-size: 0.92rem;
                              list-style: none; display: flex; align-items: center; justify-content: space-between; }
  details.explorer summary::-webkit-details-marker { display: none; }
  details.explorer summary::after { content: '\\2304'; font-size: 1.1rem; color: var(--text-faint); transition: transform 0.15s; }
  details.explorer[open] summary::after { transform: rotate(180deg); }
  .explorer-body { padding: 0 20px 20px; border-top: 1px solid var(--border); padding-top: 18px; }

  select { width: 100%; font-size: 0.95rem; padding: 11px 12px; border-radius: 9px;
    border: 1px solid var(--border); background: var(--bg-elevated); color: var(--text);
    appearance: none; cursor: pointer; }
  select:focus { outline: 2px solid var(--accent); outline-offset: 1px; }
  button { margin-top: 14px; width: 100%; cursor: pointer; background: var(--accent); color: white;
    font-size: 0.95rem; font-weight: 600; border: none; border-radius: 9px; padding: 12px 18px; transition: opacity 0.15s; }
  button:disabled { opacity: 0.5; cursor: default; }
  button:not(:disabled):hover { opacity: 0.9; }

  #answer { margin-top: 18px; opacity: 0; transform: translateY(4px); transition: all 0.25s ease; }
  #answer.show { opacity: 1; transform: translateY(0); }
  .result-card { background: var(--bg-elevated); border: 1px solid var(--border); border-radius: var(--radius-sm); padding: 18px; }
  .result-matchup { font-size: 0.85rem; color: var(--text-muted); margin-bottom: 12px; }
  .result-headline { font-size: 1.25rem; font-weight: 700; margin-bottom: 12px; }
  .result-headline .pct { color: var(--accent); }
  .bar { height: 10px; border-radius: 6px; background: var(--away-fill); overflow: hidden; display: flex; }
  .bar .fill { background: var(--accent); height: 100%; }
  .bar-labels { display: flex; justify-content: space-between; font-size: 0.78rem; color: var(--text-muted); margin-top: 6px; }
  .why { margin-top: 14px; font-size: 0.9rem; line-height: 1.5; }
  .stats-table { margin-top: 14px; width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  .stats-table th { text-align: left; color: var(--text-muted); font-weight: 600; padding: 6px 8px 6px 0; border-bottom: 1px solid var(--border); }
  .stats-table td { padding: 8px 8px 8px 0; border-bottom: 1px solid var(--border); }
  .stats-table tr:last-child td { border-bottom: none; }
  .no-data { color: var(--text-muted); font-size: 0.9rem; }

  footer { margin-top: 48px; padding-top: 20px; border-top: 1px solid var(--border);
           font-size: 0.78rem; color: var(--text-faint); line-height: 1.6; }
  footer code { background: var(--bg-elevated); padding: 1px 5px; border-radius: 4px; }
  .empty-state { color: var(--text-faint); font-size: 0.9rem; padding: 20px 0; }

  /* ---- ask/picks card ---- */
  .ask-row { display: flex; gap: 10px; }
  .ask-row input { flex: 1; font-size: 0.95rem; padding: 11px 14px; border-radius: 9px;
    border: 1px solid var(--border); background: var(--bg-elevated); color: var(--text); }
  .ask-row input:focus { outline: 2px solid var(--accent); outline-offset: 1px; }
  .ask-row button { margin-top: 0; width: auto; white-space: nowrap; }
  .chip-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
  .chip { background: var(--bg-elevated); border: 1px solid var(--border); border-radius: 999px;
          padding: 6px 12px; font-size: 0.78rem; color: var(--text-muted); cursor: pointer; }
  .chip:hover { color: var(--text); border-color: var(--accent); }
  .pick-message { font-size: 0.85rem; color: var(--text-muted); margin: 16px 0 10px; }
  .pick-row { display: flex; align-items: center; gap: 12px; padding: 10px 0; border-bottom: 1px solid var(--border); }
  .pick-row:last-child { border-bottom: none; }
  .pick-rank { width: 24px; height: 24px; border-radius: 50%; background: var(--accent-soft); color: var(--accent);
               font-size: 0.75rem; font-weight: 700; display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
  .pick-info { flex: 1; min-width: 0; }
  .pick-team { font-size: 0.92rem; font-weight: 600; }
  .pick-matchup { font-size: 0.75rem; color: var(--text-faint); }
  .pick-prob { font-size: 1rem; font-weight: 700; color: var(--accent); font-variant-numeric: tabular-nums; }

  /* ---- live scoreboard ---- */
  .live-card { background: var(--card-bg); border: 1px solid var(--border); border-radius: var(--radius);
               box-shadow: var(--shadow); padding: 16px 18px; position: relative; }
  .live-badge { display: inline-flex; align-items: center; gap: 5px; font-size: 0.68rem; font-weight: 700;
                text-transform: uppercase; letter-spacing: 0.04em; color: var(--bad); }
  .live-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--bad); animation: pulse 1.4s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.3; } }
  .live-status { font-size: 0.7rem; color: var(--text-faint); font-weight: 600; text-transform: uppercase; }
  .live-team-row { display: flex; align-items: center; justify-content: space-between; margin-top: 10px; }
  .live-team-row img { width: 24px; height: 24px; object-fit: contain; margin-right: 8px; }
  .live-team-row .lt-name { font-size: 0.88rem; font-weight: 600; flex: 1; display: flex; align-items: center; }
  .live-team-row .lt-score { font-size: 1.1rem; font-weight: 700; font-variant-numeric: tabular-nums; }
  .live-team-row.batting .lt-name { color: var(--accent); }

  /* ---- tabs ---- */
  .tab-bar { display: flex; gap: 8px; margin-bottom: 28px; }
  .tab-btn { background: var(--card-bg); border: 1px solid var(--border); border-radius: 999px;
             padding: 8px 18px; font-size: 0.85rem; font-weight: 600; cursor: pointer;
             color: var(--text-muted); transition: all 0.12s; }
  .tab-btn:hover { color: var(--text); }
  .tab-btn.active { background: var(--accent); color: white; border-color: var(--accent); }

  /* ---- teams page ---- */
  .team-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 10px; }
  .team-tile { background: var(--card-bg); border: 1px solid var(--border); border-radius: var(--radius-sm);
               box-shadow: var(--shadow); padding: 14px 10px; text-align: center; cursor: pointer;
               transition: transform 0.12s, outline-color 0.12s; outline: 2px solid transparent; outline-offset: -1px; }
  .team-tile:hover { transform: translateY(-2px); }
  .team-tile.selected { outline-color: var(--accent); }
  .team-tile img { width: 34px; height: 34px; object-fit: contain; margin-bottom: 8px; }
  .team-tile .name { font-size: 0.78rem; font-weight: 600; line-height: 1.25; }
  .team-tile .record { font-size: 0.72rem; color: var(--text-faint); margin-top: 4px; }

  .team-detail { margin-top: 24px; background: var(--card-bg); border: 1px solid var(--border);
                 border-radius: var(--radius); box-shadow: var(--shadow); padding: 22px; display: none; }
  .team-detail-header { display: flex; align-items: center; gap: 14px; margin-bottom: 16px;
                         padding-bottom: 16px; border-bottom: 1px solid var(--border); }
  .team-detail-header img { width: 44px; height: 44px; object-fit: contain; }
  .team-detail-header .name { font-size: 1.15rem; font-weight: 700; }
  .team-detail-header .record { font-size: 0.85rem; color: var(--text-muted); }

  .game-row { display: flex; align-items: center; gap: 12px; padding: 9px 0; border-bottom: 1px solid var(--border);
              font-size: 0.85rem; }
  .game-row:last-child { border-bottom: none; }
  .game-row .gr-date { color: var(--text-faint); font-size: 0.75rem; width: 78px; flex-shrink: 0; }
  .game-row .gr-opp { display: flex; align-items: center; gap: 8px; flex: 1; min-width: 0; }
  .game-row .gr-opp img { width: 20px; height: 20px; object-fit: contain; flex-shrink: 0; }
  .game-row .gr-opp .vs { color: var(--text-faint); font-size: 0.75rem; flex-shrink: 0; }
  .game-row .gr-score { font-variant-numeric: tabular-nums; font-weight: 600; text-align: right; white-space: nowrap; }
  .badge-w { color: var(--good); font-weight: 700; }
  .badge-l { color: var(--bad); font-weight: 700; }

  /* ---- roster / players ---- */
  .roster-section { margin-top: 22px; padding-top: 18px; border-top: 1px solid var(--border); }
  .roster-section h4 { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em;
                        color: var(--text-faint); margin: 0 0 8px; }
  .roster-list { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 16px; }
  .roster-pill { background: var(--bg-elevated); border: 1px solid var(--border); border-radius: 999px;
                 padding: 5px 12px; font-size: 0.78rem; cursor: pointer; color: var(--text); }
  .roster-pill:hover { border-color: var(--accent); color: var(--accent); }
  .roster-pill.selected { background: var(--accent); color: white; border-color: var(--accent); }
  .player-detail { margin-top: 6px; padding: 16px; background: var(--bg-elevated);
                    border-radius: var(--radius-sm); display: none; }
  .player-detail .name { font-weight: 700; font-size: 1rem; margin-bottom: 12px; }
  .player-stat-cols { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
  .player-stat-col h5 { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.03em;
                         color: var(--text-faint); margin: 0 0 8px; }
  .player-stat-row { display: flex; justify-content: space-between; font-size: 0.85rem;
                      padding: 5px 0; border-bottom: 1px solid var(--border); }
  .player-stat-row:last-child { border-bottom: none; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="kicker">Real data &middot; real model &middot; MLB Stats API</div>
    <h1>&#9918; MLB Win Predictor</h1>
    <p class="sub" id="subHeadline">A logistic regression trained on completed games, validated with
      5-fold chronological cross-validation against a season-record-only baseline.</p>
  </header>

  <div class="tab-bar">
    <button class="tab-btn active" data-page="predictions" onclick="showPage('predictions')">Predictions</button>
    <button class="tab-btn" data-page="teams" onclick="showPage('teams')">Teams</button>
    <button class="tab-btn" data-page="live" onclick="showPage('live')">Live</button>
  </div>

  <div id="page-predictions">
    <h2 class="section-title">Ask for picks</h2>
    <div class="card">
      <div class="ask-row">
        <input type="text" id="pickQuery" placeholder='e.g. &quot;3 best picks for today&quot; or &quot;best upset on 8/14&quot;'>
        <button id="pickAskBtn">Ask</button>
      </div>
      <div class="chip-row">
        <button class="chip" onclick="setPickQuery('3 best picks for today')">3 best picks today</button>
        <button class="chip" onclick="setPickQuery('5 best picks for today')">5 best picks today</button>
        <button class="chip" onclick="setPickQuery('best upset today')">Best upset today</button>
        <button class="chip" onclick="setPickQuery('3 best picks for tomorrow')">3 best picks tomorrow</button>
        <button class="chip" onclick="setPickQuery('3 best chance for 2+ hits today')">Best 2+ hits today</button>
        <button class="chip" onclick="setPickQuery('3 best chance for a home run today')">Best HR chance today</button>
        <button class="chip" onclick="setPickQuery('3 best chance for 2+ RBI today')">Best 2+ RBI today</button>
        <button class="chip" onclick="setPickQuery('3 best chance for 3+ total bases today')">Best 3+ bases today</button>
        <button class="chip" onclick="setPickQuery('3 best chance for 2+ strikeouts today')">Best 2+ Ks today</button>
      </div>
      <div id="pickAnswer"></div>
    </div>

    <h2 class="section-title">Model performance <span class="count" id="statSubtitle"></span></h2>
    <div class="stat-strip" id="statStrip"></div>

    <h2 class="section-title">Top 3 picks accuracy <span class="count" id="pickAccSubtitle"></span></h2>
    <div class="card" id="pickAccCard"><div class="empty-state">Loading&hellip;</div></div>

    <h2 class="section-title" id="gamesTitle">Today's games <span class="count" id="todayCount"></span></h2>
    <div class="date-nav">
      <button id="datePrevBtn" title="Previous day">&#8249;</button>
      <input type="date" id="dateInput">
      <button id="dateNextBtn" title="Next day">&#8250;</button>
      <button id="dateTodayBtn" class="chip">Today</button>
    </div>
    <div class="game-grid" id="todayGrid"><div class="empty-state">Loading games&hellip;</div></div>

    <details class="explorer">
      <summary>Explore any other scheduled or postponed game</summary>
      <div class="explorer-body">
        <select id="gameSelect"><option>Loading games&hellip;</option></select>
        <button id="askBtn" disabled>Ask the model</button>
        <div id="answer"></div>
      </div>
    </details>
  </div>

  <div id="page-teams" style="display:none">
    <h2 class="section-title">All teams <span class="count" id="teamsSeasonLabel"></span></h2>
    <div class="team-grid" id="teamGrid"><div class="empty-state">Loading teams&hellip;</div></div>
    <div class="team-detail" id="teamDetail"></div>
  </div>

  <div id="page-live" style="display:none">
    <h2 class="section-title">Live scoreboard <span class="count" id="liveUpdated"></span></h2>
    <div class="game-grid" id="liveGrid"><div class="empty-state">Loading live scores&hellip;</div></div>
  </div>

  <footer>
    Data: MLB Stats API (statsapi.mlb.com), live standings &amp; probable-pitcher ERA. Team logos via mlbstatic.com.
    Model retrains on every server start &mdash; run <code>ingest_mlb_stats.py</code> to refresh completed
    games, then restart this app. Postponed games are tracked for visibility but never feed win%,
    hot-streak, or head-to-head calculations.
  </footer>
</div>

<script>
let TEAM_COLORS = {};

function fmtPct(p) { return (p * 100).toFixed(1) + '%'; }
function fmtNum(v, digits) { return (v === null || v === undefined) ? '\\u2013' : v.toFixed(digits); }
function teamColor(id) { return TEAM_COLORS[id] || '#8a8f9e'; }
function logoUrl(id) { return `https://www.mlbstatic.com/team-logos/${id}.svg`; }

function renderStats(s) {
  const strip = document.getElementById('statStrip');
  const deltaAcc = ((s.model_accuracy - s.baseline_accuracy) * 100).toFixed(1);
  document.getElementById('statSubtitle').textContent =
    `\\u2014 ${s.n_games.toLocaleString()} games, ${s.date_range[0]} to ${s.date_range[1]}`;
  document.getElementById('subHeadline').textContent =
    `A logistic regression trained on ${s.n_games.toLocaleString()} completed games ` +
    `(${s.date_range[0]} to ${s.date_range[1]}), using ${s.features.map(f => f.replace('_diff','')).join(' + ')}, ` +
    `validated with 5-fold chronological cross-validation against a season-record-only baseline.`;
  strip.innerHTML = `
    <div class="stat-tile">
      <div class="label">Model accuracy</div>
      <div class="value up">${(s.model_accuracy * 100).toFixed(1)}%</div>
      <div class="delta">+${deltaAcc} pts vs baseline</div>
    </div>
    <div class="stat-tile">
      <div class="label">Baseline accuracy</div>
      <div class="value">${(s.baseline_accuracy * 100).toFixed(1)}%</div>
      <div class="delta">season record only</div>
    </div>
    <div class="stat-tile">
      <div class="label">Log loss</div>
      <div class="value">${s.log_loss.toFixed(3)}</div>
      <div class="delta">lower is better</div>
    </div>
    <div class="stat-tile">
      <div class="label">Brier score</div>
      <div class="value">${s.brier_score.toFixed(3)}</div>
      <div class="delta">0.25 = coin flip</div>
    </div>
    <div class="stat-tile">
      <div class="label">Features used</div>
      <div class="value" style="font-size:0.95rem; line-height:1.3;">${s.features.map(f => f.replace('_diff','')).join(' + ')}</div>
      <div class="delta">won a ${Object.keys(s.ablation).length}-way ablation</div>
    </div>`;
}

let PICK_ACC_DATA = {};
async function toggleGameDetail(pk) {
  const row = document.getElementById('gd-' + pk);
  if (!row.hidden) { row.hidden = true; return; }
  row.hidden = false;
  const body = document.getElementById('gd-body-' + pk);
  if (body.dataset.loaded) return;
  const g = (PICK_ACC_DATA.games || []).find(x => x.game_pk === pk);
  body.innerHTML = 'Loading pitchers\u2026';
  let names = {};
  try {
    const res = await fetch('/api/game_pitchers/' + pk);
    if (res.ok) names = await res.json();
  } catch (e) {}
  const side = (label, team, name, era, rec) => `<div style="flex:1; min-width:200px;">
      <div style="font-weight:600;">${team} <span class="count">(${label})</span></div>
      <div>Record entering game: <b>${rec || '\u2013'}</b></div>
      <div>Starter: <b>${name || 'not available'}</b></div>
      <div>Starter ERA (season, before this game): <b>${era.toFixed(2)}</b></div>
    </div>`;
  body.innerHTML = `<div style="display:flex; gap:24px; flex-wrap:wrap; padding:8px 0;">
    ${side('away', g.away_name, names.away, g.away_era, g.away_record)}
    ${side('home', g.home_name, names.home, g.home_era, g.home_record)}
  </div>`;
  body.dataset.loaded = '1';
}

function renderPickAccuracy(d) {
  PICK_ACC_DATA = d || {};
  const card = document.getElementById('pickAccCard');
  const subtitle = document.getElementById('pickAccSubtitle');
  if (!d || !d.available) {
    subtitle.textContent = '';
    card.innerHTML = `<div class="empty-state">${d && d.reason ? d.reason : 'Not available yet.'}</div>`;
    return;
  }
  subtitle.textContent = `\\u2014 ${d.date_range[0]} to ${d.date_range[1]}, updates daily`;
  const pct = (d.top_accuracy * 100).toFixed(1);
  const rows = d.by_day.map(day => {
    const dayPct = day.top_total ? (100 * day.top_correct / day.top_total).toFixed(0) : '\\u2013';
    return `<tr>
      <td>${day.date}</td>
      <td>${day.top_correct}/${day.top_total} (${dayPct}%)</td>
      <td>${day.overall_correct}/${day.overall_total}</td>
    </tr>`;
  }).join('');
  card.innerHTML = `
    <div class="stat-strip">
      <div class="stat-tile">
        <div class="label">Top ${d.top_n} picks/day</div>
        <div class="value up">${pct}%</div>
        <div class="delta">${d.top_correct}/${d.top_total} over ${d.window_days} days</div>
      </div>
      <div class="stat-tile">
        <div class="label">All games (same window)</div>
        <div class="value">${(d.overall_accuracy * 100).toFixed(1)}%</div>
        <div class="delta">${d.overall_correct}/${d.overall_total}, for comparison</div>
      </div>
      <div class="stat-tile">
        <div class="label">Feature set used</div>
        <div class="value" style="font-size:0.95rem; line-height:1.3;">${d.feature_set}</div>
        <div class="delta">trained on games before ${d.train_cutoff}</div>
      </div>
    </div>
    <table class="stats-table">
      <thead><tr><th>Date</th><th>Top ${d.top_n} picks</th><th>All games that day</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
    <details style="margin-top:14px;" open>
      <summary style="cursor:pointer; font-weight:600;">Every game, scores and our pick (\\u2605 = one of that day's top ${d.top_n})</summary>
      <div style="max-height:420px; overflow-y:auto;">
        <table class="stats-table">
          <thead><tr><th>Date</th><th>Game</th><th>Final</th><th>Our pick</th><th>Result</th></tr></thead>
          <tbody>${(d.games || []).map(g => `<tr class="game-row" style="cursor:pointer;" onclick="toggleGameDetail(${g.game_pk})">
            <td>${g.date}</td>
            <td>${g.away_name} @ ${g.home_name}</td>
            <td>${g.away_score}\u2013${g.home_score}</td>
            <td>${g.is_top_pick ? '\u2605 ' : ''}${g.pick} (${(g.pick_prob * 100).toFixed(0)}%)</td>
            <td style="color:${g.correct ? 'var(--good)' : 'var(--bad, #d9534f)'}; font-weight:600;">${g.correct ? '\u2713 Hit' : '\u2717 Miss'}</td>
          </tr>
          <tr id="gd-${g.game_pk}" hidden><td colspan="5" id="gd-body-${g.game_pk}"></td></tr>`).join('')}</tbody>
        </table>
      </div>
    </details>
    <p class="no-data" style="margin-top:10px;">Honest out-of-sample check: trained once on everything before
      ${d.train_cutoff}, then graded against real outcomes for each day above -- never retrained on the
      games being graded. Small daily samples (2-3 picks) mean single-day swings are normal noise, not a trend.</p>`;
}

function splitLine(split) {
  if (!split || (!split.home && !split.away)) return '';
  return `H ${split.home || '\\u2013'} &middot; A ${split.away || '\\u2013'}`;
}

function gameCardHTML(g) {
  const homeColor = teamColor(g.home_team_id), awayColor = teamColor(g.away_team_id);
  if (!g.available) {
    return `<div class="game-card" onclick="openGame(${g.game_pk})">
      <div class="accent-edge" style="background:${awayColor}"></div>
      <div class="card-date">${g.date}</div>
      <div class="team-row"><div class="team-id"><img src="${logoUrl(g.away_team_id)}" onerror="this.style.visibility='hidden'">
        <div class="names"><div class="name">${g.away_name}</div><div class="record">${g.away_record || ''}</div>
        <div class="split">${splitLine(g.away_split)}</div></div></div></div>
      <div class="at-sign">@</div>
      <div class="team-row"><div class="team-id"><img src="${logoUrl(g.home_team_id)}" onerror="this.style.visibility='hidden'">
        <div class="names"><div class="name">${g.home_name}</div><div class="record">${g.home_record || ''}</div>
        <div class="split">${splitLine(g.home_split)}</div></div></div></div>
      <div class="card-nodata" style="margin-top:10px;">${g.reason}</div>
    </div>`;
  }
  const homePct = g.home_win_prob * 100;
  const edgeColor = g.home_win_prob >= 0.5 ? homeColor : awayColor;
  return `<div class="game-card" onclick="openGame(${g.game_pk})">
    <div class="accent-edge" style="background:${edgeColor}"></div>
    <div class="card-date">${g.date === new Date().toISOString().slice(0,10) ? 'Today' : g.date}</div>
    <div class="team-row">
      <div class="team-id"><img src="${logoUrl(g.away_team_id)}" onerror="this.style.visibility='hidden'">
        <div class="names"><div class="name">${g.away_name}</div><div class="record">${g.away_record || ''}</div>
        <div class="split">${splitLine(g.away_split)}</div></div></div>
      <div class="prob">${fmtPct(1 - g.home_win_prob)}</div>
    </div>
    <div class="mini-bar"><div class="fill" style="width:${(100-homePct).toFixed(1)}%; background:${awayColor}"></div><div class="fill" style="width:${homePct.toFixed(1)}%; background:${homeColor}"></div></div>
    <div class="team-row">
      <div class="team-id"><img src="${logoUrl(g.home_team_id)}" onerror="this.style.visibility='hidden'">
        <div class="names"><div class="name">${g.home_name}</div><div class="record">${g.home_record || ''}</div>
        <div class="split">${splitLine(g.home_split)}</div></div></div>
      <div class="prob">${fmtPct(g.home_win_prob)}</div>
    </div>
    <div class="card-why" style="margin-top:10px;">${g.summary}</div>
  </div>`;
}

function categorize(game, today) {
  if (/postponed/i.test(game.status)) return 'Postponed \\u2014 no makeup date yet';
  if (game.date === today) return 'Today';
  const d = new Date(game.date), t = new Date(today);
  const days = (d - t) / 86400000;
  if (days > 0 && days <= 7) return 'This week';
  if (days > 7) return 'Later this season';
  return 'Other';
}

let ALL_GAMES = [];
let TODAY_DATE = '';
let selectedDate = '';

function renderGameGrid(date) {
  const dayGames = ALL_GAMES.filter(g => g.date === date && !/postponed/i.test(g.status || ''));
  document.getElementById('gamesTitle').innerHTML =
    (date === TODAY_DATE ? "Today's games" : `Games for ${date}`) + ' <span class="count" id="todayCount"></span>';
  document.getElementById('todayCount').textContent = dayGames.length ? `\\u2014 ${dayGames.length} games` : '';
  const grid = document.getElementById('todayGrid');
  grid.innerHTML = dayGames.length
    ? dayGames.sort((a,b) => (b.home_win_prob||0) - (a.home_win_prob||0)).map(gameCardHTML).join('')
    : `<div class="empty-state">No games scheduled for ${date} (or none announced/predictable yet).</div>`;
}

function changeDate(deltaDays) {
  const d = new Date(selectedDate + 'T00:00:00');
  d.setDate(d.getDate() + deltaDays);
  selectedDate = d.toISOString().slice(0, 10);
  document.getElementById('dateInput').value = selectedDate;
  renderGameGrid(selectedDate);
}

function goToToday() {
  selectedDate = TODAY_DATE;
  document.getElementById('dateInput').value = TODAY_DATE;
  renderGameGrid(selectedDate);
}

async function loadGames() {
  const res = await fetch('/api/games');
  const { today, games, team_colors } = await res.json();
  TEAM_COLORS = team_colors;
  ALL_GAMES = games;
  TODAY_DATE = today;
  selectedDate = today;
  document.getElementById('dateInput').value = today;
  renderGameGrid(selectedDate);

  document.getElementById('datePrevBtn').addEventListener('click', () => changeDate(-1));
  document.getElementById('dateNextBtn').addEventListener('click', () => changeDate(1));
  document.getElementById('dateTodayBtn').addEventListener('click', goToToday);
  document.getElementById('dateInput').addEventListener('change', e => {
    selectedDate = e.target.value;
    renderGameGrid(selectedDate);
  });

  const select = document.getElementById('gameSelect');
  select.innerHTML = '';
  const groups = {};
  games.forEach(g => { const cat = categorize(g, today); (groups[cat] = groups[cat] || []).push(g); });
  const order = ['Today', 'This week', 'Later this season', 'Postponed \\u2014 no makeup date yet', 'Other'];
  order.filter(cat => groups[cat]).forEach(cat => {
    const optgroup = document.createElement('optgroup');
    optgroup.label = cat;
    groups[cat].forEach(g => {
      const opt = document.createElement('option');
      opt.value = g.game_pk;
      opt.textContent = `${g.date} \\u2014 ${g.matchup}`;
      optgroup.appendChild(opt);
    });
    select.appendChild(optgroup);
  });
  document.getElementById('askBtn').disabled = games.length === 0;
}

async function loadStats() {
  const res = await fetch('/api/stats');
  renderStats(await res.json());
}

async function loadPickAccuracy(retriesLeft = 6) {
  const res = await fetch('/api/pick_accuracy');
  const data = await res.json();
  renderPickAccuracy(data);
  if (!data.available && retriesLeft > 0) {
    setTimeout(() => loadPickAccuracy(retriesLeft - 1), 15000);
  }
}

async function ask(explicitGamePk) {
  const select = document.getElementById('gameSelect');
  const gamePk = explicitGamePk !== undefined ? explicitGamePk : select.value;
  if (explicitGamePk !== undefined) select.value = explicitGamePk;

  const btn = document.getElementById('askBtn');
  btn.disabled = true;
  btn.textContent = 'Asking\\u2026';
  const res = await fetch(`/api/predict/${gamePk}`);
  const data = await res.json();
  const box = document.getElementById('answer');
  box.classList.remove('show');

  if (!data.available) {
    box.innerHTML = `<div class="result-card">
      <div class="result-matchup">${data.matchup} &middot; ${data.date}</div>
      <div class="no-data">${data.reason}</div>
    </div>`;
  } else {
    const homePct = data.home_win_prob * 100;
    const favoredPct = data.home_win_prob >= 0.5 ? homePct : 100 - homePct;
    const hp = data.home_pitcher, ap = data.away_pitcher;
    box.innerHTML = `<div class="result-card">
      <div class="result-matchup">${data.matchup} &middot; ${data.date}</div>
      <div class="result-headline">${data.favored_team} <span class="pct">${favoredPct.toFixed(1)}%</span></div>
      <div class="bar"><div class="fill" style="width:${homePct.toFixed(1)}%"></div></div>
      <div class="bar-labels"><span>${data.home_name} ${fmtPct(data.home_win_prob)}</span>
        <span>${data.away_name} ${fmtPct(1 - data.home_win_prob)}</span></div>
      <div class="why">${data.summary}</div>
      <table class="stats-table">
        <tr><th></th><th>${data.home_name}</th><th>${data.away_name}</th></tr>
        <tr><td>Record</td><td>${data.home_record || '\\u2013'}</td><td>${data.away_record || '\\u2013'}</td></tr>
        <tr><td>Home record</td><td>${(data.home_split && data.home_split.home) || '\\u2013'}</td><td>${(data.away_split && data.away_split.home) || '\\u2013'}</td></tr>
        <tr><td>Away record</td><td>${(data.home_split && data.home_split.away) || '\\u2013'}</td><td>${(data.away_split && data.away_split.away) || '\\u2013'}</td></tr>
        <tr><td>Season win%</td><td>${fmtNum(data.stats.home_win_pct, 3)}</td><td>${fmtNum(data.stats.away_win_pct, 3)}</td></tr>
        <tr><td>Pythagorean win%</td><td>${fmtNum(data.stats.home_pyth_pct, 3)}</td><td>${fmtNum(data.stats.away_pyth_pct, 3)}</td></tr>
        ${hp && ap ? `<tr><td>Starter</td><td>${hp.name} (${data.stats.home_hand || '?'})</td><td>${ap.name} (${data.stats.away_hand || '?'})</td></tr>` : ''}
        <tr><td>Starter ERA</td><td>${fmtNum(data.stats.home_era, 2)}</td><td>${fmtNum(data.stats.away_era, 2)}</td></tr>
        <tr><td>Starter FIP</td><td>${fmtNum(data.stats.home_fip, 2)}</td><td>${fmtNum(data.stats.away_fip, 2)}</td></tr>
        ${hp && ap ? `<tr><td>Starter W-L</td><td>${hp.wins}-${hp.losses}</td><td>${ap.wins}-${ap.losses}</td></tr>` : ''}
        ${hp && ap ? `<tr><td>WHIP</td><td>${hp.whip.toFixed(2)}</td><td>${ap.whip.toFixed(2)}</td></tr>` : ''}
        ${hp && ap ? `<tr><td>Strikeouts</td><td>${hp.strikeouts}</td><td>${ap.strikeouts}</td></tr>` : ''}
        ${hp && ap ? `<tr><td>Innings pitched</td><td>${hp.innings_pitched}</td><td>${ap.innings_pitched}</td></tr>` : ''}
        <tr><td>Team OPS</td><td>${fmtNum(data.stats.home_ops, 3)}</td><td>${fmtNum(data.stats.away_ops, 3)}</td></tr>
        <tr><td>OPS vs opp. hand</td><td>${fmtNum(data.stats.home_ops_vs_hand, 3)}</td><td>${fmtNum(data.stats.away_ops_vs_hand, 3)}</td></tr>
        <tr><td>Bullpen fatigue (last 3)</td><td>${fmtNum(data.stats.home_bullpen_fatigue, 2)} IP</td><td>${fmtNum(data.stats.away_bullpen_fatigue, 2)} IP</td></tr>
      </table>
    </div>`;
  }
  requestAnimationFrame(() => box.classList.add('show'));
  btn.disabled = false;
  btn.textContent = 'Ask the model';
}

function openGame(gamePk) {
  const explorer = document.querySelector('details.explorer');
  explorer.open = true;
  ask(gamePk);
  explorer.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

let teamsLoaded = false;
let livePollHandle = null;

function showPage(name) {
  document.getElementById('page-predictions').style.display = name === 'predictions' ? '' : 'none';
  document.getElementById('page-teams').style.display = name === 'teams' ? '' : 'none';
  document.getElementById('page-live').style.display = name === 'live' ? '' : 'none';
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.toggle('active', b.dataset.page === name));
  if (name === 'teams' && !teamsLoaded) { teamsLoaded = true; loadTeams(); }

  if (name === 'live') {
    loadLive();
    if (!livePollHandle) livePollHandle = setInterval(loadLive, 20000);
  } else if (livePollHandle) {
    clearInterval(livePollHandle);
    livePollHandle = null;
  }
}

async function loadLive() {
  const res = await fetch('/api/live');
  const { date, games } = await res.json();
  document.getElementById('liveUpdated').textContent =
    `\\u2014 ${date}, updated ${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`;
  const grid = document.getElementById('liveGrid');
  if (!games.length) {
    grid.innerHTML = '<div class="empty-state">No games today.</div>';
    return;
  }
  grid.innerHTML = games.map(g => {
    const isLive = g.abstract_state === 'Live';
    const isFinal = g.abstract_state === 'Final';
    let statusHtml;
    if (isLive) {
      statusHtml = `<span class="live-badge"><span class="live-dot"></span>Live</span>
        <span class="live-status">${g.inning_state || ''} ${g.inning_ordinal || ''}</span>`;
    } else if (isFinal) {
      statusHtml = `<span class="live-status">Final</span>`;
    } else {
      statusHtml = `<span class="live-status">${g.status}</span>`;
    }
    const awayBatting = isLive && g.is_top_inning;
    const homeBatting = isLive && !g.is_top_inning;
    const score = (s) => (s === null || s === undefined) ? '' : s;
    return `<div class="live-card">
      ${statusHtml}
      <div class="live-team-row ${awayBatting ? 'batting' : ''}">
        <div class="lt-name"><img src="${logoUrl(g.away_team_id)}" onerror="this.style.visibility='hidden'">${g.away_name}</div>
        <div class="lt-score">${score(g.away_score)}</div>
      </div>
      <div class="live-team-row ${homeBatting ? 'batting' : ''}">
        <div class="lt-name"><img src="${logoUrl(g.home_team_id)}" onerror="this.style.visibility='hidden'">${g.home_name}</div>
        <div class="lt-score">${score(g.home_score)}</div>
      </div>
    </div>`;
  }).join('');
}

function setPickQuery(q) {
  document.getElementById('pickQuery').value = q;
  askPicks();
}

async function askPicks() {
  const input = document.getElementById('pickQuery');
  const query = input.value.trim();
  if (!query) return;
  const btn = document.getElementById('pickAskBtn');
  btn.disabled = true;
  btn.textContent = 'Thinking\\u2026';
  const res = await fetch('/api/ask', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ query }),
  });
  const data = await res.json();
  const box = document.getElementById('pickAnswer');
  if (!data.picks || !data.picks.length) {
    box.innerHTML = `<div class="pick-message">${data.message || 'No picks found.'}</div>`;
  } else if (data.mode === 'prop') {
    box.innerHTML = `<div class="pick-message">${data.message}</div>` +
      data.picks.map((p, i) => `
        <div class="pick-row">
          <div class="pick-rank">${i + 1}</div>
          <div class="pick-info">
            <div class="pick-team">${p.player} <span style="color:var(--text-faint); font-weight:400;">(${p.team})</span></div>
            <div class="pick-matchup">${p.detail}</div>
          </div>
          <div class="pick-prob">${(p.probability * 100).toFixed(1)}%</div>
        </div>`).join('');
  } else {
    box.innerHTML = `<div class="pick-message">${data.message}</div>` +
      data.picks.map((p, i) => `
        <div class="pick-row">
          <div class="pick-rank">${i + 1}</div>
          <div class="pick-info">
            <div class="pick-team">${p.pick}</div>
            <div class="pick-matchup">${p.matchup} &middot; ${p.date}</div>
          </div>
          <div class="pick-prob">${(p.probability * 100).toFixed(1)}%</div>
        </div>`).join('');
  }
  btn.disabled = false;
  btn.textContent = 'Ask';
}

document.getElementById('pickAskBtn').addEventListener('click', askPicks);
document.getElementById('pickQuery').addEventListener('keydown', e => { if (e.key === 'Enter') askPicks(); });

async function loadTeams() {
  const res = await fetch('/api/teams');
  const teams = await res.json();
  if (teams.length) document.getElementById('teamsSeasonLabel').textContent = `\\u2014 ${teams[0].season} season`;
  const grid = document.getElementById('teamGrid');
  grid.innerHTML = teams.map(t => `
    <div class="team-tile" id="tile-${t.team.team_id}" onclick="showTeam(${t.team.team_id})">
      <img src="${logoUrl(t.team.team_id)}" onerror="this.style.visibility='hidden'">
      <div class="name">${t.team.name}</div>
      <div class="record">${t.record.wins}-${t.record.losses}</div>
    </div>`).join('');
}

async function showTeam(teamId) {
  document.querySelectorAll('.team-tile').forEach(el => el.classList.remove('selected'));
  const tile = document.getElementById(`tile-${teamId}`);
  if (tile) tile.classList.add('selected');

  const [teamRes, rosterRes] = await Promise.all([
    fetch(`/api/team/${teamId}`), fetch(`/api/team/${teamId}/roster`),
  ]);
  const data = await teamRes.json();
  const roster = await rosterRes.json();
  const detail = document.getElementById('teamDetail');

  const rows = data.games.map(g => {
    const oppLine = `<img src="${logoUrl(g.opponent_id)}" onerror="this.style.visibility='hidden'">
      <span class="vs">${g.is_home ? 'vs' : '@'}</span> ${g.opponent_name}`;
    const scoreHtml = g.status === 'Final'
      ? `<span class="${g.result === 'W' ? 'badge-w' : 'badge-l'}">${g.result}</span> ${g.team_score}-${g.opp_score}`
      : `<span style="color:var(--text-faint); font-size:0.78rem;">${g.status}</span>`;
    return `<div class="game-row">
      <div class="gr-date">${g.date}</div>
      <div class="gr-opp">${oppLine}</div>
      <div class="gr-score">${scoreHtml}</div>
    </div>`;
  }).join('');

  const pill = p => `<button class="roster-pill" id="player-${p.player_id}" onclick="showPlayer(${p.player_id})">${p.name}</button>`;

  detail.innerHTML = `
    <div class="team-detail-header">
      <img src="${logoUrl(data.team.team_id)}" onerror="this.style.visibility='hidden'">
      <div>
        <div class="name">${data.team.name}</div>
        <div class="record">${data.record.wins}-${data.record.losses}
          (${(data.record.win_pct * 100).toFixed(1)}%) &middot; ${data.season} season</div>
      </div>
    </div>
    ${rows || '<div class="empty-state">No games found for this team this season.</div>'}
    <div class="roster-section">
      <h4>Batters (${roster.batters.length}) &middot; click for stats</h4>
      <div class="roster-list">${roster.batters.map(pill).join('') || '<span class="empty-state">No batters on active roster.</span>'}</div>
      <h4>Pitchers (${roster.pitchers.length}) &middot; click for stats</h4>
      <div class="roster-list">${roster.pitchers.map(pill).join('') || '<span class="empty-state">No pitchers on active roster.</span>'}</div>
      <div class="player-detail" id="playerDetail"></div>
    </div>`;
  detail.style.display = 'block';
  detail.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function statRow(label, value, digits) {
  if (value === null || value === undefined) return `<div class="player-stat-row"><span>${label}</span><span>&#8211;</span></div>`;
  const shown = (typeof value === 'number' && digits !== undefined) ? value.toFixed(digits) : value;
  return `<div class="player-stat-row"><span>${label}</span><span>${shown}</span></div>`;
}

function battingStatsHtml(s) {
  if (!s) return '<div class="empty-state">No data.</div>';
  return statRow('Games', s.games ?? s.games_played) + statRow('AVG', s.avg, 3) + statRow('OBP', s.obp, 3) +
    statRow('SLG', s.slg, 3) + statRow('OPS', s.ops, 3) + statRow('Hits', s.hits) +
    statRow('Total bases', s.total_bases) + statRow('Home runs', s.home_runs) + statRow('RBI', s.rbi) +
    statRow('Strikeouts', s.strikeouts) + statRow('Walks', s.walks) + statRow('Stolen bases', s.stolen_bases);
}

function pitchingStatsHtml(s) {
  if (!s) return '<div class="empty-state">No data.</div>';
  return statRow('Games', s.games ?? s.games_played) + statRow('Innings pitched', s.innings_pitched, 1) +
    statRow('ERA', s.era, 2) + statRow('WHIP', s.whip, 2) + statRow('Strikeouts', s.strikeouts) +
    statRow('Walks', s.walks) + statRow('Home runs allowed', s.home_runs) +
    (s.wins !== undefined ? statRow('W-L', `${s.wins}-${s.losses}`) : '');
}

async function showPlayer(playerId) {
  document.querySelectorAll('.roster-pill').forEach(el => el.classList.remove('selected'));
  const pillEl = document.getElementById(`player-${playerId}`);
  if (pillEl) pillEl.classList.add('selected');

  const box = document.getElementById('playerDetail');
  box.style.display = 'block';
  box.innerHTML = '<div class="empty-state">Loading&hellip;</div>';

  let data;
  try {
    const res = await fetch(`/api/player/${playerId}`);
    data = await res.json();
  } catch (e) {
    box.innerHTML = '<div class="empty-state">Request failed -- click the player again to retry.</div>';
    return;
  }
  if (data.error) {
    box.innerHTML = `<div class="empty-state">${data.error}</div>`;
    return;
  }
  const statsHtml = data.is_pitcher ? pitchingStatsHtml : battingStatsHtml;
  box.innerHTML = `
    <div class="name">${data.name} ${data.is_pitcher ? '(Pitcher)' : ''}</div>
    <div class="player-stat-cols">
      <div class="player-stat-col"><h5>Season average</h5>${statsHtml(data.season)}</div>
      <div class="player-stat-col"><h5>Last 10 games</h5>${statsHtml(data.last10)}</div>
    </div>`;
  box.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

document.getElementById('askBtn').addEventListener('click', () => ask());
loadStats();
loadPickAccuracy();
loadGames();
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(INDEX_HTML)


def load_upcoming(db_path):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM upcoming_games", conn)
    conn.close()
    return df.sort_values("official_date").reset_index(drop=True)


def load_real_games(db_path):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM real_games", conn)
    conn.close()
    return df


def pmap(fn, items, workers=8):
    """Run fn over items concurrently, results in input order. The MLB API calls that
    dominate startup are independent and I/O-bound, so a small thread pool (kept modest --
    it's an unofficial API) cuts them from a long sequential line to a fraction of the time."""
    items = list(items)
    if not items:
        return []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))


def cached_evaluate(db):
    """evaluate() re-runs the whole feature ablation (~30-60s). Its result only changes
    when the data does, so cache it next to the db keyed on the newest game date + row
    count -- a same-day restart reloads it instantly, and the daily ingest naturally
    invalidates it (new games -> new key -> retrain once)."""
    import pickle
    conn = sqlite3.connect(db)
    key = conn.execute("SELECT MAX(official_date), COUNT(*) FROM real_games").fetchone()
    conn.close()
    key = (tuple(key), tuple(sorted(FEATURE_SETS)))
    path = os.path.join(os.path.dirname(os.path.abspath(db)), "model_cache.pkl")
    try:
        with open(path, "rb") as f:
            cached = pickle.load(f)
        if cached.get("key") == key:
            print("Reusing cached trained model (data unchanged since it was trained).")
            return cached["model"], None, cached["stats"]
    except Exception:
        pass
    model, df, stats = evaluate(db)
    try:
        with open(path, "wb") as f:
            pickle.dump({"key": key, "model": model, "stats": stats}, f)
    except Exception as e:
        print(f"Could not write model cache (continuing): {e}")
    return model, df, stats


def compute_live_bullpen_fatigue_all(teams, season_games):
    """Live counterpart to ingest's point-in-time bullpen fatigue: each team's average
    relief innings over their last 3 completed games this season. Boxscore calls are
    cached by game_pk since two teams sharing a game only need it fetched once."""
    games_by_team = {}
    for _, g in season_games.sort_values("official_date").iterrows():
        games_by_team.setdefault(g["home_team_id"], []).append(g)
        games_by_team.setdefault(g["away_team_id"], []).append(g)

    # Fetch every distinct boxscore needed up front, concurrently.
    needed = sorted({g["game_pk"] for t in teams for g in games_by_team.get(t["team_id"], [])[-3:]})
    boxscore_cache = dict(zip(needed, pmap(fetch_game_bullpen_ip, needed)))
    result = {}
    for t in teams:
        tid = t["team_id"]
        recent = games_by_team.get(tid, [])[-3:]
        total, n = 0.0, 0
        for g in recent:
            pk = g["game_pk"]
            side = "home" if g["home_team_id"] == tid else "away"
            ip = boxscore_cache[pk].get(side)
            if ip is not None:
                total += ip
                n += 1
        result[tid] = (total / n) if n else None
    return result


def load_rosters(teams):
    rosters = dict(zip([t["team_id"] for t in teams],
                       pmap(lambda t: fetch_team_roster(t["team_id"]), teams)))
    player_index = {}
    for tid, roster in rosters.items():
        for p in roster:
            player_index[p["player_id"]] = {"name": p["name"], "is_pitcher": p["is_pitcher"], "team_id": tid}
    return rosters, player_index


def refresh_rosters_loop(teams, interval_seconds=7 * 24 * 3600):
    """Runs for as long as the server stays up -- rosters change often enough (call-ups,
    trades, injuries) that a once-at-startup fetch would go stale on a long-running
    instance. Most usage restarts the app to refresh other data anyway, which also
    refreshes rosters; this just covers the case where it's left running."""
    while True:
        time.sleep(interval_seconds)
        try:
            print("Refreshing active rosters (weekly)...")
            rosters, player_index = load_rosters(teams)
            STATE["rosters"] = rosters
            STATE["player_index"] = player_index
            STATE["rosters_updated"] = datetime.datetime.now().isoformat()
        except Exception as e:
            print(f"Roster refresh failed (will retry next cycle): {e}")


def apply_live_starters():
    """Live-refresh pass: pulls current probable-pitcher/lineup status straight from the
    API for the near-term dates in STATE["upcoming"] (not the DB, which is only as fresh
    as the last full ingest) and updates STATE in place. Starters are usually announced
    the day before but not necessarily by the time the last ingest ran, so without this a
    game can sit as "unavailable" for hours after its starter is actually known. Only ever
    writes CONFIRMED data pulled from the API (probable pitcher, confirmed lineup) -- never
    a guess. Returns True if anything changed (so the caller only logs when there's real news).

    Scoped to today..+3 days -- upcoming_games can also hold long-stale rows (old
    Postponed/In-Progress games that never got cleaned up across re-ingests, sometimes
    spanning multiple past seasons), and starters/lineups are only ever meaningfully "not
    yet known" within a few days of the game, so checking every distinct date in that
    table would mean dozens of pointless API calls every cycle for dates years in the past.
    """
    upcoming = STATE["upcoming"]
    today = datetime.date.today()
    near_term_dates = {(today + datetime.timedelta(days=d)).isoformat() for d in range(0, 4)}
    dates_to_check = sorted(near_term_dates & set(upcoming["official_date"]))
    changed_any = False
    for date in dates_to_check:
        try:
            live_games = fetch_lineups_for_date(date)
        except Exception as e:
            print(f"  live starter check failed for {date} (will retry next cycle): {e}")
            continue
        for lg in live_games:
            gpk = lg["game_pk"]
            row_mask = upcoming["game_pk"] == gpk
            if not row_mask.any():
                continue  # not a game we're tracking (e.g. already dropped as Final)

            # Lineup/abstract-state is cheap to keep current regardless of whether the
            # pitcher itself changed -- merged onto every prediction at serve time.
            STATE["lineup_status"][gpk] = {"has_lineup": lg["has_lineup"],
                                            "abstract_state": lg["abstract_state"]}

            pitcher_changed = False
            for side in ("home", "away"):
                pid = lg[f"{side}_probable_pitcher_id"]
                if not pid:
                    continue
                current = upcoming.loc[row_mask, f"{side}_probable_pitcher_id"].iloc[0]
                if pd.isna(current) or int(current) != int(pid):
                    upcoming.loc[row_mask, f"{side}_probable_pitcher_id"] = pid
                    pitcher_changed = True
                if pid not in STATE["pitcher_cache"]:
                    STATE["pitcher_cache"][pid] = fetch_pitcher_stats(int(pid), STATE["season"])
                    fetch_pitcher_hand(int(pid), STATE["pitcher_hand_cache"])
                    pitcher_changed = True

            if pitcher_changed:
                changed_any = True
                fresh_row = upcoming.loc[row_mask].iloc[0]
                STATE["predictions"][gpk] = build_prediction(fresh_row)
    return changed_any


def refresh_predictions_loop(interval_seconds=900):
    """Checks for newly-announced probable starters / newly-posted lineups every 15 min
    while the server stays up, so a prediction that was "unavailable" at startup because
    a starter wasn't named yet flips to a real prediction automatically, without a restart."""
    while True:
        time.sleep(interval_seconds)
        try:
            if apply_live_starters():
                print("Live check: newly-announced starter(s) or posted lineup(s) -- predictions updated.")
        except Exception as e:
            print(f"Live starter refresh failed (will retry next cycle): {e}")


def win_driver_analysis_loop(db_path, interval_hours=24):
    """Runs the feature-ablation history log (analyze_win_drivers.py) in the background
    for as long as the server stays up -- re-checks which factors are most consistently
    associated with a win as more games complete, and tests a couple of new candidate
    signals (rest days, win/loss streak length) against the current best. Purely a
    logging/research pass into the model_history table -- never changes the deployed
    model on its own."""
    while True:
        try:
            run_win_driver_analysis(db_path)
        except Exception as e:
            print(f"Win-driver analysis run failed (will retry next cycle): {e}")
        time.sleep(interval_hours * 3600)


def pick_accuracy_loop(db_path, interval_hours=24):
    """Recomputes the rolling top-3-picks-per-day accuracy (pick_accuracy_tracker.py)
    once a day -- the window and its train cutoff both roll forward with it, so the UI
    number always reflects the most recently completed 14 days, not a one-time snapshot."""
    while True:
        try:
            print("Computing rolling pick accuracy (last 14 days)...")
            STATE["pick_accuracy"] = compute_rolling_pick_accuracy(db_path)
        except Exception as e:
            print(f"Pick-accuracy tracking run failed (will retry next cycle): {e}")
        time.sleep(interval_hours * 3600)


def init_state(db, season):
    """Build (or rebuild) everything the site serves from: trains the model, pulls live
    standings/rosters/starters, precomputes predictions. Assigns into STATE key by key,
    so a rebuild after the daily ingest swaps values in without taking the site down."""
    global _TEAMS
    # Model training is CPU-bound and everything below is network-bound, so run them at
    # the same time instead of one after the other.
    print("Training model on completed games (in the background while data loads)...")
    train_pool = ThreadPoolExecutor(max_workers=1)
    train_future = train_pool.submit(cached_evaluate, db)

    print(f"\nFetching current standings for {season}...")
    standings = fetch_standings(season)

    teams = fetch_teams()
    print(f"Fetching team offense (OPS overall + vs L/R) for {len(teams)} teams...")
    team_offense = dict(zip([t["team_id"] for t in teams],
                            pmap(lambda t: fetch_team_offense_live(t["team_id"], season), teams)))

    print("Loading this season's completed games...")
    real_games = load_real_games(db)
    season_games = real_games[real_games["season"] == season] if "season" in real_games.columns \
        else real_games

    print(f"Fetching bullpen fatigue (last 3 games) for {len(teams)} teams...")
    bullpen_fatigue = compute_live_bullpen_fatigue_all(teams, season_games)

    print(f"Computing team form (rest days, streak, scoring trend) for {len(teams)} teams...")
    team_form = compute_live_form_all(teams, season_games)

    print(f"Fetching active rosters for {len(teams)} teams...")
    rosters, player_index = load_rosters(teams)

    print("Computing league-wide rates (AVG/HR/K/BB -- for prop matchup adjustment)...")
    league_rates = fetch_league_rates(season, [t["team_id"] for t in teams])
    print(f"    -> {league_rates}")

    upcoming = load_upcoming(db)
    # upcoming_games accumulates stale rows across re-ingests -- old Postponed/In-Progress
    # games (sometimes from a past season) that never got a real makeup date and were never
    # cleaned out, since the merge-by-season write in ingest_mlb_stats.py only replaces rows
    # for seasons actually re-pulled. Left unfiltered, those show up as live "predictable"
    # games with a real (meaningless) win probability. Keep only a near-term window --
    # a few days back (covers a genuinely pending makeup) through 2 weeks out.
    window_start = (datetime.date.today() - datetime.timedelta(days=3)).isoformat()
    window_end = (datetime.date.today() + datetime.timedelta(days=14)).isoformat()
    n_before = len(upcoming)
    upcoming = upcoming[(upcoming["official_date"] >= window_start) &
                         (upcoming["official_date"] <= window_end)].reset_index(drop=True)
    print(f"Filtered upcoming_games {n_before} -> {len(upcoming)} rows "
          f"(kept {window_start}..{window_end}, dropped stale/far-future rows)")

    print(f"Fetching starter stats for {len(upcoming)} upcoming games...")
    pitcher_cache = {}
    pitcher_hand_cache = {}
    probable_ids = pd.concat([upcoming["home_probable_pitcher_id"], upcoming["away_probable_pitcher_id"]]).dropna().unique()
    def _load_pitcher(pid):
        return pid, fetch_pitcher_stats(int(pid), season), fetch_pitcher_hand(int(pid), {})
    for pid, stats_row, hand in pmap(_load_pitcher, probable_ids):
        pitcher_cache[pid] = stats_row
        pitcher_hand_cache[int(pid)] = hand

    model, _, stats = train_future.result()
    train_pool.shutdown(wait=False)

    STATE["model"] = model
    STATE["standings"] = standings
    STATE["team_offense"] = team_offense
    STATE["bullpen_fatigue"] = bullpen_fatigue
    STATE["team_form"] = team_form
    STATE["rosters"] = rosters
    STATE["player_index"] = player_index
    STATE["rosters_updated"] = datetime.datetime.now().isoformat()
    STATE["league_rates"] = league_rates
    STATE["upcoming"] = upcoming
    STATE["pitcher_cache"] = pitcher_cache
    STATE["pitcher_hand_cache"] = pitcher_hand_cache
    STATE["season"] = season
    STATE["stats"] = stats

    print("Precomputing predictions for all upcoming games...")
    STATE["predictions"] = {int(row["game_pk"]): build_prediction(row) for _, row in upcoming.iterrows()}
    STATE["lineup_status"] = {}

    print("Building per-team schedules for the current season...")
    STATE["team_games"] = build_team_games(teams, season_games, upcoming, season)

    print("Checking for starters/lineups announced since the last ingest...")
    apply_live_starters()

    _TEAMS = teams
    BOOT["stage"] = "ready"
    STATE["ready"] = True


_TEAMS = None
_THREADS_STARTED = False


def start_background_threads(db, season, daily_ingest=False):
    global _THREADS_STARTED
    if _THREADS_STARTED:
        return
    _THREADS_STARTED = True
    threading.Thread(target=refresh_rosters_loop, args=(_TEAMS,), daemon=True).start()
    threading.Thread(target=refresh_predictions_loop, daemon=True).start()
    threading.Thread(target=win_driver_analysis_loop, args=(db,), daemon=True).start()
    STATE["pick_accuracy"] = {"available": False, "reason": "still computing, check back shortly"}
    threading.Thread(target=pick_accuracy_loop, args=(db,), daemon=True).start()
    if daily_ingest:
        threading.Thread(target=daily_ingest_loop, args=(db, season), daemon=True).start()


def daily_ingest_loop(db, season, run_hour_utc=9):
    """Hosted mode: refresh the data once a day (~5am ET, after the last west-coast game
    is final) instead of someone running ingest_mlb_stats.py by hand, then rebuild STATE so
    the site serves the new games. The persistent cache in the db keeps this to ~2 min."""
    from ingest_mlb_stats import build_dataset
    while True:
        now = datetime.datetime.utcnow()
        nxt = now.replace(hour=run_hour_utc, minute=0, second=0, microsecond=0)
        if nxt <= now:
            nxt += datetime.timedelta(days=1)
        time.sleep((nxt - now).total_seconds())
        try:
            today = datetime.date.today()
            print("Daily ingest starting...")
            build_dataset([(f"{season}-03-01", (today + datetime.timedelta(days=14)).isoformat(), season)], db)
            init_state(db, season)
            STATE["pick_accuracy"] = compute_rolling_pick_accuracy(db)
            print("Daily ingest + state rebuild done.")
        except Exception as e:
            print(f"Daily ingest failed (site keeps serving the previous data): {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="mlb_real.db")
    parser.add_argument("--season", type=int, default=2026)
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    init_state(args.db, args.season)
    start_background_threads(args.db, args.season)
    print(f"Ready. Open http://127.0.0.1:{args.port}")
    app.run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
