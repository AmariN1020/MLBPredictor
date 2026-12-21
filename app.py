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
from zoneinfo import ZoneInfo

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
from ingest_mlb_stats import fetch_schedule, POSTSEASON_GAME_TYPES

app = Flask(__name__)

import nfl_site
import nba_site
import ncaab_site
import llm_query
import media_feed
nfl_site.register_nfl_routes(app)
nba_site.register_nba_routes(app)
ncaab_site.register_ncaab_routes(app)


@app.route("/api/media/<sport>")
def api_media(sport):
    """ESPN stories (with pictures) for the home page's lead story and news rail. Cached for a few
    minutes inside media_feed, so this is cheap to call on every page load."""
    if sport not in media_feed.SPORTS:
        return jsonify({"error": "unknown sport"}), 404
    return jsonify(media_feed.get_media(sport))


@app.route("/api/news")
def api_news():
    """The News tab: ESPN + Yahoo Sports, de-duplicated, newest first. ?sport=mlb|nfl|nba|all"""
    sport = request.args.get("sport", "all")
    if sport != "all" and sport not in media_feed.SPORTS:
        return jsonify({"error": "unknown sport"}), 404
    return jsonify(media_feed.get_news(sport))

# Simple HTTP Basic auth on every route (pages and /api/*). The credentials come only from the
# SITE_USER / SITE_PASSWORD env vars -- there is no default, so nothing secret lives in the
# source. If either is missing the site refuses to serve rather than opening up.
SITE_USER = os.environ.get("SITE_USER")
SITE_PASSWORD = os.environ.get("SITE_PASSWORD")


@app.before_request
def require_login():
    _maybe_start_boot()
    if request.path in ("/healthz", "/status"):
        return None
    if not SITE_USER or not SITE_PASSWORD:
        return Response("Login is not configured: set the SITE_USER and SITE_PASSWORD "
                        "environment variables.", 503)
    auth = request.authorization
    if auth and auth.username is not None and auth.password is not None:
        user_ok = hmac.compare_digest(auth.username.encode(), SITE_USER.encode())
        pass_ok = hmac.compare_digest(auth.password.encode(), SITE_PASSWORD.encode())
        if user_ok and pass_ok:
            return None
    return Response("Login required.", 401, {"WWW-Authenticate": 'Basic realm="GametimePicks"'})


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


def todays_date():
    """"Today" for anything meant to match a specific day's real games (today's picks,
    live scores, resolving "today" in a chat query) -- MLB's schedule is organized
    around US Eastern time, not the server's own clock. Render's containers run on UTC,
    so a plain datetime.date.today() silently rolls over to "tomorrow" every evening
    from ~8pm ET onward (exactly the window postseason night games are actually being
    played), which is what was making live scores/today's picks disappear during games.
    Multi-day windows elsewhere in this file don't need this -- a one-day fuzz there is
    harmless -- only an exact single-day lookup like this one actually breaks."""
    return datetime.datetime.now(ZoneInfo("America/New_York")).date()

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


# Team hitting (OPS) tested as the single best signal for postseason games specifically --
# a plain "whichever team has the better season OPS" rule went 58.5% (100/171) across every
# completed 2022-2025 postseason game, honestly cross-validated. The regular-season model
# (pyth_diff + era_diff, trained on regular-season games) applied to the same 171 games
# scored only 50.9% -- barely better than a coin flip -- because a fitted model's learned
# weights/calibration don't transfer to October's different score patterns and small
# samples, while a plain sign check has no calibration to get wrong. Every other factor and
# every weighted combination tried (including a properly cross-validated weight search)
# scored lower than this plain rule. See REAL_DATA_GUIDE.md for the full investigation.
POSTSEASON_OPS_ACCURACY = 0.585


def build_postseason_prediction(g, base, home_ops, away_ops, home_pitcher, away_pitcher,
                                 home_era, away_era, home_fip, away_fip, home_fatigue, away_fatigue,
                                 home_win_pct, away_win_pct, home_pyth_pct, away_pyth_pct,
                                 home_hand, away_hand):
    if home_ops is None or away_ops is None:
        return {**base, "available": False,
                "reason": "Team hitting stats aren't available yet for this postseason matchup."}

    if home_ops == away_ops:
        prob_home, favored_team = 0.5, base["home_name"]
    elif home_ops > away_ops:
        prob_home, favored_team = POSTSEASON_OPS_ACCURACY, base["home_name"]
    else:
        prob_home, favored_team = 1 - POSTSEASON_OPS_ACCURACY, base["away_name"]

    return {
        **base, "available": True,
        "home_win_prob": prob_home,
        "favored_team": favored_team,
        "is_postseason": True,
        "summary": (f"{favored_team} has the better team hitting (OPS) this season "
                    f"({home_ops:.3f} vs {away_ops:.3f}). Postseason picks use this simpler, "
                    f"separately-tested method instead of the regular-season model -- it's what "
                    f"actually tested most accurately across every 2022-2025 playoff game."),
        "stats": {
            "home_win_pct": home_win_pct, "away_win_pct": away_win_pct,
            "home_pyth_pct": home_pyth_pct, "away_pyth_pct": away_pyth_pct,
            "home_era": home_era, "away_era": away_era,
            "home_fip": home_fip, "away_fip": away_fip,
            "home_ops": home_ops, "away_ops": away_ops,
            "home_hand": home_hand, "away_hand": away_hand,
            "home_bullpen_fatigue": home_fatigue, "away_bullpen_fatigue": away_fatigue,
        },
        "home_pitcher": home_pitcher, "away_pitcher": away_pitcher,
    }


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

    if g.get("is_postseason"):
        return build_postseason_prediction(
            g, base, home_ops, away_ops, home_pitcher, away_pitcher, home_era, away_era,
            home_fip, away_fip, home_fatigue, away_fatigue, home_win_pct, away_win_pct,
            home_pyth_pct, away_pyth_pct, home_hand, away_hand)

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
        pitcher_missing = any(f in ("era_diff", "fip_diff", "ops_vs_hand_diff") for f in missing)
        return {**base, "available": False,
                "reason": ("Waiting for both starting pitchers to be announced." if pitcher_missing
                           else "Not enough data yet to make a prediction for this game.")}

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

    _f = lambda v, d=1: "n/a" if v is None else f"{v:.{d}f}"
    hp_name = home_pitcher["name"].split()[-1] if home_pitcher and home_pitcher.get("name") else "home starter"
    ap_name = away_pitcher["name"].split()[-1] if away_pitcher and away_pitcher.get("name") else "away starter"
    # Plain-English reasons -- no stat acronyms (these appear on the public cards).
    driver_desc = {
        "era_diff": f"the starting pitchers ({hp_name}: {home_era:.2f} ERA, {ap_name}: {away_era:.2f} ERA "
                    f"-- lower is better)",
        "fip_diff": f"how well each starting pitcher controls strikeouts, walks and home runs "
                    f"({hp_name} vs {ap_name})",
        "win_pct_diff": f"season records ({g['home_name']} {home_win_pct:.0%} wins vs "
                        f"{g['away_name']} {away_win_pct:.0%})",
        "pyth_diff": f"runs scored vs. runs allowed this season -- {g['home_name']} rates like a "
                     f"{home_pyth_pct:.0%} team, {g['away_name']} like a {away_pyth_pct:.0%} team",
        "team_ops_diff": f"which team hits better overall ({g['home_name']} vs {g['away_name']})",
        "ops_vs_hand_diff": "how each lineup hits against the other side's starting pitcher's throwing hand",
        "bullpen_fatigue_diff": f"how tired each bullpen is ({g['home_name']} {_f(home_fatigue)} vs "
                                f"{g['away_name']} {_f(away_fatigue)} relief innings per game lately)",
        "rest_days_diff": f"days of rest ({g['home_name']} {home_rest} vs {g['away_name']} {away_rest})",
        "streak_diff": f"current win/loss streaks ({g['home_name']} {_f(home_streak, 0)} vs {g['away_name']} {_f(away_streak, 0)})",
        "runs_trend_diff": f"recent scoring ({g['home_name']} {_f(home_runs_trend)} vs "
                           f"{g['away_name']} {_f(away_runs_trend)} runs per game lately)",
    }
    top_feature = max(contributions, key=lambda f: abs(contributions[f]))
    driver = driver_desc[top_feature]

    return {
        **base, "available": True,
        "home_win_prob": prob_home,
        "favored_team": favored_team,
        "summary": f"Biggest factor: {driver}.",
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
    return {**pred, "lineup_confirmed": status.get("has_lineup", False),
            "abstract_state": status.get("abstract_state")}


@app.route("/api/games")
def api_games():
    games = [_with_lineup_status({k: v for k, v in p.items() if k not in ("stats",)})
             for p in STATE["predictions"].values()]
    return jsonify({"today": todays_date().isoformat(), "games": games,
                     "updated": STATE.get("last_refresh"),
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


@app.route("/api/postseason_pick_accuracy")
def api_postseason_pick_accuracy():
    return jsonify(STATE.get("postseason_pick_accuracy", {"available": False, "reason": "not computed yet"}))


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
    today = todays_date().isoformat()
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
    # Checked BEFORE the generic batter-strikeouts pattern below -- "pitcher" (or "his"/
    # "throws") near a strikeout word means "how many Ks will HE record," not "will a
    # batter strike out." Default threshold 5, matching how this prop is usually phrased
    # ("5+ strikeouts").
    ("pitcher_strikeouts", r"pitcher.{0,20}(?:strike\s*outs?|k'?s\b|whiffs?)|"
                           r"(?:strike\s*outs?|k'?s\b|whiffs?).{0,20}pitcher", 5),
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
    # Pitcher's OWN strikeouts in his start -- unlike every stat above (which needs the
    # confirmed BATTING lineup), this only needs the probable STARTER, announced far
    # earlier. See build_pitcher_strikeout_response.
    "pitcher_strikeouts": {"family": "pitcher_binomial", "label": "strikeouts"},
}


def build_pitcher_strikeout_response(count, target_date, threshold, season):
    """Pitcher's own strikeouts in his upcoming start. Deliberately available as soon as
    the probable STARTER is announced (usually the day before) -- unlike every batter prop,
    this never needs the full confirmed lineup, since it's projecting the pitcher against
    the opposing team's overall tendency to strike out, not any one specific batter. Also
    works for postseason games -- fetch_lineups_for_date has no gameType filter."""
    games = fetch_lineups_for_date(target_date)
    # Only "not yet started" games with a probable starter named -- excludes Live/Final
    # (a pregame projection is meaningless once it's already happening) but does NOT
    # require has_lineup, unlike every other prop above.
    open_games = [g for g in games if g["abstract_state"] == "Preview"]
    if not open_games:
        return {"picks": [], "message": f"No upcoming games found for {target_date}."}

    league_k_rate = STATE["league_rates"]["k_rate"]
    pitcher_cache, hand_cache = {}, {}

    def get_pitcher(pid):
        if pid not in pitcher_cache:
            pitcher_cache[pid] = fetch_pitcher_stats(pid, season)
            fetch_pitcher_hand(pid, hand_cache)
        return pitcher_cache[pid]

    candidates, no_starter, no_data = 0, 0, 0
    ranked_candidates = []
    for g in open_games:
        for side, name, pid, opp_team_id, opp_name in (
            ("home", g["home_probable_pitcher_name"], g["home_probable_pitcher_id"],
             g["away_team_id"], g["away_name"]),
            ("away", g["away_probable_pitcher_name"], g["away_probable_pitcher_id"],
             g["home_team_id"], g["home_name"]),
        ):
            if not pid:
                no_starter += 1
                continue
            stats = get_pitcher(pid)
            if not stats or stats.get("k_rate_against") is None or not stats.get("batters_faced") \
                    or not stats.get("games_played") or stats["games_played"] < 3:
                no_data += 1
                continue
            opp_off = STATE["team_offense"].get(opp_team_id, {})
            opp_k_rate = opp_off.get("k_rate")
            if opp_k_rate is None or league_k_rate is None:
                no_data += 1
                continue
            expected_bf = stats["batters_faced"] / stats["games_played"]
            blended_rate = blend_matchup_probability(stats["k_rate_against"], opp_k_rate, league_k_rate)
            prob = prob_n_plus_hits(blended_rate, round(expected_bf), threshold)
            if prob is None:
                continue
            ranked_candidates.append({
                "player": stats["name"], "team": g[f"{side}_name"],
                "detail": (f"vs {opp_name} (team strikes out in .{round(opp_k_rate*1000):03d} of plate "
                           f"appearances) &middot; his own rate .{round(stats['k_rate_against']*1000):03d} "
                           f"&middot; projected ~{expected_bf:.0f} batters faced"),
                "probability": prob,
            })

    if not ranked_candidates:
        if no_starter and not no_data:
            return {"picks": [], "message": f"Probable starters aren't announced yet for {target_date} "
                                             f"({no_starter} team-side(s) still TBD). Check back closer to game time."}
        return {"picks": [], "message": f"Starters are announced for {target_date} but none had "
                                         f"enough recent starts to project strikeouts yet."}

    ranked = sorted(ranked_candidates, key=lambda c: c["probability"], reverse=True)[:count]
    message = (f"Best chances for {threshold}+ strikeouts on {target_date}, based on each starter's own "
               f"strikeout rate blended with a smaller adjustment for how often the opposing team strikes "
               f"out overall. Available as soon as a starter is announced -- doesn't need the full lineup. "
               f"Ballpark isn't factored in.")
    return {"picks": ranked, "message": message}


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
                    detail = (f"vs {opp_name} ({opp_hand}-handed) &middot; expected rate here .{round(adjusted_p*1000):03d} "
                              f"(season .{round(season_rate*1000):03d}) &middot; about {ab_per_game:.1f} at-bats a game lately")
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
                    detail = f"averaging {season_pg:.2f} a game this season &middot; {recent_pg:.2f} a game over the last 10"

                candidates.append({
                    "player": player["name"], "team": team_name,
                    "opponent_pitcher": (opp_name or "TBD") if config["family"] == "binomial" else None,
                    "probability": prob, "detail": detail,
                })

    if not candidates:
        return {"picks": [], "message": f"Lineups are posted for {target_date} but no players had "
                                         f"enough recent/matchup data to project {config['label']}."}

    ranked = sorted(candidates, key=lambda c: c["probability"], reverse=True)[:count]
    pool_note = (f"Only {len(lineup_games)} game(s) have announced lineups so far, so results may cluster on one game "
                 f"-- check back later as more lineups come in."
                 if len(lineup_games) <= 2 else f"Based on {len(lineup_games)} games that haven't started and have announced lineups.")
    if config["family"] == "binomial":
        method_note = ("Each chance starts from how the player hits against left- or right-handed pitchers, "
                        "with a smaller adjustment for the specific pitcher he faces.")
    else:
        method_note = "Based on each player's recent and season-long per-game averages."
    message = (f"Best chances for {threshold}+ {config['label']} on {target_date}. {method_note} "
               f"Ballpark isn't factored in. {pool_note}")
    return {"picks": ranked, "message": message}


@app.route("/api/ask", methods=["POST"])
def api_ask():
    body = request.get_json(silent=True) or {}
    query = (body.get("query") or "").strip()
    if not query:
        return jsonify({"error": "empty query"}), 400
    today = todays_date()

    # LLM parser first (only if a key is configured) -- handles much broader phrasing
    # across both sports; falls back to the regex parser (MLB-only) on any failure so the
    # chat never breaks. See llm_query.py.
    sport_hint = body.get("sport") if body.get("sport") in ("mlb", "nfl", "nba", "ncaab") else None
    llm_parsed = None
    try:
        llm_parsed = llm_query.parse_query_with_llm(query, today, sport_hint=sport_hint)
    except Exception as e:
        print(f"LLM parser errored (falling back): {e}")
    if not llm_parsed:
        # AI parser unavailable or couldn't make sense of it: NFL-looking questions (or any question
        # asked from the NFL tab) get the NFL keyword parser, instead of falling into the MLB-only one.
        if sport_hint == "ncaab":
            llm_parsed = ncaab_site.parse_ncaab_query_regex(query, assume=True)
        elif sport_hint == "nba":
            # "college basketball" typed on the NBA tab means college, not the NBA
            llm_parsed = ncaab_site.parse_ncaab_query_regex(query) or nba_site.parse_nba_query_regex(query, assume_nba=True)
        else:
            llm_parsed = nfl_site.parse_nfl_query_regex(query, assume_nfl=(sport_hint == "nfl"))
            if not llm_parsed and sport_hint != "nfl":
                llm_parsed = ncaab_site.parse_ncaab_query_regex(query) or nba_site.parse_nba_query_regex(query)   # a basketball question asked from another tab

    if llm_parsed and llm_parsed["sport"] == "nfl":
        try:
            if llm_parsed["mode"] == "prop":
                result = nfl_site.build_nfl_prop_response(llm_parsed["count"], llm_parsed["threshold"],
                                                           llm_parsed["stat_type"], llm_parsed["player_name"])
            else:
                # No day named (or "this week") means the whole week's slate, not just today's date.
                nfl_date = llm_parsed["date"] if llm_parsed.get("date_raw") else None
                result = nfl_site.build_nfl_picks_response(llm_parsed["mode"], llm_parsed["count"], nfl_date)
        except Exception as e:
            return jsonify({"error": f"NFL data request failed ({type(e).__name__}) -- try again.",
                             "picks": [], "message": "Request failed, try again."}), 503
        result.update(query=query, mode=llm_parsed["mode"], date=llm_parsed["date"],
                      stat_type=llm_parsed.get("stat_type"), sport="nfl")
        return jsonify(result)

    if llm_parsed and llm_parsed["sport"] == "ncaab":
        try:
            cbb_date = llm_parsed["date"] if llm_parsed.get("date_raw") else None
            result = ncaab_site.build_ncaab_picks_response(llm_parsed["mode"], llm_parsed["count"], cbb_date)
        except Exception as e:
            return jsonify({"error": f"College basketball request failed ({type(e).__name__}) -- try again.",
                             "picks": [], "message": "Request failed, try again."}), 503
        result.update(query=query, mode=llm_parsed["mode"], date=llm_parsed["date"], stat_type=None, sport="ncaab")
        return jsonify(result)

    if llm_parsed and llm_parsed["sport"] == "nba":
        try:
            if llm_parsed["mode"] == "prop":
                result = nba_site.build_nba_prop_response(llm_parsed["count"], llm_parsed.get("threshold"),
                                                           llm_parsed["stat_type"], llm_parsed["player_name"])
            else:
                nba_date = llm_parsed["date"] if llm_parsed.get("date_raw") else None
                result = nba_site.build_nba_picks_response(llm_parsed["mode"], llm_parsed["count"], nba_date)
        except Exception as e:
            return jsonify({"error": f"NBA data request failed ({type(e).__name__}) -- try again.",
                             "picks": [], "message": "Request failed, try again."}), 503
        result.update(query=query, mode=llm_parsed["mode"], date=llm_parsed["date"],
                      stat_type=llm_parsed.get("stat_type"), sport="nba")
        return jsonify(result)

    parsed = llm_parsed if (llm_parsed and llm_parsed["sport"] == "mlb") else parse_pick_query(query, today)
    try:
        if parsed["mode"] == "prop" and parsed["stat_type"] == "pitcher_strikeouts":
            result = build_pitcher_strikeout_response(parsed["count"], parsed["date"],
                                                        parsed["threshold"], STATE["season"])
        elif parsed["mode"] == "prop":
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
    result.update(query=query, mode=parsed["mode"], date=parsed["date"], stat_type=parsed.get("stat_type"), sport="mlb")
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


_INDEX_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")


@app.route("/")
def index():
    with open(_INDEX_PATH, encoding="utf-8") as f:
        return Response(f.read(), mimetype="text/html")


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
        try:
            STATE["postseason_pick_accuracy"] = compute_postseason_pick_accuracy(STATE["season"])
        except Exception as e:
            print(f"Postseason pick-accuracy tracking run failed (will retry next cycle): {e}")
        time.sleep(interval_hours * 3600)


def compute_postseason_pick_accuracy(season):
    """Grades the postseason OPS-sign-rule (build_postseason_prediction) against every
    completed postseason game so far this year. The regular-season rolling tracker above
    (compute_rolling_pick_accuracy) necessarily freezes once the regular season ends --
    real_games/training has always been regular-season-only by design (see
    ingest_mlb_stats.POSTSEASON_GAME_TYPES), so it has nothing new to grade in October.
    This is a separate counter that keeps moving through the playoffs instead.

    OPS is a season-long number that doesn't change game-to-game once the regular season
    is over, so grading past postseason games just means re-applying the same live OPS
    values already in STATE["team_offense"] to each game's real matchup and outcome --
    no need to reconstruct historical OPS."""
    window_start = f"{season}-09-20"
    today = datetime.date.today().isoformat()
    try:
        completed, _ = fetch_schedule(window_start, today, game_types=POSTSEASON_GAME_TYPES)
    except Exception as e:
        return {"available": False, "reason": f"couldn't fetch postseason results ({type(e).__name__})"}
    if not completed:
        return {"available": False, "reason": "no completed postseason games yet"}

    team_offense = STATE.get("team_offense", {})
    name_by_id = {t["team_id"]: t["name"] for t in (_TEAMS or [])}
    games = []
    for g in completed:
        home_off = team_offense.get(g["home_team_id"], {})
        away_off = team_offense.get(g["away_team_id"], {})
        home_ops, away_ops = home_off.get("ops"), away_off.get("ops")
        if home_ops is None or away_ops is None or home_ops == away_ops:
            continue  # not gradable: missing OPS, or a true tie (no real pick either way)
        picked_home = home_ops > away_ops
        pick_id = g["home_team_id"] if picked_home else g["away_team_id"]
        games.append({
            "game_pk": g["game_pk"], "date": g["official_date"],
            "home_name": name_by_id.get(g["home_team_id"], str(g["home_team_id"])),
            "away_name": name_by_id.get(g["away_team_id"], str(g["away_team_id"])),
            "home_score": g["home_score"], "away_score": g["away_score"],
            "pick": name_by_id.get(pick_id, str(pick_id)),
            "correct": picked_home == bool(g["home_won"]),
        })
    if not games:
        return {"available": False,
                "reason": "no gradable postseason games yet (need both teams' season OPS and a determined matchup)"}
    correct_n = sum(1 for g in games if g["correct"])
    return {
        "available": True, "games": sorted(games, key=lambda g: g["date"], reverse=True),
        "correct": correct_n, "total": len(games), "accuracy": correct_n / len(games),
        "computed_at": datetime.datetime.now().isoformat(),
    }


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
    upcoming["is_postseason"] = False
    print(f"Filtered upcoming_games {n_before} -> {len(upcoming)} rows "
          f"(kept {window_start}..{window_end}, dropped stale/far-future rows)")

    # Postseason games are never pulled into the db (they'd otherwise mix into
    # real_games/training) -- fetched live here instead, each daily refresh, and only
    # once a matchup is actually determined (an undetermined playoff slot comes back
    # with a placeholder team id, not a real MLB team, so those are dropped).
    print(f"Checking for postseason games ({window_start}..{window_end})...")
    try:
        _, postseason_upcoming = fetch_schedule(window_start, window_end, game_types=POSTSEASON_GAME_TYPES)
        known_ids = {t["team_id"] for t in teams}
        name_by_id = {t["team_id"]: t["name"] for t in teams}
        postseason_rows = [
            {**g, "home_name": name_by_id[g["home_team_id"]], "away_name": name_by_id[g["away_team_id"]],
             "is_postseason": True}
            for g in postseason_upcoming if g["home_team_id"] in known_ids and g["away_team_id"] in known_ids
        ]
        if postseason_rows:
            print(f"  -> {len(postseason_rows)} postseason game(s) with a determined matchup")
            upcoming = pd.concat([upcoming, pd.DataFrame(postseason_rows)], ignore_index=True) \
                .drop_duplicates(subset="game_pk", keep="last")
    except Exception as e:
        print(f"  postseason schedule check failed (continuing without it): {e}")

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
    STATE["db_path"] = db
    STATE["last_refresh"] = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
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
    STATE["postseason_pick_accuracy"] = {"available": False, "reason": "still computing, check back shortly"}
    threading.Thread(target=pick_accuracy_loop, args=(db,), daemon=True).start()
    if daily_ingest:
        threading.Thread(target=daily_ingest_loop, args=(db, season), daemon=True).start()

    nfl_db = os.environ.get("NFL_DB_PATH", "nfl_real.db")
    nfl_season = int(os.environ.get("NFL_SEASON", datetime.date.today().year))
    nfl_site.start_nfl_background(nfl_db, nfl_season)

    nba_db = os.environ.get("NBA_DB_PATH", "nba_real.db")
    nba_season = int(os.environ.get("NBA_SEASON", 2026))
    nba_site.start_nba_background(nba_db, nba_season)

    ncaab_db = os.environ.get("NCAAB_DB_PATH", "ncaab_real.db")
    ncaab_season = int(os.environ.get("NCAAB_SEASON", 2026))
    ncaab_site.start_ncaab_background(ncaab_db, ncaab_season)


_REFRESH_LOCK = threading.Lock()


def refresh_data(db, season, reason="scheduled"):
    """Pull newly completed games, then rebuild everything the site serves from (standings,
    form, predictions, the 14-day track record). Runs in the background -- the site keeps
    serving the previous data the whole time and swaps in the new data when done. The lock
    stops two refreshes (e.g. a scheduled one and a manual one) from running at once."""
    from ingest_mlb_stats import build_dataset
    if not _REFRESH_LOCK.acquire(blocking=False):
        boot_event(f"refresh skipped ({reason}): one is already running")
        return False
    try:
        boot_event(f"refresh starting ({reason})")
        today = datetime.date.today()
        build_dataset([(f"{season}-03-01", (today + datetime.timedelta(days=14)).isoformat(), season)], db)
        init_state(db, season)
        STATE["pick_accuracy"] = compute_rolling_pick_accuracy(db)
        STATE["postseason_pick_accuracy"] = compute_postseason_pick_accuracy(season)
        STATE["last_refresh"] = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
        boot_event(f"refresh done ({reason})")
        return True
    except Exception as e:
        boot_event(f"refresh FAILED ({reason}): {type(e).__name__}")
        print(f"Refresh failed (site keeps serving the previous data): {e}")
        return False
    finally:
        _REFRESH_LOCK.release()


# Times (UTC, HH:MM) the data refreshes each day. Override with the INGEST_TIMES_UTC env var.
#   06:30 UTC = 2:30am ET  -- after the last West Coast games are final: yesterday's results,
#                             new standings, updated track record
#   11:00 UTC = 7:00am ET  -- catches late/suspended games and morning probable-pitcher changes
#   17:00 UTC = 1:00pm ET  -- fresh schedule and standings before the evening slate
DEFAULT_REFRESH_TIMES = "06:30,11:00,17:00"


def daily_ingest_loop(db, season):
    times = []
    for t in os.environ.get("INGEST_TIMES_UTC", DEFAULT_REFRESH_TIMES).split(","):
        try:
            h, m = t.strip().split(":")
            times.append((int(h), int(m)))
        except ValueError:
            continue
    times = sorted(times) or [(6, 30)]
    while True:
        now = datetime.datetime.utcnow()
        candidates = [now.replace(hour=h, minute=m, second=0, microsecond=0) for h, m in times]
        candidates += [c + datetime.timedelta(days=1) for c in candidates]
        nxt = min(c for c in candidates if c > now)
        boot_event(f"next scheduled refresh at {nxt.strftime('%H:%M')} UTC")
        time.sleep(max(1, (nxt - now).total_seconds()))
        refresh_data(db, season, reason="scheduled")


@app.route("/api/refresh", methods=["POST"])
def api_refresh():
    """Manually pull the latest games and rebuild, without waiting for the next scheduled
    time. Returns immediately; the work happens in the background."""
    if _REFRESH_LOCK.locked():
        return jsonify({"started": False, "message": "A refresh is already running."}), 409
    db, season = STATE.get("db_path"), STATE.get("season")
    if not db:
        return jsonify({"started": False, "message": "Not ready yet."}), 503
    threading.Thread(target=refresh_data, args=(db, season, "manual"), daemon=True).start()
    return jsonify({"started": True, "message": "Refresh started -- new data appears in a few minutes."})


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
