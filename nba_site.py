"""
nba_site.py

NBA half of the site -- same shape as nfl_site.py: its own state dict (NBA_STATE), its own /api/nba/*
routes, refreshed on a background loop. What is different from the NFL side:

  * the market is part of the product. Every game shows the model's win chance NEXT TO the real
    DraftKings moneyline/spread/total, the market's own de-vigged probability, and the expected value
    of each side at the real price -- clearly labelled as "the model's view", not a recommendation.
  * the track record is graded against the real closing lines (ESPN keeps them), including a flat-stake
    ROI, so "does it beat Vegas?" has a straight, checkable answer.
  * player props come with real prices, so the Props board shows break-even odds, the market's de-vigged
    view and the model's edge on each side.
"""
import datetime
import math
import re
import sqlite3
import threading
import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from flask import jsonify, request

import ingest_nba_stats as ing
import nba_live_scores
import nba_prop_lines
import nba_props
from train_on_nba_data import evaluate, implied

NBA_STATE = {"ready": False}
HEADERS = {"User-Agent": "Mozilla/5.0 (GametimePicks)"}
INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
VALUE_EDGE = 0.04          # the model has to beat the market's de-vigged probability by this much to be flagged as "value"
PROP_BIG_GAP = 1.35        # projection this far from the book's line (ratio) -> flagged as "the book probably knows something"

NBA_TEAM_NAMES = {"ATL": "Atlanta Hawks", "BKN": "Brooklyn Nets", "BOS": "Boston Celtics", "CHA": "Charlotte Hornets", "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers", "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets", "DET": "Detroit Pistons", "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers", "LAC": "LA Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies", "MIA": "Miami Heat", "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves", "NOP": "New Orleans Pelicans", "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder", "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns", "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs", "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards"}
NBA_TEAM_COLORS = {"ATL": "#c8102e", "BKN": "#000000", "BOS": "#008348", "CHA": "#008ca8", "CHI": "#ce1141", "CLE": "#860038", "DAL": "#0064b1", "DEN": "#0e2240", "DET": "#1d428a", "GSW": "#fdb927", "HOU": "#ce0e2d", "IND": "#0c2340", "LAC": "#12173f", "LAL": "#552583", "MEM": "#5d76a9", "MIA": "#98002e", "MIL": "#00471b", "MIN": "#266092", "NOP": "#0a2240", "NYK": "#1d428a", "OKC": "#007ac1", "ORL": "#0150b5", "PHI": "#1d428a", "PHX": "#29127a", "POR": "#e03a3e", "SAC": "#5a2d81", "SAS": "#000000", "TOR": "#d91244", "UTA": "#4e008e", "WAS": "#e31837"}
ESPN_LOGO_ABBR = {"GSW": "gs", "NOP": "no", "NYK": "ny", "SAS": "sa", "UTA": "utah", "WAS": "wsh"}
NAME_TO_ABBR = {v: k for k, v in NBA_TEAM_NAMES.items()}
NICK = {"ATL": "Hawks", "BKN": "Nets", "BOS": "Celtics", "CHA": "Hornets", "CHI": "Bulls", "CLE": "Cavaliers", "DAL": "Mavericks",
        "DEN": "Nuggets", "DET": "Pistons", "GSW": "Warriors", "HOU": "Rockets", "IND": "Pacers", "LAC": "Clippers", "LAL": "Lakers",
        "MEM": "Grizzlies", "MIA": "Heat", "MIL": "Bucks", "MIN": "Timberwolves", "NOP": "Pelicans", "NYK": "Knicks", "OKC": "Thunder",
        "ORL": "Magic", "PHI": "76ers", "PHX": "Suns", "POR": "Trail Blazers", "SAC": "Kings", "SAS": "Spurs", "TOR": "Raptors",
        "UTA": "Jazz", "WAS": "Wizards"}


def logo_url(abbr):
    return f"https://a.espncdn.com/i/teamlogos/nba/500/{ESPN_LOGO_ABBR.get(abbr, abbr.lower())}.png"


def eastern_today():
    return datetime.datetime.now(ZoneInfo("America/New_York")).date()


def et_date(iso_utc):
    """ESPN start time (UTC ISO) -> the US Eastern calendar date the game is billed on."""
    dt = datetime.datetime.fromisoformat(iso_utc.replace("Z", "+00:00"))
    return dt.astimezone(ZoneInfo("America/New_York")).date().isoformat()


def payout(price):
    return nba_props.payout(price)


def ev_of(prob, price):
    """Expected profit per 1 unit staked at an American price, if the true win chance were `prob`."""
    if price is None or prob is None:
        return None
    return prob * payout(price) - (1 - prob)


# ----------------------------------------------------------------------------------------------
# engine state, injuries
# ----------------------------------------------------------------------------------------------
def rebuild_engine(db_path):
    """Replay every stored game through the SAME engine used for training; returns it in its current state."""
    conn = sqlite3.connect(db_path)
    tg = pd.read_sql("SELECT * FROM team_games", conn)
    try:
        pg = pd.read_sql("SELECT * FROM player_games", conn)
    except Exception:
        pg = pd.DataFrame()
    conn.close()
    games_by_season, players_by_season = {}, {}
    for year, tl in tg.groupby("season"):
        games_by_season[int(year)] = ing.pair_games(tl, int(year))
    if len(pg):
        for year, pl in pg.groupby("season"):
            players_by_season[int(year)] = ing.player_rows_by_game(pl)
    _, engine = ing.build_feature_rows(games_by_season, players_by_season)
    ids = {r["TEAM_ABBREVIATION"]: int(r["TEAM_ID"]) for _, r in tg.sort_values("GAME_DATE").drop_duplicates("TEAM_ID", keep="last").iterrows()}
    return engine, ids


def fetch_injuries():
    """{team_abbr: [{'name','status','comment','date'}]} from ESPN's NBA injury report; None if unreachable."""
    try:
        r = requests.get(INJURIES_URL, headers=HEADERS, timeout=15)
        r.raise_for_status()
        j = r.json()
    except Exception as e:
        print(f"NBA injuries fetch failed: {e}")
        return None
    out = {}
    for t in j.get("injuries", []):
        abbr = NAME_TO_ABBR.get(t.get("displayName"))
        if not abbr:
            continue
        out[abbr] = [{"name": i["athlete"]["displayName"], "status": i.get("status") or "",
                      "comment": i.get("shortComment") or "", "date": i.get("date")} for i in t.get("injuries", []) if i.get("athlete")]
    return out


def team_player_index(player_df, team):
    """{name_key: PLAYER_ID} for players whose most recent game was with `team` (this season's data)."""
    latest = player_df.sort_values("GAME_DATE").drop_duplicates("PLAYER_ID", keep="last")
    sub = latest[latest["TEAM_ABBREVIATION"] == team]
    return dict(zip(sub["name_key"], sub["PLAYER_ID"].astype(int)))


def build_injury_report(injuries, player_df, engine, ids):
    """Every listed player with how much of his team's rotation he is (so a bench player's knee doesn't look
    like a star's)."""
    if not injuries:
        return None
    rows = []
    for team, plist in injuries.items():
        idx = team_player_index(player_df, team)
        t = engine.teams.get(ids.get(team)) if ids.get(team) else None
        rot = {}
        if t:
            for pid, p in t.roster.items():
                if t.game_idx - p["last"] <= ing.ROTATION_LOOKBACK and p["min"]:
                    rot[pid] = sum(p["min"]) / len(p["min"])
        for p in plist:
            pid = idx.get(nba_props.norm_name(p["name"]))
            avg_min = rot.get(pid)
            rows.append({"team": team, "team_name": NBA_TEAM_NAMES.get(team, team), "player": p["name"], "status": p["status"],
                         "comment": p["comment"], "date": p["date"], "avg_minutes": round(avg_min, 1) if avg_min else None,
                         "rotation": avg_min is not None and avg_min >= ing.ROTATION_MIN_MINUTES})
    order = {"Out": 0, "Doubtful": 1, "Day-To-Day": 2, "Questionable": 2}
    rows.sort(key=lambda r: (order.get(r["status"], 3), not r["rotation"], -(r["avg_minutes"] or 0)))
    return rows


def absent_ids(injuries, player_df, team):
    """Player ids to treat as missing tonight: ruled out (or doubtful). Day-to-day is shown but not assumed absent."""
    if not injuries or team not in injuries:
        return set()
    idx = team_player_index(player_df, team)
    out = set()
    for p in injuries[team]:
        if p["status"] in ("Out", "Doubtful"):
            pid = idx.get(nba_props.norm_name(p["name"]))
            if pid:
                out.add(pid)
    return out


# ----------------------------------------------------------------------------------------------
# game predictions
# ----------------------------------------------------------------------------------------------
FEATURE_LABELS = {
    "elo_diff": "overall team rating (Elo)", "net_diff": "net rating", "net_l10_diff": "recent form",
    "win_pct_diff": "win-loss record", "efg_diff": "shooting efficiency", "tov_diff": "turnovers",
    "orb_diff": "offensive rebounding", "ftr_diff": "free throws", "b2b_diff": "back-to-back fatigue",
    "rest_diff": "rest", "density_diff": "schedule congestion", "miss_min_diff": "missing rotation players",
    "miss_val_diff": "missing rotation players", "pace_diff": "pace",
}


def explain(drivers, home, away, feats, home_out, away_out):
    """One plain-English sentence for the two biggest things moving the number. Always names the side the
    factor favors FIRST, with that side's own numbers first."""
    parts = []
    for d in drivers[:2]:
        f, c = d["feature"], d["contribution"]
        fav_home = c > 0
        fav, oth = (home, away) if fav_home else (away, home)
        fk, ok = ("h", "a") if fav_home else ("a", "h")
        n = NICK[fav]
        if f == "net_diff":
            parts.append(f"{n} have the better net rating ({feats[fk + '_net']:+.1f} vs {feats[ok + '_net']:+.1f} points per 100 possessions)")
        elif f == "elo_diff":
            parts.append(f"{n} rate higher overall (Elo {feats[fk + '_elo']:.0f} vs {feats[ok + '_elo']:.0f})")
        elif f == "net_l10_diff":
            parts.append(f"{n} have been playing better lately")
        elif f in ("b2b_diff", "rest_diff", "density_diff"):
            parts.append(f"{NICK[oth]} are on the second night of a back-to-back" if f == "b2b_diff"
                         else f"{n} have the rest advantage")
        elif f in ("miss_val_diff", "miss_min_diff"):
            who = (away_out if fav_home else home_out)[:3]
            parts.append(f"{NICK[oth]} are missing rotation players" + (f" ({', '.join(who)})" if who else ""))
        elif f == "win_pct_diff":
            parts.append(f"{n} have the better record")
        else:
            parts.append(f"{n} have the edge in {FEATURE_LABELS.get(f, f)}")
    return "; ".join(parts)


def build_nba_prediction(g, model, features, engine, ids, player_df, injuries, team_dates=None):
    home, away = g["home_team"], g["away_team"]
    date_et = et_date(g["date"])
    base = {
        "event_id": g["event_id"], "start": g["date"], "date": date_et,
        "home_team": home, "away_team": away, "home_name": g["home_name"], "away_name": g["away_name"],
        "home_record": g.get("home_record"), "away_record": g.get("away_record"),
        "state": g["state"], "detail": g["detail"], "home_score": g["home_score"], "away_score": g["away_score"],
        "period": g.get("period"), "clock": g.get("clock"),
        "market": {"home_ml": g.get("home_ml"), "away_ml": g.get("away_ml"),
                   "spread": (g.get("odds") or {}).get("details"), "total": (g.get("odds") or {}).get("over_under"),
                   "provider": (g.get("odds") or {}).get("provider")},
        "injuries": {"home": [p for p in (injuries or {}).get(home, []) if p["status"] in ("Out", "Doubtful", "Day-To-Day")],
                     "away": [p for p in (injuries or {}).get(away, []) if p["status"] in ("Out", "Doubtful", "Day-To-Day")]},
    }
    if g["state"] != "pre":
        return {**base, "available": False, "reason": "Game is under way or finished."}
    if home not in ids or away not in ids:
        return {**base, "available": False, "reason": "Team not found in the data yet."}

    home_abs, away_abs = absent_ids(injuries, player_df, home), absent_ids(injuries, player_df, away)
    team_dates = team_dates or {}
    feats = engine.features_for(ids[home], ids[away], datetime.date.fromisoformat(date_et),
                                home_absent=home_abs, away_absent=away_abs,
                                home_extra_dates=team_dates.get(home, ()), away_extra_dates=team_dates.get(away, ()))
    if engine.teams[ids[home]].gp < 3 or engine.teams[ids[away]].gp < 3:
        return {**base, "available": False, "reason": "Too early in the season for a reliable number."}
    X = pd.DataFrame([[feats[f] for f in features]], columns=features)
    prob_home = float(model.predict_proba(X)[0, 1])

    scaler, clf = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    contrib = scaler.transform(X)[0] * clf.coef_[0]
    drivers = sorted(({"feature": f, "label": FEATURE_LABELS.get(f, f), "contribution": float(c)}
                      for f, c in zip(features, contrib)), key=lambda d: -abs(d["contribution"]))
    out_names = lambda team: [p["name"] for p in (injuries or {}).get(team, []) if p["status"] in ("Out", "Doubtful")]

    market = dict(base["market"])
    mh, ma = market["home_ml"], market["away_ml"]
    if mh is not None and ma is not None:
        ph, pa = nba_props.american_to_prob(mh), nba_props.american_to_prob(ma)
        market["prob_home"] = ph / (ph + pa)
        market["edge_home"] = prob_home - market["prob_home"]
        market["ev_home"] = ev_of(prob_home, mh)
        market["ev_away"] = ev_of(1 - prob_home, ma)
        side = "home" if market["edge_home"] >= 0 else "away"
        market["value_side"] = side if abs(market["edge_home"]) >= VALUE_EDGE else None

    favored = home if prob_home >= 0.5 else away
    favored_prob = prob_home if prob_home >= 0.5 else 1 - prob_home
    return {
        **base, "market": market, "available": True, "home_win_prob": prob_home, "favored_team": favored,
        "summary": f"{NICK[favored]} are favored, {favored_prob:.0%} to win. " +
                   explain(drivers, home, away, feats, out_names(home), out_names(away)) + ".",
        "drivers": drivers[:4],
        "profile": {k: feats[k] for k in ("h_elo", "a_elo", "h_net", "a_net", "h_net_l10", "a_net_l10", "h_off_rtg", "a_off_rtg",
                                          "h_def_rtg", "a_def_rtg", "h_pace", "a_pace", "h_rest", "a_rest", "h_b2b", "a_b2b",
                                          "h_miss_val", "a_miss_val")},
    }


# ----------------------------------------------------------------------------------------------
# track record (graded against the real closing lines)
# ----------------------------------------------------------------------------------------------
def research_facts(df):
    """What actually decides NBA games, MEASURED on every game in the database (not quoted from an article)."""
    d = df.copy()
    home_b2b, away_b2b = d["h_b2b"] == 1, d["a_b2b"] == 1
    h_hurt, a_hurt = d["h_miss_val"] >= 0.25, d["a_miss_val"] >= 0.25
    rate = lambda m: (float(d[m]["home_won"].mean()), int(m.sum())) if m.sum() else (None, 0)
    by_season = [{"label": f"{int(s)}-{str(int(s) + 1)[-2:]}", "home_win_rate": float(v), "games": int(n)}
                 for (s, v), n in zip(d.groupby("season")["home_won"].mean().items(), d.groupby("season")["home_won"].size().values)]
    b2b_h, n1 = rate(home_b2b & ~away_b2b)
    b2b_a, n2 = rate(~home_b2b & away_b2b)
    b2b_n, n3 = rate(~home_b2b & ~away_b2b)
    hurt_h, m1 = rate(h_hurt & ~a_hurt)
    hurt_a, m2 = rate(~h_hurt & a_hurt)
    hurt_n, m3 = rate(~h_hurt & ~a_hurt)
    return {
        "games": int(len(d)), "home_win_by_season": by_season,
        "back_to_back": {"home_tired": b2b_h, "home_tired_games": n1, "away_tired": b2b_a, "away_tired_games": n2,
                         "neither": b2b_n, "neither_games": n3},
        "availability": {"home_depleted": hurt_h, "home_depleted_games": m1, "away_depleted": hurt_a, "away_depleted_games": m2,
                         "neither": hurt_n, "neither_games": m3, "cutoff": 0.25},
    }


def compute_pick_accuracy(df, since_season, stats):
    d = df[(df["season"] >= since_season) & df["p_model"].notna()].copy()
    if d.empty:
        return {"available": False, "reason": "No graded games yet."}
    d["pick_home"] = d["p_model"] >= 0.5
    d["pick_prob"] = np.where(d["pick_home"], d["p_model"], 1 - d["p_model"])
    d["correct"] = d["pick_home"] == (d["home_won"] == 1)
    d["has_line"] = d["mkt_prob_home"].notna()
    d["mkt_pick_home"] = d["mkt_prob_home"] >= 0.5
    d["mkt_correct"] = np.where(d["has_line"], d["mkt_pick_home"] == (d["home_won"] == 1), np.nan)
    d["pick_ml"] = np.where(d["pick_home"], d["home_ml"], d["away_ml"])
    d["mkt_prob_pick"] = np.where(d["pick_home"], d["mkt_prob_home"], 1 - d["mkt_prob_home"])
    d["edge"] = d["pick_prob"] - d["mkt_prob_pick"]

    def roi(sub):
        s = sub[sub["pick_ml"].notna()]
        if s.empty:
            return None
        profit = [(payout(float(ml)) if c else -1.0) for ml, c in zip(s["pick_ml"], s["correct"])]
        return {"bets": int(len(s)), "wins": int(s["correct"].sum()), "profit_units": float(sum(profit)),
                "roi": float(sum(profit) / len(s))}

    lined = d[d["has_line"]]
    value = lined[lined["edge"] >= VALUE_EDGE]
    d["confidence"] = (d["p_model"] - 0.5).abs()
    top3 = d.sort_values("confidence", ascending=False).groupby("game_date").head(3)
    mkt_top3 = lined.assign(mconf=(lined["mkt_prob_home"] - 0.5).abs()).sort_values("mconf", ascending=False).groupby("game_date").head(3)

    buckets = []
    for lo, hi in ((0.5, 0.55), (0.55, 0.6), (0.6, 0.65), (0.65, 0.7), (0.7, 1.01)):
        b = lined[(lined["pick_prob"] >= lo) & (lined["pick_prob"] < hi)]
        if len(b):
            buckets.append({"range": f"{lo:.0%}-{min(hi, 1):.0%}", "games": int(len(b)), "model_accuracy": float(b["correct"].mean()),
                            "avg_model_prob": float(b["pick_prob"].mean())})

    def row(r):
        return {"date": r["game_date"], "season": int(r["season"]),
                "home": r["home_abbr"], "away": r["away_abbr"], "home_name": NBA_TEAM_NAMES.get(r["home_abbr"], r["home_abbr"]),
                "away_name": NBA_TEAM_NAMES.get(r["away_abbr"], r["away_abbr"]),
                "home_score": int(r["home_score"]), "away_score": int(r["away_score"]),
                "pick": r["home_abbr"] if r["pick_home"] else r["away_abbr"], "pick_prob": float(r["pick_prob"]),
                "market_prob": None if pd.isna(r["mkt_prob_pick"]) else float(r["mkt_prob_pick"]),
                "pick_ml": None if pd.isna(r["pick_ml"]) else float(r["pick_ml"]),
                "correct": bool(r["correct"]),
                "market_correct": None if pd.isna(r["mkt_correct"]) else bool(r["mkt_correct"]),
                "value": bool(r["has_line"] and r["edge"] >= VALUE_EDGE)}

    # When the model and the market disagree by a meaningful amount, who turns out to be right?
    d["edge_home"] = d["p_model"] - d["mkt_prob_home"]
    big = d[d["has_line"] & (d["edge_home"].abs() >= VALUE_EDGE)]
    disagreement = None
    if len(big):
        model_side_won = ((big["edge_home"] > 0) == (big["home_won"] == 1))
        disagreement = {"games": int(len(big)), "model_side_win_rate": float(model_side_won.mean()), "threshold": VALUE_EDGE}

    cur = int(d["season"].max())
    recent = d[d["season"] == cur].sort_values(["game_date", "game_id"], ascending=False)
    by_season = []
    for s, sub in d.groupby("season"):
        sl = sub[sub["has_line"]]
        by_season.append({"season": int(s), "label": f"{int(s)}-{str(int(s) + 1)[-2:]}", "games": int(len(sub)),
                          "model_accuracy": float(sub["correct"].mean()),
                          "market_accuracy": float(sl["mkt_correct"].mean()) if len(sl) else None,
                          "lined_games": int(len(sl)), "model_accuracy_lined": float(sl["correct"].mean()) if len(sl) else None})
    return {
        "available": True, "since_season": int(since_season), "current_season": cur,
        "games": int(len(d)), "model_accuracy": float(d["correct"].mean()),
        "lined_games": int(len(lined)),
        "model_accuracy_on_lined": float(lined["correct"].mean()) if len(lined) else None,
        "market_accuracy": float(lined["mkt_correct"].mean()) if len(lined) else None,
        "top3_accuracy": float(top3["correct"].mean()), "top3_games": int(len(top3)),
        "market_top3_accuracy": float(mkt_top3["mkt_correct"].mean()) if len(mkt_top3) else None,
        "roi_all": roi(lined), "roi_value": roi(value), "value_edge": VALUE_EDGE, "disagreement": disagreement,
        "research": research_facts(df),
        "buckets": buckets, "by_season": by_season,
        "recent": [row(r) for _, r in recent.head(120).iterrows()],
        "candidates": stats.get("candidates"), "feature_set": stats.get("feature_set"),
        "features": stats.get("features"), "coefficients": stats.get("coefficients"),
        "test_seasons": stats.get("test_seasons"), "market_summary": stats.get("market"),
        "home_win_rate": stats.get("home_win_rate"),
    }


# ----------------------------------------------------------------------------------------------
# state init / refresh
# ----------------------------------------------------------------------------------------------
def refresh_predictions():
    """Re-pull the schedule, lines and injuries and rebuild every upcoming prediction. No retraining -- cheap
    enough to run every few minutes, so market numbers and injury news stay current."""
    if not NBA_STATE.get("ready"):
        return
    schedule = nba_live_scores.fetch_schedule(days_ahead=6)
    injuries = fetch_injuries()
    if injuries is None:
        injuries = NBA_STATE.get("injuries_raw")      # keep the last good report
    st = NBA_STATE
    preds = {}
    team_dates = {}
    for g in schedule:                                   # every team's scheduled game dates, so rest uses the real calendar
        d = datetime.date.fromisoformat(et_date(g["date"]))
        for t in (g["home_team"], g["away_team"]):
            team_dates.setdefault(t, []).append(d)
    for g in schedule:
        try:
            preds[g["event_id"]] = build_nba_prediction(g, st["model"], st["stats"]["features"], st["engine"], st["ids"],
                                                         st["player_df"], injuries, team_dates)
        except Exception as e:
            print(f"NBA prediction failed for {g.get('event_id')}: {type(e).__name__}: {e}")
    st["predictions"] = preds
    st["injuries_raw"] = injuries
    st["injury_report"] = build_injury_report(injuries, st["player_df"], st["engine"], st["ids"])
    st["last_refresh"] = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    build_prop_board()


def init_nba_state(db_path, season):
    print("Training NBA model on completed games...")
    try:
        model, df, stats = evaluate(db_path)
    except Exception as e:
        print(f"NBA model training failed ({e}) -- NBA section will show 'not ready'")
        return
    engine, ids = rebuild_engine(db_path)
    player_df = nba_props.load_player_games(db_path)
    try:
        defense = nba_props.Defense(nba_props.load_team_allowed(db_path))
    except Exception as e:
        print(f"NBA team-allowed table failed ({e}); props will skip the opponent adjustment")
        defense = None

    cur = df[df["season"] == season]
    records = {}
    for _, g in cur.iterrows():
        for abbr, won in ((g["home_abbr"], g["home_won"]), (g["away_abbr"], 1 - g["home_won"])):
            r = records.setdefault(abbr, [0, 0])
            r[0 if won else 1] += 1
    teams = []
    for abbr in sorted(NBA_TEAM_NAMES):
        t = engine.teams.get(ids.get(abbr))
        prof = engine._team_profile(t) if t and t.gp else None
        teams.append({"abbr": abbr, "name": NBA_TEAM_NAMES[abbr], "color": NBA_TEAM_COLORS[abbr], "logo": logo_url(abbr),
                      "record": {"wins": records.get(abbr, [0, 0])[0], "losses": records.get(abbr, [0, 0])[1]},
                      "elo": round(t.elo) if t else None, "net": round(engine._net(t), 1) if t and t.gp else None,
                      "off_rtg": round(prof["off_rtg"], 1) if prof else None, "def_rtg": round(prof["def_rtg"], 1) if prof else None})

    try:
        record = compute_pick_accuracy(df, 2023, stats)
    except Exception as e:
        print(f"NBA pick-accuracy tracking failed: {e}")
        record = {"available": False, "reason": "Track record couldn't be calculated right now."}

    backtest = None
    try:
        import json
        import os
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nba_prop_backtest.json")
        if os.path.exists(path):
            backtest = json.load(open(path))
            bl = backtest.get("blend")
            if bl:
                nba_props.BLEND.update({k: bl[k] for k in ("b", "w_market", "w_model")})
    except Exception as e:
        print(f"NBA prop backtest file not loaded: {e}")
    # Everything the routes read must exist BEFORE `ready` flips, or a request landing in that window gets a 500.
    for key, empty in (("predictions", {}), ("prop_board", []), ("injury_report", None), ("injuries_raw", None)):
        NBA_STATE.setdefault(key, empty)
    NBA_STATE.update(prop_backtest=backtest, model=model, stats=stats, df_games=cur, engine=engine, ids=ids, player_df=player_df, defense=defense,
                     teams=teams, record=record, season=season, db_path=db_path, ready=True,
                     data_through=(str(cur['game_date'].max()) if len(cur) else None))
    print(f"NBA ready: {stats['n_games']} games trained on, features {stats['features']}, "
          f"walk-forward accuracy {stats['model_accuracy']:.1%}")
    refresh_predictions()


def pull_new_games(db_path, season):
    """Bring the database up to date. With a database already on disk, new games come from ESPN box scores: stats.nba.com
    (nba_api) blocks most cloud hosts, and when this relied on it the hosted site's ratings, records and props froze
    on the day the seed database was built. The full nba_api build is only used to create a database from nothing."""
    import os
    if os.path.exists(db_path):
        return ing.catch_up_from_espn(db_path, season)
    ing.build_dataset([season], db_path, odds_from_year=season)
    return -1


def nba_refresh_loop(db_path, season, interval_hours=6):
    while True:
        time.sleep(interval_hours * 3600)
        try:
            print("NBA: pulling latest games...")
            if pull_new_games(db_path, season) != 0:      # nothing new -> nothing to retrain
                init_nba_state(db_path, season)
        except Exception as e:
            print(f"NBA data refresh failed (keeping previous data): {type(e).__name__}: {e}")


def nba_predictions_loop(interval_minutes=15):
    while True:
        time.sleep(interval_minutes * 60)
        try:
            refresh_predictions()
        except Exception as e:
            print(f"NBA prediction refresh failed (keeping previous): {e}")


def start_nba_background(db_path, season):
    def _boot():
        import os
        if os.path.exists(db_path):
            init_nba_state(db_path, season)          # serve what we already have right away
        try:
            if pull_new_games(db_path, season) != 0:                      # then catch up on newer games
                init_nba_state(db_path, season)
        except Exception as e:
            print(f"NBA catch-up ingest failed at boot (using existing data): {type(e).__name__}: {e}")
    threading.Thread(target=_boot, daemon=True).start()
    threading.Thread(target=nba_refresh_loop, args=(db_path, season), daemon=True).start()
    threading.Thread(target=nba_predictions_loop, daemon=True).start()
    nba_live_scores.start_live_score_polling()
    nba_prop_lines.start_prop_refresh(on_update=build_prop_board)


# ----------------------------------------------------------------------------------------------
# props board
# ----------------------------------------------------------------------------------------------
def build_prop_board():
    """Joins every DraftKings prop line (with its real prices) to our projection for that player and stat."""
    st = NBA_STATE
    if not st.get("ready"):
        return
    lines = nba_prop_lines.get_lines()
    pdf, defense = st["player_df"], st.get("defense")
    by_name = {k: g for k, g in pdf.groupby("name_key")}
    inj = {(team, nba_props.norm_name(p["name"])): p["status"]
           for team, plist in (st.get("injuries_raw") or {}).items() for p in plist}
    board = []
    avail = {}                                   # team -> who is out tonight and how the rest would share it
    for l in lines:
        stat = l["stat_type"]
        e = {**l, "label": nba_props.STAT_LABELS[stat]}
        key = nba_props.norm_name(l["player"])
        hist = by_name.get(key)
        e["injury_status"] = inj.get((l["team"], key))
        mo, mu_ = nba_props.devig(l["over_price"], l["under_price"])
        e["market_prob_over"] = mo
        if hist is not None:
            season_hist = hist[hist["season"] == st["season"]]
            hist_all = pd.concat([hist[hist["season"] == st["season"] - 1].tail(15), season_hist]) if len(season_hist) < 15 else season_hist
            opp_f = defense.factor(l["opponent"], stat) if defense else 1.0
            r = nba_props.project(hist_all.sort_values("GAME_DATE"), stat, opp_f)
            if r:
                team = l["team"]
                if team not in avail:
                    avail[team] = nba_props.TeamAvailability(pdf, team, absent_ids(st.get("injuries_raw"), pdf, team))
                boost, boost_for = avail[team].uplift(int(hist["PLAYER_ID"].iloc[-1]), stat)
                base_mu = r["mu"]
                if e["injury_status"] in ("Out", "Doubtful") or not nba_props.ABSENCE_ENABLED:
                    boost, boost_for = 0.0, []                      # he isn't expected to play at all
                r["mu"] = max(base_mu + boost, 0.1)
                r["sigma"] = nba_props.sigma_for(stat, r["mu"])
                e.update(base_projection=base_mu, injury_boost=boost, boost_for=boost_for)
                p_raw = nba_props.prob_over(r["mu"], r["sigma"], l["line"])
                p_over = nba_props.calibrated_over(p_raw, mo)        # honest chance: the market's price, nudged by the model
                ev_o, ev_u = ev_of(p_over, l["over_price"]), ev_of(1 - p_over, l["under_price"])
                ratio = r["mu"] / l["line"] if l["line"] else 1.0
                e.update(projection=r["mu"], sigma=r["sigma"], exp_minutes=r["exp_min"], season_avg=r["season_avg"],
                         last5_avg=r["last5_avg"], games_played=r["games"], opp_factor=r["opp_factor"],
                         prob_over=p_over, prob_over_raw=p_raw, ev_over=ev_o, ev_under=ev_u,
                         edge_over=(p_over - mo) if mo is not None else None,
                         best_side="over" if (ev_o or -9) >= (ev_u or -9) else "under",
                         big_gap=bool(ratio > PROP_BIG_GAP or ratio < 1 / PROP_BIG_GAP),
                         low_sample=bool(r["games"] < 8))
        board.append(e)
    st["prop_board"] = board
    print(f"NBA prop board: {len(board)} lines, {sum(1 for e in board if 'prob_over' in e)} with a projection")


def _best_ev(e):
    return max(e.get("ev_over") or -9, e.get("ev_under") or -9)


def _lean_key(e):
    """Believable leans first (not flagged), then the biggest expected value."""
    return (bool(e.get("big_gap") or e.get("low_sample") or e.get("injury_status") == "Out"), -_best_ev(e))


def lean_text(e):
    side = e["best_side"]
    price = e["over_price"] if side == "over" else e["under_price"]
    p = e["prob_over"] if side == "over" else 1 - e["prob_over"]
    return side.capitalize(), price, p


def fmt_price(p):
    return "n/a" if p is None else (f"+{int(p)}" if p > 0 else f"{int(p)}")


def prop_detail(e):
    side, price, p = lean_text(e)
    mo = e.get("market_prob_over")
    mkt_side = None if mo is None else (mo if side == "Over" else 1 - mo)
    return (f"{side} {e['line']:g} {e['label']} ({fmt_price(price)}) · vs {e['opponent']} · we project {e['projection']:.1f} "
            f"(last 5 avg {e['last5_avg']:.1f}) · the book prices this side at {mkt_side:.0%}" if mkt_side is not None else
            f"{side} {e['line']:g} {e['label']} ({fmt_price(price)}) · vs {e['opponent']} · we project {e['projection']:.1f}")


# ----------------------------------------------------------------------------------------------
# chat answers
# ----------------------------------------------------------------------------------------------
_NBA_HINT = re.compile(r"\b(nba|basketball|points?|pts|rebounds?|boards|assists?|dimes|threes?|3-?pointers?|3pm|steals?|blocks?|"
                       r"pra|double.?double|moneyline|spread|over/under|lakers|celtics|warriors|knicks|nuggets|bucks)\b", re.I)
_NBA_STAT_PATTERNS = [
    ("pra", r"\bpra\b|pts?\s*\+\s*reb\w*\s*\+\s*ast|points?,?\s*rebounds?,?\s*(?:and|\+|&)\s*assists?"),
    ("pr", r"pts?\s*\+\s*reb|points?\s*(?:and|\+|&)\s*rebounds?"),
    ("pa", r"pts?\s*\+\s*ast|points?\s*(?:and|\+|&)\s*assists?"),
    ("ra", r"reb\w*\s*\+\s*ast|rebounds?\s*(?:and|\+|&)\s*assists?"),
    ("threes", r"3-?pointers?|three-?pointers?|threes?|3pm|3s\b"),
    ("rebounds", r"rebounds?|boards|\breb\b"),
    ("assists", r"assists?|dimes|\bast\b"),
    ("steals", r"steals?"),
    ("blocks", r"blocks?"),
    ("points", r"points?|\bpts\b|score"),
]
_STOP = {"will", "get", "have", "has", "over", "under", "more", "than", "best", "nba", "props", "prop", "top", "tonight", "today",
         "tomorrow", "the", "and", "for", "with", "what", "who", "how", "many", "much", "game", "games", "points", "point", "rebounds",
         "rebound", "assists", "assist", "threes", "three", "steals", "blocks", "pts", "pra", "line", "odds", "bet", "value", "picks",
         "pick", "upset", "chance", "record", "score", "does", "did", "his", "this", "week", "basketball", "player", "players"}


def _find_player_word(q):
    st = NBA_STATE
    if not st.get("ready"):
        return None
    words = {w for n in st["player_df"]["name_key"].dropna().unique() for w in n.split()}
    toks = [t for t in re.findall(r"[a-z']{3,}", q) if t not in _STOP and t.replace("'", "") in words]
    return max(toks, key=len).replace("'", "") if toks else None


def parse_nba_query_regex(query, assume_nba=False):
    """Keyword fallback for NBA questions (same return shape llm_query produces), or None if it isn't NBA-ish."""
    q = query.lower()
    if not (assume_nba or _NBA_HINT.search(q)):
        return None
    stat = next((name for name, pat in _NBA_STAT_PATTERNS if re.search(pat, q)), None)
    if "upset" in q:
        mode = "upset"
    elif re.search(r"value|edge|moneyline|vegas|sportsbook|bookmaker|market|differ|disagree|mispric|underpriced|odds", q) and not stat:
        mode = "value"
    elif stat or re.search(r"\bprops?\b|chance for|best chance|over/under|line", q):
        mode = "prop"
    else:
        mode = "favorite"
    m = re.search(r"(\d+(?:\.\d+)?)\s*\+", q) or re.search(
        r"(?:over|more than|at least)\s*(\d+(?:\.\d+)?)", q) or re.search(
        r"(\d+)\s*(?:points?|pts|rebounds?|boards|assists?|dimes|threes|3-?pointers?|steals?|blocks?|pra)", q)
    threshold = float(m.group(1)) if m else None
    m = re.search(r"\b(\d+)\s+(?:best|top)\b", q) or re.search(r"\btop\s+(\d+)\b", q)
    count = min(10, int(m.group(1))) if m else (5 if mode in ("prop", "value") else 3)
    player_name = _find_player_word(q) if mode == "prop" else None
    date = None
    day = re.search(r"(today|tonight|tomorrow|yesterday)", q)
    if day:
        date = (eastern_today() + datetime.timedelta(days={"tomorrow": 1, "yesterday": -1}.get(day.group(1), 0))).isoformat()
    return {"sport": "nba", "mode": mode, "count": count, "date": date, "date_raw": date, "stat_type": stat,
            "threshold": threshold, "player_name": player_name}


def _upcoming_available(target_date=None):
    preds = [p for p in NBA_STATE["predictions"].values() if p.get("available")]
    if target_date:
        day = [p for p in preds if p["date"] == target_date]
        if day:
            return day, target_date
    if not preds:
        return [], None
    first = min(p["date"] for p in preds)
    return [p for p in preds if p["date"] == first], first


def build_nba_picks_response(mode, count, target_date):
    if not NBA_STATE.get("ready"):
        return {"picks": [], "message": "NBA data is still loading."}
    cands, day = _upcoming_available(target_date)
    if not cands:
        return {"picks": [], "message": "No NBA games with a prediction right now."}
    note = f"No games on {target_date}; showing {day}. " if target_date and day != target_date else ""

    def side(p):
        home = p["home_win_prob"] >= 0.5
        prob = p["home_win_prob"] if home else 1 - p["home_win_prob"]
        m = p["market"]
        return home, prob, (m.get("prob_home") if home else (1 - m["prob_home"] if m.get("prob_home") is not None else None))

    if mode == "value":
        with_mkt = [p for p in cands if p["market"].get("edge_home") is not None]
        if not with_mkt:
            return {"picks": [], "message": note + "The sportsbook lines for these games aren't posted yet."}
        ranked = sorted(with_mkt, key=lambda p: -abs(p["market"]["edge_home"]))[:count]
        picks = []
        for p in ranked:
            m = p["market"]
            home = m["edge_home"] >= 0
            prob = p["home_win_prob"] if home else 1 - p["home_win_prob"]
            mkt = m["prob_home"] if home else 1 - m["prob_home"]
            price = m["home_ml"] if home else m["away_ml"]
            picks.append({"pick": p["home_name"] if home else p["away_name"], "matchup": f"{p['away_name']} @ {p['home_name']}",
                          "date": p["date"], "probability": prob,
                          "detail": f"model {prob:.0%} vs market {mkt:.0%} (moneyline {fmt_price(price)}) · "
                                    f"expected value {ev_of(prob, price):+.1%} per $1 if the model is right"})
        dis = (NBA_STATE.get("record") or {}).get("disagreement")
        history = (f" Heads up: in {dis['games']:,} past games where the model and the market differed by {dis['threshold'] * 100:.0f}+ points, "
                   f"the model's side won only {dis['model_side_win_rate']:.0%} of the time -- the market was right more often.") if dis else ""
        return {"picks": picks, "message": note + f"Biggest gaps between our model and DraftKings' moneyline for {day}." + history}
    if mode == "upset":
        ranked = sorted(cands, key=lambda p: abs(p["home_win_prob"] - 0.5))[:count]
    else:
        ranked = sorted(cands, key=lambda p: max(p["home_win_prob"], 1 - p["home_win_prob"]), reverse=True)[:count]
    picks = []
    for p in ranked:
        home, prob, mkt = side(p)
        picks.append({"pick": p["home_name"] if home else p["away_name"], "matchup": f"{p['away_name']} @ {p['home_name']}",
                      "date": p["date"], "probability": prob,
                      "detail": (f"market says {mkt:.0%}" if mkt is not None else "no line posted yet")})
    return {"picks": picks, "message": note + f"Best NBA {'upset shots' if mode == 'upset' else 'picks'} for {day}."}


def build_best_props_overview(count, stat_type=None):
    board = [e for e in NBA_STATE.get("prop_board") or [] if "prob_over" in e and not (e.get("big_gap") or e.get("low_sample"))
             and e.get("injury_status") != "Out" and (stat_type is None or e["stat_type"] == stat_type)]
    if not board:
        return {"picks": [], "message": "No NBA player props are posted yet -- DraftKings usually puts them up the morning of the game."}
    picks = []
    for e in sorted(board, key=_lean_key)[:count]:
        side, price, p = lean_text(e)
        picks.append({"player": e["player"], "team": e["team"], "detail": prop_detail(e), "probability": p})
    return {"picks": picks, "message": "Props where our projection is furthest from DraftKings' price, after flagging lines where the "
                                       "book probably knows something we don't. It's the model's view of the line, not a bet recommendation."}


def build_nba_prop_response(count, threshold, stat_type, player_name=None):
    st = NBA_STATE
    if not st.get("ready"):
        return {"picks": [], "message": "NBA data is still loading."}
    if not player_name:
        return build_best_props_overview(count, stat_type)
    key = nba_props.norm_name(player_name)
    matches = [e for e in st.get("prop_board") or [] if key in nba_props.norm_name(e["player"]).split()
               or key == nba_props.norm_name(e["player"])]
    if stat_type:
        matches = [e for e in matches if e["stat_type"] == stat_type]
    matches = [e for e in matches if "prob_over" in e]
    if matches:
        picks = []
        for e in matches[:count]:
            if threshold is not None:        # "will X get 12+ rebounds": chance of reaching that number
                p = nba_props.prob_over(e["projection"], e["sigma"], threshold - 0.5)
                picks.append({"player": e["player"], "team": e["team"], "probability": p,
                              "detail": f"{threshold:g}+ {e['label']} vs {e['opponent']} · we project {e['projection']:.1f} · "
                                        f"DraftKings line {e['line']:g} (over {fmt_price(e['over_price'])} / under {fmt_price(e['under_price'])})"})
            else:
                side, price, p = lean_text(e)
                picks.append({"player": e["player"], "team": e["team"], "detail": prop_detail(e), "probability": p})
        return {"picks": picks, "message": f"{matches[0]['player']}: DraftKings' line and our projection."}
    # No posted line: fall back to a projection for the player's next game
    hist = st["player_df"][st["player_df"]["name_key"].str.contains(key, regex=False)]
    if hist.empty:
        return {"picks": [], "message": f"Couldn't find a player matching \"{player_name}\" in this season's NBA data."}
    full = hist.iloc[-1]["PLAYER_NAME"]
    team = hist.sort_values("GAME_DATE").iloc[-1]["TEAM_ABBREVIATION"]
    stat = stat_type or "points"
    nxt = next((p for p in sorted(st["predictions"].values(), key=lambda p: p["start"])
                if p["state"] == "pre" and team in (p["home_team"], p["away_team"])), None)
    opp = None if not nxt else (nxt["away_team"] if nxt["home_team"] == team else nxt["home_team"])
    r = nba_props.project(hist[hist["PLAYER_ID"] == hist.iloc[-1]["PLAYER_ID"]].sort_values("GAME_DATE"), stat,
                          st["defense"].factor(opp, stat) if opp and st.get("defense") else 1.0)
    if not r:
        return {"picks": [], "message": f"Not enough games for {full} yet."}
    line = threshold if threshold is not None else round(r["mu"] - 0.5) + 0.5
    p = nba_props.prob_over(r["mu"], r["sigma"], (line - 0.5) if threshold is not None else line)
    return {"picks": [{"player": full, "team": team, "probability": p,
                       "detail": f"{'at least ' + format(threshold, 'g') if threshold is not None else 'over ' + format(line, 'g')} "
                                 f"{nba_props.STAT_LABELS[stat]}{' vs ' + opp if opp else ''} · we project {r['mu']:.1f} "
                                 f"(last 5 avg {r['last5_avg']:.1f}) · no DraftKings line posted for this one yet"}],
            "message": f"{full}: our projection (no sportsbook line is up yet)."}


# ----------------------------------------------------------------------------------------------
# routes
# ----------------------------------------------------------------------------------------------
def register_nba_routes(app):
    def ready():
        return NBA_STATE.get("ready")

    @app.route("/api/nba/games")
    def nba_games():
        if not ready():
            return jsonify({"ready": False, "games": []})
        games = sorted(NBA_STATE["predictions"].values(), key=lambda g: g["start"])
        return jsonify({"ready": True, "updated": NBA_STATE.get("last_refresh"), "data_through": NBA_STATE.get("data_through"),
                        "today": eastern_today().isoformat(),
                        "team_colors": NBA_TEAM_COLORS, "games": games})

    @app.route("/api/nba/game/<event_id>")
    def nba_game(event_id):
        if not ready():
            return jsonify({"error": "not ready"}), 503
        g = NBA_STATE["predictions"].get(event_id)
        if not g:
            return jsonify({"error": "unknown game"}), 404
        teams = {t["abbr"]: t for t in NBA_STATE["teams"]}
        props = sorted([e for e in NBA_STATE.get("prop_board") or [] if "prob_over" in e and e["event_id"] == event_id],
                       key=_lean_key)[:12]
        return jsonify({**g, "home_team_stats": teams.get(g["home_team"]), "away_team_stats": teams.get(g["away_team"]),
                        "props": props})

    @app.route("/api/nba/teams")
    def nba_teams():
        return jsonify(NBA_STATE["teams"] if ready() else [])

    @app.route("/api/nba/team/<abbr>")
    def nba_team(abbr):
        if not ready() or abbr not in NBA_TEAM_NAMES:
            return jsonify({"error": "not ready or unknown team"}), 404
        df = NBA_STATE["df_games"]
        mine = df[(df["home_abbr"] == abbr) | (df["away_abbr"] == abbr)].sort_values("game_date", ascending=False)
        rows = []
        for _, g in mine.iterrows():
            home = g["home_abbr"] == abbr
            ts, os_ = (g["home_score"], g["away_score"]) if home else (g["away_score"], g["home_score"])
            opp = g["away_abbr"] if home else g["home_abbr"]
            rows.append({"date": g["game_date"], "is_home": bool(home), "opponent": opp, "opponent_name": NBA_TEAM_NAMES.get(opp, opp),
                         "team_score": int(ts), "opp_score": int(os_), "result": "W" if ts > os_ else "L",
                         "line": None if pd.isna(g.get("home_spread")) else float(g["home_spread"] * (1 if home else -1)),
                         "covered": None if pd.isna(g.get("home_spread")) else bool((ts - os_) + (g["home_spread"] * (1 if home else -1)) > 0)})
        upcoming = []
        for p in sorted(NBA_STATE["predictions"].values(), key=lambda p: p["start"]):
            if p["state"] == "pre" and abbr in (p["home_team"], p["away_team"]):
                home = p["home_team"] == abbr
                opp = p["away_team"] if home else p["home_team"]
                prob = None
                if p.get("available"):
                    prob = p["home_win_prob"] if home else 1 - p["home_win_prob"]
                upcoming.append({"date": p["date"], "start": p["start"], "is_home": home, "opponent": opp,
                                 "opponent_name": NBA_TEAM_NAMES.get(opp, opp), "win_prob": prob, "event_id": p["event_id"],
                                 "market": p["market"]})
        t = next(t for t in NBA_STATE["teams"] if t["abbr"] == abbr)
        return jsonify({"team": t, "games": rows, "upcoming": upcoming,
                        "injuries": [p for p in (NBA_STATE.get("injury_report") or []) if p["team"] == abbr]})

    @app.route("/api/nba/injuries")
    def nba_injuries():
        if not ready():
            return jsonify({"available": False, "reason": "NBA data is still loading.", "players": []})
        rep = NBA_STATE.get("injury_report")
        if not rep:
            return jsonify({"available": False, "reason": "No injury report available right now.", "players": []})
        return jsonify({"available": True, "players": rep, "updated": NBA_STATE.get("last_refresh")})

    @app.route("/api/nba/props")
    def nba_props_route():
        if not ready():
            return jsonify({"available": False, "reason": "NBA data is still loading.", "props": []})
        status = nba_prop_lines.get_status()
        board = NBA_STATE.get("prop_board") or []
        comparable = sorted([e for e in board if "prob_over" in e], key=_lean_key)
        if not board:
            return jsonify({"available": False, "props": [], **status,
                            "reason": "No player props are posted yet. DraftKings usually posts them the morning of the game -- this "
                                      "page checks every 30 minutes and fills in on its own."})
        return jsonify({"available": True, "props": comparable, "total_lines": len(board),
                        "backtest": NBA_STATE.get("prop_backtest"), **status})

    @app.route("/api/nba/pick_accuracy")
    def nba_pick_accuracy():
        if not ready():
            return jsonify({"available": False, "reason": "NBA data is still loading."})
        return jsonify(NBA_STATE.get("record") or {"available": False, "reason": "Still calculating."})

    @app.route("/api/nba/live")
    def nba_live():
        games = nba_live_scores.get_games()
        if not games:
            return jsonify({"available": False, "reason": "No NBA game data available right now.", "games": []})
        return jsonify({"available": True, "games": games})
