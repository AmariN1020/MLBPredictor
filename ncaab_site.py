"""
ncaab_site.py

Men's college basketball (NCAA Division I) half of the site -- same shape as nba_site.py: its own state dict, its own
/api/ncaab/* routes, refreshed on a background loop. No player props (by design), no injury report (ESPN has none for college).

Like the NBA side, the sportsbook is part of the product: every game with a line shows the model's win chance NEXT TO the
real moneyline/spread/total and the market's own de-vigged probability, and the track record is graded against ESPN's real
closing lines. The measured result is that the market is more accurate than this score-based model, and the more the two
disagree the more often the market is right -- the page says so, with the numbers.
"""
import datetime
import re
import sqlite3
import threading
import time

import numpy as np
import pandas as pd
from flask import jsonify, request

import ingest_ncaab_stats as ing
import ncaab_live_scores as live
from market_math import american_to_prob, ev_of, fmt_price, payout
from train_on_ncaab_data import evaluate

NCAAB_STATE = {"ready": False}
VALUE_EDGE = 0.12      # flagged "model differs from the sportsbook" at a 12-point gap (15% of games; measured: the model's side wins ~36%)
MAX_PICK_PROB = 0.93   # "best picks" skip cupcake games the model gives 94%+ -- not a pick, just a mismatch
DISAGREE_THRESHOLDS = (0.04, 0.08, 0.12, 0.16)


# ----------------------------------------------------------------------------------------------
# state
# ----------------------------------------------------------------------------------------------
def load_results(db_path):
    conn = sqlite3.connect(db_path)
    res = pd.read_sql("SELECT * FROM results", conn)
    teams = pd.read_sql("SELECT * FROM teams", conn)
    conn.close()
    rows = res.to_dict("records")
    for r in rows:                       # SQLite hands back NaN for "no rank": the engine wants None
        for k in ("h_rank", "a_rank"):
            r[k] = None if pd.isna(r[k]) else int(r[k])
        r["neutral"], r["conf_game"] = int(r["neutral"]), int(r["conf_game"])
    return rows, teams


def et_date(iso_utc):
    from zoneinfo import ZoneInfo
    dt = datetime.datetime.fromisoformat(iso_utc.replace("Z", "+00:00"))
    return dt.astimezone(ZoneInfo("America/New_York")).date()


def team_card(g, side):
    return {"id": g[f"{side}_id"], "name": g[f"{side}_name"], "short": g[f"{side}_short"] or g[f"{side}_name"], "abbr": g[f"{side}_abbr"],
            "logo": g[f"{side}_logo"], "color": g[f"{side}_color"], "record": g[f"{side}_record"], "rank": g[f"{side}_rank"]}


def build_market(pred, g):
    """The sportsbook's numbers for one game, set beside the model's. Empty when ESPN has no line for it."""
    o = g.get("odds") or {}
    mh, ma = g.get("home_ml"), g.get("away_ml")
    if not o and mh is None:
        return {}
    m = {"spread": o.get("details"), "total": o.get("over_under"), "home_ml": mh, "away_ml": ma, "provider": o.get("provider")}
    if mh is None or ma is None:
        return m
    ph, pa = american_to_prob(mh), american_to_prob(ma)
    m["prob_home"] = ph / (ph + pa)
    if pred.get("available"):
        hp = pred["home_win_prob"]
        m["edge_home"] = hp - m["prob_home"]
        m["ev_home"], m["ev_away"] = ev_of(hp, mh), ev_of(1 - hp, ma)
        m["flip"] = (hp >= 0.5) != (m["prob_home"] >= 0.5)
        if m["flip"] or abs(m["edge_home"]) >= VALUE_EDGE:
            m["value_side"] = "home" if m["edge_home"] > 0 else "away"
    return m


DRIVER_LABELS = {"elo_diff": "overall team rating (Elo)", "margin_diff": "scoring margin", "form_diff": "recent form",
                 "win_pct_diff": "record", "sos_diff": "schedule strength", "rest_diff": "rest", "dens_diff": "schedule congestion",
                 "rank_diff": "AP ranking"}


def explain(drivers, hs, as_, feats, neutral):
    """One sentence for the two biggest real factors, naming the side each favors first, plus a home-court / neutral note."""
    parts = []
    for d in drivers:
        f, c = d["feature"], d["contribution"]
        if f in ("neutral_f", "conf_game_f"):
            continue
        fav_home = c > 0
        n = hs if fav_home else as_
        k, o = ("h", "a") if fav_home else ("a", "h")
        if f == "elo_diff":
            parts.append(f"{n} rates higher overall (Elo {feats[k + '_elo']:.0f} vs {feats[o + '_elo']:.0f})")
        elif f == "margin_diff":
            parts.append(f"{n} has the better scoring margin ({feats[k + '_margin']:+.1f} vs {feats[o + '_margin']:+.1f} points per game)")
        elif f == "sos_diff":
            parts.append(f"{n} has played the tougher schedule")
        elif f == "rank_diff":
            parts.append(f"{n} is ranked higher in the AP poll")
        elif f == "form_diff":
            parts.append(f"{n} has been playing better lately")
        elif f == "win_pct_diff":
            parts.append(f"{n} has the better record")
        else:
            parts.append(f"{n} has the edge in {DRIVER_LABELS.get(f, f)}")
        if len(parts) == 2:
            break
    tail = " It's a neutral-site game, so neither team has home court." if neutral else ""
    return ("; ".join(parts) + "." if parts else "") + tail


def build_prediction(g, model, features, engine, team_dates):
    date_et = et_date(g["date"])
    base = {
        "event_id": g["event_id"], "start": g["date"], "date": date_et.isoformat(),
        "home": team_card(g, "home"), "away": team_card(g, "away"),
        "neutral": g["neutral"], "conf_game": g["conf_game"],
        "state": g["state"], "detail": g["detail"], "home_score": g["home_score"], "away_score": g["away_score"],
        "period": g.get("period"), "clock": g.get("clock"), "market": {},
    }
    pred = {**base, "available": False, "reason": ""}
    if g["state"] != "pre":
        pred["reason"] = "Game is under way or finished."
    elif g["home_id"] not in engine.teams or g["away_id"] not in engine.teams:
        pred["reason"] = "One of these teams isn't a Division I team we track."
    else:
        feats = engine.features_for(g["home_id"], g["away_id"], date_et, g["neutral"], g["conf_game"], g["home_rank"], g["away_rank"],
                                    team_dates.get(g["home_id"], ()), team_dates.get(g["away_id"], ()))
        values = {**feats, "neutral_f": feats["neutral"], "conf_game_f": feats["conf_game"]}
        X = pd.DataFrame([[values[f] for f in features]], columns=features)
        prob_home = float(model.predict_proba(X)[0, 1])
        scaler, clf = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
        contrib = scaler.transform(X)[0] * clf.coef_[0]
        drivers = sorted(({"feature": f, "label": DRIVER_LABELS.get(f, f), "contribution": float(c)} for f, c in zip(features, contrib)),
                         key=lambda d: -abs(d["contribution"]))
        hs, as_ = base["home"]["short"], base["away"]["short"]
        favored_home = prob_home >= 0.5
        fav_prob = prob_home if favored_home else 1 - prob_home
        pred.update(available=True, reason="", home_win_prob=prob_home, favored_id=g["home_id"] if favored_home else g["away_id"],
                    summary=f"{hs if favored_home else as_} is favored, {fav_prob:.0%} to win. " + explain(drivers, hs, as_, feats, g["neutral"]),
                    drivers=[d for d in drivers if d["feature"] not in ("neutral_f", "conf_game_f")][:4],
                    profile={k: feats[k] for k in ("h_elo", "a_elo", "h_margin", "a_margin", "h_form", "a_form", "h_sos", "a_sos",
                                                   "h_rest", "a_rest", "h_gp", "a_gp")})
    pred["market"] = build_market(pred, g)
    return pred


def refresh_predictions():
    """Re-pull the schedule + lines and rebuild every prediction. No retraining; cheap enough to run every few minutes."""
    st = NCAAB_STATE
    if not st.get("ready"):
        return
    schedule = live.fetch_schedule(days_ahead=6)
    team_dates = {}
    for g in schedule:
        d = et_date(g["date"])
        for t in (g["home_id"], g["away_id"]):
            team_dates.setdefault(t, []).append(d)
    preds = {}
    for g in schedule:
        try:
            preds[g["event_id"]] = build_prediction(g, st["model"], st["stats"]["features"], st["engine"], team_dates)
        except Exception as e:
            print(f"NCAAB prediction failed for {g.get('event_id')}: {type(e).__name__}: {e}")
    st["predictions"] = preds
    st["last_refresh"] = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"


# ----------------------------------------------------------------------------------------------
# track record
# ----------------------------------------------------------------------------------------------
def research_facts(df):
    """What the data says about college games, measured on every game in the database."""
    d = df.copy()
    nn = d[d["neutral"] == 0]
    by_season = [{"label": f"{int(s)}-{str(int(s) + 1)[-2:]}", "home_win_rate": float(g["home_won"].mean()), "games": int(len(g))}
                 for s, g in nn.groupby("season")]
    neu = d[d["neutral"] == 1]
    h_r, a_r = d["h_rank_raw"].notna(), d["a_rank_raw"].notna()
    one_ranked = d[h_r ^ a_r]
    ranked_won = np.where(one_ranked["h_rank_raw"].notna(), one_ranked["home_won"] == 1, one_ranked["home_won"] == 0)
    both = d[h_r & a_r]
    return {
        "games": int(len(d)), "home_win_by_season": by_season,
        "neutral": {"games": int(len(neu)), "home_win_rate": float(neu["home_won"].mean()) if len(neu) else None},
        "home_conf": float(nn[nn["conf_game"] == 1]["home_won"].mean()), "home_nonconf": float(nn[nn["conf_game"] == 0]["home_won"].mean()),
        "conf_games": int((nn["conf_game"] == 1).sum()), "nonconf_games": int((nn["conf_game"] == 0).sum()),
        "ranked_vs_unranked": {"games": int(len(one_ranked)), "ranked_win_rate": float(ranked_won.mean()) if len(one_ranked) else None},
        "both_ranked_games": int(len(both)),
    }


def compute_pick_accuracy(df, since_season, stats, teams):
    d = df[(df["season"] >= since_season) & df["p_model"].notna()].copy()
    if d.empty:
        return {"available": False, "reason": "No graded games yet."}
    name = lambda tid: (teams.get(tid) or {}).get("short") or tid
    d["pick_home"] = d["p_model"] >= 0.5
    d["pick_prob"] = np.where(d["pick_home"], d["p_model"], 1 - d["p_model"])
    d["correct"] = d["pick_home"] == (d["home_won"] == 1)
    d["has_line"] = d["mkt_prob_home"].notna()
    d["mkt_correct"] = np.where(d["has_line"], (d["mkt_prob_home"] >= 0.5) == (d["home_won"] == 1), np.nan)
    d["pick_ml"] = np.where(d["pick_home"], d["home_ml"], d["away_ml"])
    d["mkt_prob_pick"] = np.where(d["pick_home"], d["mkt_prob_home"], 1 - d["mkt_prob_home"])
    d["edge_home"] = d["p_model"] - d["mkt_prob_home"]
    d["edge"] = d["pick_prob"] - d["mkt_prob_pick"]
    lined = d[d["has_line"]]

    def roi(sub):
        s = sub[sub["pick_ml"].notna()]
        if s.empty:
            return None
        profit = [(payout(float(ml)) if c else -1.0) for ml, c in zip(s["pick_ml"], s["correct"])]
        return {"bets": int(len(s)), "wins": int(s["correct"].sum()), "profit_units": float(sum(profit)), "roi": float(sum(profit) / len(s))}

    table = []
    for th in DISAGREE_THRESHOLDS:
        big = lined[lined["edge_home"].abs() >= th]
        if len(big):
            table.append({"threshold": th, "games": int(len(big)), "share": float(len(big) / len(lined)),
                          "model_side_win_rate": float(((big["edge_home"] > 0) == (big["home_won"] == 1)).mean())})
    flips = lined[(lined["p_model"] >= 0.5) != (lined["mkt_prob_home"] >= 0.5)]
    close = lined[(lined["mkt_prob_home"] > 0.35) & (lined["mkt_prob_home"] < 0.65)]
    ranked = lined[lined["h_rank_raw"].notna() | lined["a_rank_raw"].notna()]
    buckets = []
    for lo, hi in ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)):
        b = lined[(lined["pick_prob"] >= lo) & (lined["pick_prob"] < hi)]
        if len(b):
            buckets.append({"range": f"{lo:.0%}-{min(hi, 1):.0%}", "games": int(len(b)), "avg_model_prob": float(b["pick_prob"].mean()),
                            "model_accuracy": float(b["correct"].mean()), "market_accuracy": float(b["mkt_correct"].mean())})
    sec = lambda sub, col: float(sub[col].mean()) if len(sub) else None

    def row(r):
        return {"date": r["game_date"], "season": int(r["season"]), "home": name(r["home_id"]), "away": name(r["away_id"]),
                "home_id": r["home_id"], "away_id": r["away_id"], "home_score": int(r["home_score"]), "away_score": int(r["away_score"]),
                "neutral": bool(r["neutral"]), "pick": name(r["home_id"] if r["pick_home"] else r["away_id"]),
                "pick_prob": float(r["pick_prob"]), "market_prob": None if pd.isna(r["mkt_prob_pick"]) else float(r["mkt_prob_pick"]),
                "correct": bool(r["correct"]), "market_correct": None if pd.isna(r["mkt_correct"]) else bool(r["mkt_correct"]),
                "value": bool(r["has_line"] and abs(r["edge_home"]) >= VALUE_EDGE)}

    cur = int(d["season"].max())
    recent = lined[lined["season"] == cur].sort_values(["game_date", "game_id"], ascending=False)
    by_season = []
    for s, sub in d.groupby("season"):
        sl = sub[sub["has_line"]]
        by_season.append({"season": int(s), "label": f"{int(s)}-{str(int(s) + 1)[-2:]}", "games": int(len(sub)), "lined_games": int(len(sl)),
                          "model_accuracy": float(sub["correct"].mean()), "model_accuracy_lined": sec(sl, "correct"), "market_accuracy": sec(sl, "mkt_correct")})
    big = lined[lined["edge_home"].abs() >= VALUE_EDGE]
    return {
        "available": True, "since_season": int(since_season), "current_season": cur, "games": int(len(d)),
        "model_accuracy": float(d["correct"].mean()), "lined_games": int(len(lined)),
        "model_accuracy_on_lined": sec(lined, "correct"), "market_accuracy": sec(lined, "mkt_correct"),
        "close_games": {"games": int(len(close)), "model": sec(close, "correct"), "market": sec(close, "mkt_correct")},
        "ranked_games": {"games": int(len(ranked)), "model": sec(ranked, "correct"), "market": sec(ranked, "mkt_correct")},
        "roi_all": roi(lined), "roi_value": roi(lined[lined["edge"] >= VALUE_EDGE]), "value_edge": VALUE_EDGE,
        "disagreement": ({"games": int(len(big)), "model_side_win_rate": float(((big["edge_home"] > 0) == (big["home_won"] == 1)).mean()),
                          "threshold": VALUE_EDGE} if len(big) else None),
        "disagreement_table": table,
        "different_winners": ({"games": int(len(flips)), "model_side_win_rate": float(((flips["edge_home"] > 0) == (flips["home_won"] == 1)).mean())} if len(flips) else None),
        "buckets": buckets, "by_season": by_season, "recent": [row(r) for _, r in recent.head(150).iterrows()],
        "research": research_facts(df), "candidates": stats.get("candidates"), "feature_set": stats.get("feature_set"),
        "features": stats.get("features"), "coefficients": stats.get("coefficients"), "test_seasons": stats.get("test_seasons"),
        "market_summary": stats.get("market"), "home_win_rate": stats.get("home_win_rate"),
    }


# ----------------------------------------------------------------------------------------------
# init / background
# ----------------------------------------------------------------------------------------------
def init_ncaab_state(db_path, season):
    print("Training NCAAB model on completed games...")
    try:
        model, df, stats = evaluate(db_path)
    except Exception as e:
        print(f"NCAAB model training failed ({e}) -- NCAAB section will show 'not ready'")
        return
    results, teams_df = load_results(db_path)
    _, engine = ing.build_feature_rows(results)
    teams = {r["team_id"]: r for r in teams_df.to_dict("records")}
    cur = df[df["season"] == season]
    rec = {}
    for _, g in cur.iterrows():
        for tid, won in ((g["home_id"], g["home_won"]), (g["away_id"], 1 - g["home_won"])):
            r = rec.setdefault(tid, [0, 0])
            r[0 if won else 1] += 1
    team_list = []
    for tid, t in teams.items():
        e = engine.teams.get(tid)
        team_list.append({"id": tid, "name": t["name"], "short": t["short"], "abbr": t["abbr"], "logo": t["logo"], "color": t["color"],
                          "conference": t["conference"], "record": {"wins": rec.get(tid, [0, 0])[0], "losses": rec.get(tid, [0, 0])[1]},
                          "elo": round(e.elo) if e and e.gp else None, "margin": round(ing._margin(e), 1) if e and e.gp else None,
                          "games": e.gp if e else 0})
    try:
        record = compute_pick_accuracy(df, 2024, stats, teams)
    except Exception as e:
        print(f"NCAAB pick-accuracy tracking failed: {e}")
        record = {"available": False, "reason": "Track record couldn't be calculated right now."}
    for key, empty in (("predictions", {}),):          # everything the routes read must exist BEFORE `ready` flips
        NCAAB_STATE.setdefault(key, empty)
    NCAAB_STATE.update(model=model, stats=stats, engine=engine, teams=teams, team_list=team_list, df_games=cur, record=record,
                       season=season, db_path=db_path, ready=True)
    print(f"NCAAB ready: {stats['n_games']} games trained on, features {stats['features']}, walk-forward accuracy {stats['model_accuracy']:.1%}")
    refresh_predictions()


def ncaab_refresh_loop(db_path, season, interval_hours=12):
    while True:
        time.sleep(interval_hours * 3600)
        try:
            print("NCAAB: pulling latest games...")
            ing.build_dataset(db_path, odds_from_year=season)
            init_ncaab_state(db_path, season)
        except Exception as e:
            print(f"NCAAB data refresh failed (keeping previous data): {e}")


def ncaab_predictions_loop(interval_minutes=15):
    while True:
        time.sleep(interval_minutes * 60)
        try:
            refresh_predictions()
        except Exception as e:
            print(f"NCAAB prediction refresh failed (keeping previous): {e}")


def start_ncaab_background(db_path, season):
    def _boot():
        import os
        if os.path.exists(db_path):
            init_ncaab_state(db_path, season)           # serve what we already have right away
        try:
            ing.build_dataset(db_path, odds_from_year=season)      # then catch up on newer games
            init_ncaab_state(db_path, season)
        except Exception as e:
            print(f"NCAAB catch-up ingest failed at boot (using existing data): {type(e).__name__}: {e}")
    threading.Thread(target=_boot, daemon=True).start()
    threading.Thread(target=ncaab_refresh_loop, args=(db_path, season), daemon=True).start()
    threading.Thread(target=ncaab_predictions_loop, daemon=True).start()
    live.start_live_score_polling()


# ----------------------------------------------------------------------------------------------
# chat (no props for college basketball)
# ----------------------------------------------------------------------------------------------
_HINT = re.compile(r"\b(college|ncaa|ncaab|cbb|march madness|top 25|ap poll)\b", re.I)    # no team names: they'd hijack NBA/NFL questions


def parse_ncaab_query_regex(query, assume=False):
    q = query.lower()
    if not (assume or _HINT.search(q)):
        return None
    if re.search(r"\bprops?\b|player|points|rebounds|assists|threes|steals|blocks|\bpra\b", q):
        mode = "prop"
    elif "upset" in q:
        mode = "upset"
    elif re.search(r"value|edge|moneyline|vegas|sportsbook|bookmaker|market|differ|disagree|mispric|underpriced|odds", q):
        mode = "value"
    else:
        mode = "favorite"
    m = re.search(r"\b(\d+)\s+(?:best|top)\b", q) or re.search(r"\btop\s+(\d+)\b", q)
    count = min(10, int(m.group(1))) if m else 5
    date = None
    day = re.search(r"(today|tonight|tomorrow|yesterday)", q)
    if day:
        date = (live.eastern_today() + datetime.timedelta(days={"tomorrow": 1, "yesterday": -1}.get(day.group(1), 0))).isoformat()
    return {"sport": "ncaab", "mode": mode, "count": count, "date": date, "date_raw": date, "stat_type": None, "threshold": None, "player_name": None}


def _day_games(target_date, require_line=True):
    preds = [p for p in NCAAB_STATE["predictions"].values() if p.get("available")]
    pick = lambda day: [p for p in preds if p["date"] == day and (not require_line or p["market"].get("prob_home") is not None)]
    if target_date and pick(target_date):
        return pick(target_date), target_date
    days = sorted({p["date"] for p in preds if (not require_line or p["market"].get("prob_home") is not None)})
    return (pick(days[0]), days[0]) if days else ([], None)


def build_ncaab_picks_response(mode, count, target_date):
    if not NCAAB_STATE.get("ready"):
        return {"picks": [], "message": "College basketball data is still loading."}
    if mode == "prop":
        return {"picks": [], "message": "There are no player props for college basketball here -- only team picks. Try \"best college basketball picks tonight\"."}
    cands, day = _day_games(target_date)
    if not cands:
        return {"picks": [], "message": "No college games with a prediction and a sportsbook line right now."}
    note = f"No lined games on {target_date}; showing {day}. " if target_date and day != target_date else ""

    def favored(p):
        return p["home_win_prob"] if p["home_win_prob"] >= 0.5 else 1 - p["home_win_prob"]

    if mode == "value":
        ranked = sorted([p for p in cands if p["market"].get("edge_home") is not None], key=lambda p: -abs(p["market"]["edge_home"]))[:count]
        picks = []
        for p in ranked:
            m = p["market"]
            home = m["edge_home"] >= 0
            prob = p["home_win_prob"] if home else 1 - p["home_win_prob"]
            mkt = m["prob_home"] if home else 1 - m["prob_home"]
            picks.append({"pick": p["home" if home else "away"]["name"], "matchup": f"{p['away']['short']} @ {p['home']['short']}", "date": p["date"],
                          "probability": prob, "detail": f"model {prob:.0%} vs sportsbook {mkt:.0%} (moneyline {fmt_price(m['home_ml'] if home else m['away_ml'])})"})
        dis = (NCAAB_STATE.get("record") or {}).get("disagreement_table") or []
        big = next((t for t in dis if t["threshold"] >= VALUE_EDGE), None)
        history = (f" Heads up: in {big['games']:,} past games where the model and the sportsbook were {big['threshold'] * 100:.0f}+ points apart, the model's "
                   f"side won only {big['model_side_win_rate']:.0%} of the time -- the sportsbook was right more often.") if big else ""
        return {"picks": picks, "message": note + f"Biggest gaps between our model and the sportsbook's moneyline for {day}." + history}
    pool = [p for p in cands if favored(p) <= MAX_PICK_PROB]
    if mode == "upset":
        ranked = sorted(pool, key=lambda p: abs(p["home_win_prob"] - 0.5))[:count]
    else:
        ranked = sorted(pool, key=favored, reverse=True)[:count]
    picks = []
    for p in ranked:
        home = p["home_win_prob"] >= 0.5
        mkt = p["market"].get("prob_home")
        mk = None if mkt is None else (mkt if home else 1 - mkt)
        picks.append({"pick": p["home" if home else "away"]["name"], "matchup": f"{p['away']['short']} @ {p['home']['short']}", "date": p["date"],
                      "probability": favored(p), "detail": (f"sportsbook says {mk:.0%}" if mk is not None else "")})
    return {"picks": picks, "message": note + f"Best college basketball {'upset shots' if mode == 'upset' else 'picks'} for {day} "
                                              f"(games with a sportsbook line; lopsided mismatches left out)."}


# ----------------------------------------------------------------------------------------------
# routes
# ----------------------------------------------------------------------------------------------
def register_ncaab_routes(app):
    ready = lambda: NCAAB_STATE.get("ready")

    @app.route("/api/ncaab/games")
    def ncaab_games():
        if not ready():
            return jsonify({"ready": False, "games": [], "dates": []})
        today = live.eastern_today().isoformat()
        date = request.args.get("date") or today
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
            return jsonify({"error": "bad date"}), 400
        preds = NCAAB_STATE["predictions"].values()
        counts = {}
        for p in preds:
            c = counts.setdefault(p["date"], {"date": p["date"], "count": 0, "lined": 0})
            c["count"] += 1
            c["lined"] += 1 if p["market"].get("prob_home") is not None else 0
        games = sorted((p for p in preds if p["date"] == date), key=lambda p: p["start"])
        return jsonify({"ready": True, "updated": NCAAB_STATE.get("last_refresh"), "today": today, "date": date,
                        "dates": sorted(counts.values(), key=lambda c: c["date"]), "games": games})

    @app.route("/api/ncaab/game/<event_id>")
    def ncaab_game(event_id):
        if not ready():
            return jsonify({"error": "not ready"}), 503
        g = NCAAB_STATE["predictions"].get(event_id)
        if not g:
            return jsonify({"error": "unknown game"}), 404
        rec = NCAAB_STATE.get("record") or {}
        return jsonify({**g, "track": {"market_accuracy": rec.get("market_accuracy"), "model_accuracy": rec.get("model_accuracy_on_lined"),
                                       "lined_games": rec.get("lined_games"), "disagreement_table": rec.get("disagreement_table"),
                                       "since": rec.get("since_season")}})

    @app.route("/api/ncaab/teams")
    def ncaab_teams():
        if not ready():
            return jsonify([])
        ap = {t["team_id"]: t["rank"] for t in live.fetch_rankings()}
        return jsonify(sorted(({**t, "ap_rank": ap.get(t["id"])} for t in NCAAB_STATE["team_list"]),
                              key=lambda t: -(t["elo"] or 0)))

    @app.route("/api/ncaab/team/<team_id>")
    def ncaab_team(team_id):
        if not ready() or team_id not in NCAAB_STATE["teams"]:
            return jsonify({"error": "not ready or unknown team"}), 404
        df, teams = NCAAB_STATE["df_games"], NCAAB_STATE["teams"]
        mine = df[(df["home_id"] == team_id) | (df["away_id"] == team_id)].sort_values("game_date", ascending=False)
        rows = []
        for _, g in mine.head(40).iterrows():
            home = g["home_id"] == team_id
            ts, os_ = (g["home_score"], g["away_score"]) if home else (g["away_score"], g["home_score"])
            opp = g["away_id"] if home else g["home_id"]
            line = None if pd.isna(g.get("home_spread")) else float(g["home_spread"] * (1 if home else -1))
            rows.append({"date": g["game_date"], "is_home": bool(home), "neutral": bool(g["neutral"]), "opponent_id": opp,
                         "opponent": (teams.get(opp) or {}).get("short", opp), "logo": (teams.get(opp) or {}).get("logo"),
                         "team_score": int(ts), "opp_score": int(os_), "result": "W" if ts > os_ else "L", "line": line,
                         "covered": None if line is None else bool((ts - os_) + line > 0)})
        upcoming = []
        for p in sorted(NCAAB_STATE["predictions"].values(), key=lambda p: p["start"]):
            if p["state"] == "pre" and team_id in (p["home"]["id"], p["away"]["id"]):
                home = p["home"]["id"] == team_id
                opp = p["away"] if home else p["home"]
                upcoming.append({"date": p["date"], "start": p["start"], "is_home": home, "neutral": p["neutral"], "opponent": opp["short"],
                                 "logo": opp["logo"], "event_id": p["event_id"], "market": p["market"],
                                 "win_prob": (p["home_win_prob"] if home else 1 - p["home_win_prob"]) if p.get("available") else None})
        t = next(t for t in NCAAB_STATE["team_list"] if t["id"] == team_id)
        return jsonify({"team": t, "games": rows, "upcoming": upcoming})

    @app.route("/api/ncaab/pick_accuracy")
    def ncaab_pick_accuracy():
        if not ready():
            return jsonify({"available": False, "reason": "College basketball data is still loading."})
        return jsonify(NCAAB_STATE.get("record") or {"available": False, "reason": "Still calculating."})

    @app.route("/api/ncaab/live")
    def ncaab_live():
        games = live.get_games()
        if not games:
            return jsonify({"available": False, "reason": "No college basketball game data available right now.", "games": []})
        return jsonify({"available": True, "games": games})

    @app.route("/api/ncaab/rankings")
    def ncaab_rankings():
        return jsonify({"ranks": live.fetch_rankings()})
