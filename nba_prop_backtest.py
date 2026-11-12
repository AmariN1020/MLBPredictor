"""
nba_prop_backtest.py

Does the NBA prop model beat DraftKings? Two steps, both on REAL data:

  1. CALIBRATE  -- replay every player-game of the last two seasons (projection uses only games before it),
                   and fit how widely real results scatter around the projection (the SIGMA constants in
                   nba_props.py), and how the projection compares with naive averages.
  2. LINE BACKTEST -- for every finished game this season, pull the prop board DraftKings left up (ESPN keeps
                   it, with prices), project each line using only earlier games, and grade it against the
                   real box score at the real price. Reports hit rate vs break-even, flat-stake ROI, and
                   calibration -- for the model's picks, for the "believable" subset, and for baselines
                   (always over, always under, "just take the market's favorite side").

Usage:
    python3 nba_prop_backtest.py --db nba_real.db            # prints everything, writes nba_prop_backtest.json
    python3 nba_prop_backtest.py --db nba_real.db --calibrate  # also prints SIGMA constants to paste into nba_props.py
"""
import argparse
import datetime
import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import nba_prop_lines
import nba_props as P

STATS = list(P.STAT_COLUMNS)


def player_arrays(pg):
    """{player_id: dict of numpy arrays for games he played, oldest first}."""
    out = {}
    for pid, g in pg.groupby("PLAYER_ID"):
        g = g[g["MIN"] > 0].sort_values("GAME_DATE")
        if len(g) < P.MIN_GAMES + 1:
            continue
        raw = {c: g[c].to_numpy(float) for c in P.RAW_COLUMNS}
        out[int(pid)] = {
            "dates": g["GAME_DATE"].to_numpy(), "season": g["season"].to_numpy(), "mins": g["MIN"].to_numpy(float),
            "game_id": g["GAME_ID"].to_numpy(), "name_key": g["name_key"].iloc[0], "name": g["PLAYER_NAME"].iloc[-1],
            "opp": np.array([m.split()[-1] for m in g["MATCHUP"]]),
            "vals": {s: sum(raw[c] for c in P.STAT_COLUMNS[s]) for s in STATS},
        }
    return out


def project_at(pa, i, stat, defense):
    """Projection for the player's i-th game using only games 0..i-1."""
    f = defense.factor(pa["opp"][i], stat, before_date=pa["dates"][i]) if defense else 1.0
    return P.project_arrays(pa["mins"][:i], pa["vals"][stat][:i], stat, f)


# ------------------------------------------------------------------------------------------------
def calibrate(arrays, defense, eval_seasons):
    rec = {s: [] for s in STATS}      # (mu, actual, season_avg_before, last5_before)
    for pa in arrays.values():
        for i in range(P.MIN_GAMES, len(pa["mins"])):
            if int(pa["season"][i]) not in eval_seasons:
                continue
            for s in STATS:
                r = project_at(pa, i, s, defense)
                if r:
                    rec[s].append((r["mu"], pa["vals"][s][i], r["season_avg"], r["last5_avg"]))
    sigma, rows = {}, []
    for s, lst in rec.items():
        a = np.array(lst)
        mu, act = a[:, 0], a[:, 1]
        res2 = (act - mu) ** 2
        lr = LinearRegression(positive=True, fit_intercept=False).fit(np.column_stack([mu, mu ** 2]), res2)
        sigma[s] = (float(max(lr.coef_[0], 0.05)), float(max(lr.coef_[1], 0.0)))
        rows.append({"stat": s, "n": len(a), "mae_model": float(np.abs(act - mu).mean()),
                     "mae_season_avg": float(np.abs(act - a[:, 2]).mean()), "mae_last5": float(np.abs(act - a[:, 3]).mean()),
                     "bias": float((act - mu).mean())})
    return sigma, rows


# ------------------------------------------------------------------------------------------------
def settle(actual, line, price):
    """+profit/-1 for a bet that the stat goes over (price = over's price) -- or None for a push."""
    return None if actual == line else (P.payout(price) if actual > line else -1.0)


def run_line_backtest(db, arrays, defense, season):
    conn = sqlite3.connect(db)
    games = pd.read_sql("SELECT game_id, espn_event_id, game_date FROM real_games WHERE season=? AND espn_event_id IS NOT NULL", conn, params=[season])
    pg = pd.read_sql("SELECT GAME_ID, PLAYER_ID, PLAYER_NAME FROM player_games WHERE season=?", conn, params=[season])
    conn.close()
    print(f"Pulling the prop boards DraftKings left up for {len(games)} finished games...")
    with ThreadPoolExecutor(6) as ex:
        boards = list(ex.map(lambda e: nba_prop_lines.fetch_game_props(e), games["espn_event_id"]))
    aids = sorted({l["athlete_id"] for b in boards for l in b})
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(nba_prop_lines.resolve_athlete, aids))

    # (game_id, normalized name) -> player id, from the real box scores
    pg["name_key"] = pg["PLAYER_NAME"].map(P.norm_name)
    pid_of = {(r.GAME_ID, r.name_key): int(r.PLAYER_ID) for r in pg.itertuples()}
    rows = []
    for (_, g), board in zip(games.iterrows(), boards):
        for l in board:
            info = nba_prop_lines._athletes.get(l["athlete_id"])
            if not info:
                continue
            pid = pid_of.get((g["game_id"], P.norm_name(info["name"])))
            if pid is None or pid not in arrays:
                continue                                    # did not play (void) or too few games to project
            pa = arrays[pid]
            hit = np.where(pa["game_id"] == g["game_id"])[0]
            if not len(hit) or hit[0] < P.MIN_GAMES:
                continue
            i = int(hit[0])
            r = project_at(pa, i, l["stat_type"], defense)
            if not r or l["over_price"] is None or l["under_price"] is None:
                continue
            actual = float(pa["vals"][l["stat_type"]][i])
            p_over = P.prob_over(r["mu"], r["sigma"], l["line"])
            mo, mu_ = P.devig(l["over_price"], l["under_price"])
            ev_o = p_over * P.payout(l["over_price"]) - (1 - p_over)
            ev_u = (1 - p_over) * P.payout(l["under_price"]) - p_over
            side = "over" if ev_o >= ev_u else "under"
            ratio = r["mu"] / l["line"] if l["line"] else 1.0
            rows.append({"stat": l["stat_type"], "line": l["line"], "over_price": l["over_price"], "under_price": l["under_price"],
                         "actual": actual, "mu": r["mu"], "p_over": p_over, "mkt_over": mo, "side": side,
                         "ev": max(ev_o, ev_u), "games": r["games"], "big_gap": bool(ratio > 1.35 or ratio < 1 / 1.35),
                         "low_sample": bool(r["games"] < 8), "date": g["game_date"]})
    return pd.DataFrame(rows)


def summarize(df):
    d = df[df["actual"] != df["line"]].copy()                  # drop pushes
    d["over_won"] = d["actual"] > d["line"]
    d["won"] = np.where(d["side"] == "over", d["over_won"], ~d["over_won"])
    d["price"] = np.where(d["side"] == "over", d["over_price"], d["under_price"])
    d["profit"] = np.where(d["won"], d["price"].map(P.payout), -1.0)
    d["be"] = d["price"].map(P.american_to_prob)                # break-even probability at the real price
    d["p_side"] = np.where(d["side"] == "over", d["p_over"], 1 - d["p_over"])
    d["mkt_side"] = np.where(d["side"] == "over", d["mkt_over"], 1 - d["mkt_over"])
    d["edge"] = d["p_side"] - d["mkt_side"]

    def block(sub):
        return None if sub.empty else {"props": int(len(sub)), "hit_rate": float(sub["won"].mean()),
                                       "breakeven": float(sub["be"].mean()), "roi": float(sub["profit"].mean()),
                                       "units": float(sub["profit"].sum())}

    believable = d[~d["big_gap"] & ~d["low_sample"]]
    over_bets = d.assign(won=d["over_won"], price=d["over_price"])
    over_bets["profit"] = np.where(over_bets["won"], over_bets["price"].map(P.payout), -1.0)
    under_bets = d.assign(won=~d["over_won"], price=d["under_price"])
    under_bets["profit"] = np.where(under_bets["won"], under_bets["price"].map(P.payout), -1.0)
    mk = d.assign(side=np.where(d["mkt_over"] >= 0.5, "over", "under"))
    mk["won"] = np.where(mk["side"] == "over", mk["over_won"], ~mk["over_won"])
    mk["price"] = np.where(mk["side"] == "over", mk["over_price"], mk["under_price"])
    mk["profit"] = np.where(mk["won"], mk["price"].map(P.payout), -1.0)
    mk["be"] = mk["price"].map(P.american_to_prob)

    bins = []
    for lo, hi in ((0.5, 0.55), (0.55, 0.6), (0.6, 0.65), (0.65, 0.7), (0.7, 1.01)):
        b = d[(d["p_side"] >= lo) & (d["p_side"] < hi)]
        if len(b):
            bins.append({"range": f"{lo:.0%}-{min(hi, 1):.0%}", "props": int(len(b)), "model_avg": float(b["p_side"].mean()),
                         "market_avg": float(b["mkt_side"].mean()), "actual_hit_rate": float(b["won"].mean())})
    return {
        "props_graded": int(len(d)), "pushes": int(len(df) - len(d)),
        "model_picks": block(d), "believable_only": block(believable),
        "edge_3pt": block(d[d["edge"] >= 0.03]), "edge_6pt": block(d[d["edge"] >= 0.06]),
        "always_over": block(over_bets), "always_under": block(under_bets), "market_favorite_side": block(mk),
        "by_stat": {s: block(g) for s, g in d.groupby("stat")}, "calibration": bins,
        "over_hit_rate_overall": float(d["over_won"].mean()),
        "blend": fit_blend(d),
    }


def fit_blend(d):
    """Weights for blending market and model (see nba_props.BLEND), with an out-of-sample check on the 2nd half."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    x = np.column_stack([lg(d["mkt_over"]), lg(d["p_over"])])
    y = d["over_won"].astype(int)
    full = LogisticRegression(C=1000).fit(x, y)
    days = sorted(d["date"].unique())
    cut = days[len(days) // 2]
    tr, te = d["date"] < cut, d["date"] >= cut
    half = LogisticRegression(C=1000).fit(x[tr.to_numpy()], y[tr])
    both = log_loss(y[te], half.predict_proba(x[te.to_numpy()])[:, 1])
    mkt_only = LogisticRegression(C=1000).fit(x[tr.to_numpy()][:, :1], y[tr])
    return {"b": float(full.intercept_[0]), "w_market": float(full.coef_[0][0]), "w_model": float(full.coef_[0][1]),
            "test_log_loss_blend": float(both),
            "test_log_loss_market": float(log_loss(y[te], mkt_only.predict_proba(x[te.to_numpy()][:, :1])[:, 1])),
            "test_log_loss_model_raw": float(log_loss(y[te], d["p_over"][te].clip(0.001, 0.999))),
            "test_props": int(te.sum())}


def show(label, b):
    if not b:
        return
    print(f"  {label:<26} {b['props']:>6} props   hit {b['hit_rate']:.1%}  (break-even {b['breakeven']:.1%})   "
          f"ROI {b['roi']:+.1%}   {b['units']:+.1f} units")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="nba_real.db")
    ap.add_argument("--season", type=int, default=2026)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "nba_prop_backtest.json"))
    args = ap.parse_args()

    pg = P.load_player_games(args.db)
    defense = P.Defense(P.load_team_allowed(args.db))
    arrays = player_arrays(pg)
    print(f"{len(arrays)} players with enough games.")

    cal_rows = None
    if args.calibrate:
        print("\nCalibrating spread (walk-forward over the last two seasons)...")
        sigma, cal_rows = calibrate(arrays, defense, {args.season - 1, args.season})
        print("SIGMA = {" + ", ".join(f'"{s}": ({a:.3f}, {b:.4f})' for s, (a, b) in sigma.items()) + "}")
        print(f"\n{'stat':<9}{'games':>8}{'MAE model':>11}{'season avg':>12}{'last 5':>9}{'bias':>8}")
        for r in cal_rows:
            print(f"{r['stat']:<9}{r['n']:>8}{r['mae_model']:>11.3f}{r['mae_season_avg']:>12.3f}{r['mae_last5']:>9.3f}{r['bias']:>8.3f}")

    df = run_line_backtest(args.db, arrays, defense, args.season)
    if df.empty:
        print("No lines could be graded.")
        return
    res = summarize(df)
    print(f"\nGraded {res['props_graded']} real DraftKings props from {df['date'].nunique()} game days "
          f"({res['pushes']} pushes dropped). Overs hit {res['over_hit_rate_overall']:.1%} overall.\n")
    for label, key in (("model's pick (best EV side)", "model_picks"), ("believable lines only", "believable_only"),
                       ("model edge >= 3 pts", "edge_3pt"), ("model edge >= 6 pts", "edge_6pt"),
                       ("always over", "always_over"), ("always under", "always_under"),
                       ("market's favorite side", "market_favorite_side")):
        show(label, res[key])
    print("\n  calibration (model's chosen side):")
    for b in res["calibration"]:
        print(f"    model says {b['range']:<8} ({b['props']:>5} props): model avg {b['model_avg']:.1%}, market avg {b['market_avg']:.1%}, actual {b['actual_hit_rate']:.1%}")
    print("\n  by stat:")
    for s, b in res["by_stat"].items():
        show(s, b)
    res["generated"] = datetime.date.today().isoformat()
    res["season"] = args.season
    res["game_days"] = int(df["date"].nunique())
    if cal_rows:
        res["projection_accuracy"] = cal_rows
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
