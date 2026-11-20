"""
nba_props.py

Player-prop projections for the NBA: what a player is likely to record tonight, and the chance he goes
over a given line.

The projection is deliberately simple and explainable:

    expected stat  =  expected minutes  x  recency-weighted per-minute rate  x  opponent factor

  * expected minutes: recent games, newest weighted most (so a role change shows up quickly)
  * per-minute rate: minute-weighted, exponentially decayed over the player's last ~25 games
  * opponent factor: how much the opposing defense has allowed of this stat per game, relative to the
    league (shrunk halfway to 1.0 -- opponent samples are small and noisy)

The chance of going over comes from a normal curve around that expectation. Its spread is calibrated
per stat from real residuals (SIGMA below), not guessed.

The same functions drive the live Props board and the historical backtest (nba_prop_backtest.py), which
is where we find out whether any of this actually beats DraftKings.
"""
import math
import re
import sqlite3
import unicodedata

import numpy as np
import pandas as pd

STAT_COLUMNS = {
    "points": ["PTS"], "rebounds": ["REB"], "assists": ["AST"], "threes": ["FG3M"], "steals": ["STL"], "blocks": ["BLK"],
    "pra": ["PTS", "REB", "AST"], "pr": ["PTS", "REB"], "pa": ["PTS", "AST"], "ra": ["REB", "AST"],
}
STAT_LABELS = {"points": "Points", "rebounds": "Rebounds", "assists": "Assists", "threes": "3-pointers made",
               "pra": "Pts + Reb + Ast", "pr": "Pts + Reb", "pa": "Pts + Ast", "ra": "Reb + Ast",
               "steals": "Steals", "blocks": "Blocks"}
RAW_COLUMNS = ["PTS", "REB", "AST", "FG3M", "STL", "BLK"]

MIN_GAMES = 5          # fewer prior games than this -> no projection
RATE_WINDOW = 25       # games used for the per-minute rate
RATE_HALFLIFE = 12.0
MINUTES_WINDOW = 10
MINUTES_HALFLIFE = 5.0
OPP_SHRINK = 0.5       # how much of the opponent's allowed-rate gap we believe
OPP_WINDOW = 25        # opponent's last N games

# Spread of a player's result around the projection: sigma = sqrt(A*mu + B*mu^2). Fitted on 29,565 real
# walk-forward player-games (2025-26 and 2026-27) by nba_prop_backtest.py --calibrate.
SIGMA = {"points": (3.108, 0.0), "rebounds": (1.469, 0.0), "assists": (1.298, 0.0), "threes": (1.165, 0.0),
         "steals": (1.059, 0.0), "blocks": (1.120, 0.0), "pra": (3.179, 0.0), "pr": (3.177, 0.0),
         "pa": (2.998, 0.0), "ra": (1.659, 0.0)}

# How much to trust the model versus the sportsbook's own price when both are available:
#   logit(p) = b + w_market * logit(market over prob) + w_model * logit(model over prob)
# Fitted by logistic regression on 16,825 real DraftKings props (see nba_prop_backtest.py). The backtest found
# the model adds almost nothing to the market, so w_model is tiny -- the honest probability is ~the market's.
# Replaced at startup by whatever nba_prop_backtest.json says. With no market price, the raw model probability
# is shrunk toward 50% (NO_MARKET_SHRINK) rather than trusted at face value.
BLEND = {"b": -0.083, "w_market": 0.968, "w_model": 0.075}
NO_MARKET_SHRINK = 0.35


def norm_name(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", s)
    return " ".join(re.sub(r"[^a-z ]", "", s).split())


def load_player_games(db_path):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT PLAYER_ID, PLAYER_NAME, TEAM_ABBREVIATION, GAME_ID, GAME_DATE, MATCHUP, MIN, "
                     "PTS, REB, AST, FG3M, STL, BLK, season FROM player_games", conn)
    conn.close()
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df["MIN"] = pd.to_numeric(df["MIN"], errors="coerce").fillna(0.0)
    df["name_key"] = df["PLAYER_NAME"].map(norm_name)
    return df.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)


def stat_value(df, stat):
    return df[STAT_COLUMNS[stat]].sum(axis=1)


def load_team_allowed(db_path):
    """One row per team-game: what that team's DEFENSE allowed (the opponent's totals)."""
    conn = sqlite3.connect(db_path)
    tg = pd.read_sql("SELECT GAME_ID, GAME_DATE, TEAM_ABBREVIATION, season, PTS, REB, AST, FG3M, STL, BLK FROM team_games", conn)
    conn.close()
    tg["GAME_DATE"] = pd.to_datetime(tg["GAME_DATE"])
    g = tg.merge(tg, on="GAME_ID", suffixes=("", "_opp"))
    g = g[g["TEAM_ABBREVIATION"] != g["TEAM_ABBREVIATION_opp"]]
    out = g[["GAME_ID", "GAME_DATE", "TEAM_ABBREVIATION", "season"]].copy()
    for c in RAW_COLUMNS:
        out[c] = g[c + "_opp"].values              # allowed = the opponent's production against this team
    return out.sort_values(["TEAM_ABBREVIATION", "GAME_DATE"]).reset_index(drop=True)


def season_of(date):
    """NBA season start year for a date (the season starts in the fall)."""
    return date.year if date.month >= 8 else date.year - 1


class Defense:
    """How much each team's defense allows, relative to the league -- pre-indexed so the backtest can ask for
    thousands of (team, date) combinations quickly.

    factor() = 1 + OPP_SHRINK * (ratio - 1), where ratio is what the team allowed per game over its last
    OPP_WINDOW games divided by what the league allowed per game so far that season. Only games BEFORE the
    asked-about date are used."""

    def __init__(self, allowed):
        a = allowed.sort_values("GAME_DATE")
        self.team = {}
        for t, g in a.groupby("TEAM_ABBREVIATION"):
            self.team[t] = (g["GAME_DATE"].to_numpy(), {c: g[c].to_numpy(float) for c in RAW_COLUMNS})
        self.season = {}
        for s, g in a.groupby("season"):
            self.season[int(s)] = (g["GAME_DATE"].to_numpy(), {c: np.cumsum(g[c].to_numpy(float)) for c in RAW_COLUMNS})

    def factor(self, team, stat, before_date=None):
        if team not in self.team:
            return 1.0
        cols = STAT_COLUMNS[stat]
        dates, vals = self.team[team]
        idx = len(dates) if before_date is None else int(np.searchsorted(dates, np.datetime64(before_date), side="left"))
        lo = max(0, idx - OPP_WINDOW)
        if idx - lo < 5:
            return 1.0
        mine = sum(vals[c][lo:idx] for c in cols).mean()
        season = season_of(pd.Timestamp(before_date).date()) if before_date is not None else max(self.season)
        if season not in self.season:
            return 1.0
        sd, cum = self.season[season]
        j = len(sd) if before_date is None else int(np.searchsorted(sd, np.datetime64(before_date), side="left"))
        if j < 30:
            return 1.0
        league = sum(cum[c][j - 1] for c in cols) / j
        if not league:
            return 1.0
        return 1.0 + OPP_SHRINK * (mine / league - 1.0)


def _decay_weights(n, halflife):
    ages = np.arange(n - 1, -1, -1)            # newest game has age 0
    return 0.5 ** (ages / halflife)


def project_arrays(mins, vals, stat, opp_factor=1.0):
    """mins/vals: this player's games (only ones he played), oldest first, strictly before the target game."""
    n = len(mins)
    if n < MIN_GAMES:
        return None
    rw = _decay_weights(min(n, RATE_WINDOW), RATE_HALFLIFE)
    v, m = vals[-len(rw):], mins[-len(rw):]
    rate = float((rw * v).sum() / max((rw * m).sum(), 1e-9))          # minute-weighted per-minute rate
    mw = _decay_weights(min(n, MINUTES_WINDOW), MINUTES_HALFLIFE)
    exp_min = float((mw * mins[-len(mw):]).sum() / mw.sum())
    mu = rate * exp_min * opp_factor
    a, b = SIGMA[stat]
    sigma = math.sqrt(a * max(mu, 0.1) + b * mu * mu)
    return {"mu": mu, "sigma": sigma, "exp_min": exp_min, "rate": rate, "games": int(n),
            "season_avg": float(vals.mean()), "last5_avg": float(vals[-5:].mean()), "opp_factor": opp_factor}


def project(hist, stat, opp_factor=1.0):
    """hist: ONE player's games strictly before the target game, oldest first. Returns a dict or None."""
    played = hist[hist["MIN"] > 0]
    return project_arrays(played["MIN"].to_numpy(dtype=float), stat_value(played, stat).to_numpy(dtype=float), stat, opp_factor)


# --- teammate absences ("next man up") ----------------------------------------------------------------------------
# When a rotation player is out, his production gets spread over the teammates. Measured on 44,000 real player-games
# (2024-26, walk-forward): a player's result minus his projection rises steadily with
#       x = (what the absent teammates usually produce, discounted by how much of the player's recent window they
#            already missed) x (the player's share of the available teammates' production)
# and the fitted pass-through (slope k, per stat) improved the projection out of sample (points MAE 4.590 -> 4.550 on
# 2025 after fitting on 2024; 4.429 -> 4.381 on 2026 after fitting on 2024-25). The uplift is k * (x - x_ref): x_ref is the
# typical x, because a night with NO listed absences runs slightly below a projection built from games that had them.
import os as _os
ABSENCE_ENABLED = _os.environ.get("PROPS_ABSENCE", "1") != "0"      # set PROPS_ABSENCE=0 on the host to switch the uplift off
ABSENCE_K = {"points": 0.39, "rebounds": 0.34, "assists": 0.38, "threes": 0.25}
ABSENCE_REF = {"points": 1.07, "rebounds": 0.42, "assists": 0.24, "threes": 0.16}
ABS_WINDOW, ABS_HALFLIFE, ABS_MIN_MINUTES = 25, 12.0, 15.0
_ABS_COLS = {"points": "PTS", "rebounds": "REB", "assists": "AST", "threes": "FG3M"}


class TeamAvailability:
    """One team's absences tonight: who is out, what each usually produces, and how the rest would share it."""

    def __init__(self, player_df, team, out_ids):
        t = player_df[(player_df["TEAM_ABBREVIATION"] == team) & (player_df["MIN"] > 0)]
        games = t.groupby("GAME_ID")["GAME_DATE"].first().sort_values()
        self.out = []                       # [{"pid", "name", "weight", "avg": {stat: per game}}]
        self.avg10 = {}                     # pid -> {stat: average over his last 10 games with the team}  (available teammates)
        self.names = {}
        if len(games) < 8:
            return
        last = list(games.index[-ABS_WINDOW:])
        w = 0.5 ** ((len(last) - 1 - np.arange(len(last))) / ABS_HALFLIFE)
        recent_ids = set(games.index[-10:])
        for pid, g in t.groupby("PLAYER_ID"):
            g = g.sort_values("GAME_DATE")
            pid = int(pid)
            self.names[pid] = g["PLAYER_NAME"].iloc[-1]
            in_recent = set(g["GAME_ID"]) & recent_ids
            if pid in out_ids:
                hist = g.tail(15)
                if len(g) < 5 or not in_recent or hist["MIN"].mean() < ABS_MIN_MINUTES:
                    continue
                present = np.array([gid in set(g["GAME_ID"]) for gid in last], dtype=float)
                self.out.append({"pid": pid, "name": g["PLAYER_NAME"].iloc[-1], "weight": float((w * present).sum() / w.sum()),
                                 "avg": {s: float(hist[c].mean()) for s, c in _ABS_COLS.items()}})
            elif in_recent:
                h = g.tail(10)
                self.avg10[pid] = {s: float(h[c].mean()) for s, c in _ABS_COLS.items()}

    def uplift(self, pid, stat):
        """(extra stat expected tonight, [names of the absent players behind it]); (0.0, []) when no stat here is calibrated."""
        comps = ["points", "rebounds", "assists"] if stat == "pra" else {"pr": ["points", "rebounds"], "pa": ["points", "assists"],
                                                                      "ra": ["rebounds", "assists"]}.get(stat, [stat])
        if any(c not in ABSENCE_K for c in comps) or pid not in self.avg10:
            return 0.0, []
        total, who = 0.0, set()
        for c in comps:
            den = sum(v[c] for q, v in self.avg10.items())
            if den <= 0:
                continue
            share = self.avg10[pid][c] / den
            lost = sum(o["avg"][c] * o["weight"] for o in self.out if o["pid"] != pid)
            total += ABSENCE_K[c] * (lost * share - ABSENCE_REF[c])
        for o in self.out:
            if o["pid"] != pid and o["weight"] >= 0.3:
                who.add(o["name"])
        return total, sorted(who)


def sigma_for(stat, mu):
    a, b = SIGMA[stat]
    return math.sqrt(a * max(mu, 0.1) + b * mu * mu)


def prob_over(mu, sigma, line):
    """P(stat > line) for a half-point line, from the normal curve (the .5 puts the boundary between integers)."""
    z = (line - mu) / sigma
    return 0.5 * math.erfc(z / math.sqrt(2))


def _logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def calibrated_over(p_model, market_over):
    """Honest chance of the over: the market's price blended with the model, weighted by how well each has done."""
    if market_over is None:
        z = NO_MARKET_SHRINK * _logit(p_model)
    else:
        z = BLEND["b"] + BLEND["w_market"] * _logit(market_over) + BLEND["w_model"] * _logit(p_model)
    return 1 / (1 + math.exp(-z))


def american_to_prob(price):
    if price is None or (isinstance(price, float) and math.isnan(price)):
        return None
    return 100 / (price + 100) if price > 0 else -price / (-price + 100)


def devig(over_price, under_price):
    """The market's own win chance for each side after removing the sportsbook's margin."""
    po, pu = american_to_prob(over_price), american_to_prob(under_price)
    if po is None or pu is None:
        return None, None
    tot = po + pu
    return po / tot, pu / tot


def payout(price):
    """Profit on a 1-unit stake if the bet wins."""
    return price / 100 if price > 0 else 100 / -price
