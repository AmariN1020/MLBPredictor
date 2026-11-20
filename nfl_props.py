"""
nfl_props.py

Player prop projections for QB/RB/WR/TE stats (passing yards, passing TDs, rushing yards,
receiving yards, receptions, etc.) at any threshold ("250+ passing yards", "1+ passing TD",
"75+ receiving yards" -- any number, any of these stats).

Same matchup philosophy as the MLB batter props (app.py's blend_matchup_probability): a
player's own rate gets a SMALLER, dampened adjustment for the specific defense they're
facing, rather than either ignoring the matchup or letting one extreme defense swing the
number fully -- because just like one bad pitcher's season isn't the batter's whole story,
one defense's allowed-rate is real signal but not the dominant one.

Two statistical families, chosen per stat:
  - "yardage" (passing/rushing/receiving yards): continuous, modeled as Normal(mean, std)
    from the player's own game log -- yardage totals cluster around a mean with real
    game-to-game spread, not a fixed number of independent yes/no trials.
  - "count" (TDs, receptions): modeled as Poisson(rate), same reasoning as the MLB
    RBI/total_bases props -- small whole-number counts per game.

Defense-allowed rates are computed the same point-in-time way as everything else in this
project: for a defense, only games it already played (this season) count, using the
`opponent_team` field in player_games (a WR's 120 receiving yards against Team X IS a
measurement of Team X's pass defense that week -- no separate "defense" dataset needed).
"""
import math
import sqlite3
from collections import defaultdict

import pandas as pd

# Which family each stat belongs to, and whether it's a "volume" stat that scales with
# how much a player is used (needed to normalize the defense-allowed comparison fairly --
# comparing a starting WR1's yards to a defense's average-allowed-per-game only makes
# sense if we're comparing like-for-like usage, so we compare PER-GAME rates throughout,
# never a season total).
STAT_FAMILY = {
    "passing_yards": "yardage", "passing_tds": "count", "passing_interceptions": "count",
    "rushing_yards": "yardage", "rushing_tds": "count",
    "receiving_yards": "yardage", "receiving_tds": "count", "receptions": "count",
}
STAT_LABELS = {
    "passing_yards": "passing yards", "passing_tds": "passing touchdowns",
    "passing_interceptions": "interceptions thrown", "rushing_yards": "rushing yards",
    "rushing_tds": "rushing touchdowns", "receiving_yards": "receiving yards",
    "receiving_tds": "receiving touchdowns", "receptions": "receptions",
}
# Which position group each stat is normally asked about -- used to scope the defense-
# allowed comparison to the RIGHT position group (a defense's yards allowed to WRs and to
# RBs are very different things; comparing a WR prop against "yards allowed to any
# position" would blend two unrelated signals together).
STAT_POSITION_GROUP = {
    "passing_yards": "QB", "passing_tds": "QB", "passing_interceptions": "QB",
    "rushing_yards": "RB", "rushing_tds": "RB",
    "receiving_yards": "REC", "receiving_tds": "REC", "receptions": "REC",
}
# receiving stats are asked about for both WR and TE -- treated as one position group for
# the defense-allowed comparison (a team's "pass defense vs receivers" is usually discussed
# as one thing), but a player's OWN rate always uses only that player's own games.
POSITION_GROUP_MEMBERS = {"QB": {"QB"}, "RB": {"RB"}, "REC": {"WR", "TE"}}

DEFENSE_WEIGHT = 0.35  # same dampening philosophy/magnitude as MLB's PITCHER_WEIGHT

# --- small-sample honesty -------------------------------------------------------------
# Three or four games say very little about how much a player's yardage swings. Using only
# a player's own spread made 3-game samples look absurdly steady (a receiver with 54/66/53
# yards "had" a ~10% spread) and pushed probabilities to 0% / 100%. So the spread blends the
# player's own games with the TYPICAL spread, as if he'd also played PRIOR_GAMES average games.
# Typical spread = median std/mean per player-season (8+ games) over 2006-2026:
YARDAGE_CV = {"passing_yards": 0.32, "rushing_yards": 0.70, "receiving_yards": 0.73}
PRIOR_GAMES = 4
MIN_YARDAGE_STD = 8.0
# Rare-event counts (TDs, interceptions) get their rate pulled toward the league rate the same
# way -- 0 interceptions in 4 games doesn't make the true chance of one 0%. Receptions are
# usage-driven (a WR1's rate is real), so they're left alone.
COUNT_PRIOR_GAMES = {"passing_tds": 3, "passing_interceptions": 3, "rushing_tds": 3,
                     "receiving_tds": 3, "receptions": 0}


def _normal_sf(x, mean, std):
    """P(X >= x) for X ~ Normal(mean, std) -- survival function via the error function,
    no scipy dependency (consistent with the rest of this project)."""
    if std <= 0:
        return 1.0 if mean >= x else 0.0
    z = (x - mean) / (std * math.sqrt(2))
    return 0.5 * (1 - math.erf(z))


def _poisson_sf(threshold, lam):
    """P(X >= threshold) for X ~ Poisson(lam) -- same as app.py's poisson_prob_n_plus."""
    if lam is None or lam < 0:
        return None
    if threshold <= 0:
        return 1.0
    cdf_less = sum((lam ** k) * math.exp(-lam) / math.factorial(k) for k in range(0, threshold))
    return max(0.0, min(1.0, 1 - cdf_less))


def load_player_games(db_path, season, upto_week=None):
    conn = sqlite3.connect(db_path)
    q = "SELECT * FROM player_games WHERE season = ?"
    params = [season]
    if upto_week is not None:
        q += " AND week < ?"
        params.append(upto_week)
    df = pd.read_sql(q, conn, params=params)
    conn.close()
    return df


NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def _norm_name(s):
    return " ".join(s.replace(".", " ").lower().split())


def resolve_player(db_path, name, season, stat_type, df=None):
    """Turns whatever the user typed ("Gibbs", "jahmyr gibbs", "J. Gibbs") -- or a sportsbook's
    spelling ("Patrick Mahomes II") -- into one real player in this season's data:
    (full display name, most recent team), or None.
    An exact full-name match wins outright; otherwise every typed word (ignoring Jr./II/etc.)
    must be the start of some word in a player's name. If that still matches several players
    (e.g. "Williams"), the one with the most of THIS stat this season wins -- someone asking
    about passing yards means the quarterback, rushing yards means the back who actually runs.
    Pass df to reuse an already-loaded player_games table instead of re-reading the db."""
    cleaned = _norm_name(name)
    if not cleaned:
        return None
    if df is None:
        df = load_player_games(db_path, season)
    if df.empty:
        return None
    names = df["player_display_name"].dropna().unique()

    exact = [n for n in names if _norm_name(n) == cleaned]
    if exact:
        matches = exact
    else:
        tokens = [t for t in cleaned.split() if t not in NAME_SUFFIXES] or cleaned.split()
        matches = [n for n in names
                   if all(any(w.startswith(t) for w in _norm_name(n).split()) for t in tokens)]
    if not matches:
        return None

    sub = df[df["player_display_name"].isin(matches)]
    best = sub.groupby("player_display_name")[stat_type].apply(lambda s: s.astype(float).sum()).idxmax()
    latest = sub[sub["player_display_name"] == best].sort_values("week").iloc[-1]
    return best, latest["team"]


def compute_defense_allowed_rates(player_games_df, position_group_members):
    """{(team, position_group): per_game_mean} entering NOW (i.e. using every row already
    in player_games_df -- caller controls point-in-time-ness via the `upto_week` filter on
    load_player_games). One pass over the whole table, grouped by (opponent_team, position,
    stat) -- opponent_team's rows this season ARE opponent_team's defense's allowed stats."""
    out = {}
    for pg_name, members in position_group_members.items():
        sub = player_games_df[player_games_df["position"].isin(members)]
        if sub.empty:
            continue
        # Per-INDIVIDUAL-player-game average allowed, matching league_avg's own level of
        # aggregation exactly (also a per-player-game mean) -- summing every receiver's
        # yards in a game first would compare a team TOTAL against a per-player league
        # average and wildly overstate the matchup adjustment (caught by testing: an
        # early version of this function did exactly that and produced a 3x-inflated,
        # obviously-wrong projection for a real player).
        team_avg = sub.groupby("opponent_team")[list(STAT_FAMILY.keys())].mean()
        for team, row in team_avg.iterrows():
            out[(team, pg_name)] = row.to_dict()
    return out


PASSING_STATS = {"passing_yards", "passing_tds", "passing_interceptions"}
RECEIVING_STATS = {"receiving_yards", "receptions", "receiving_tds"}
# Rules applied by default. Chosen from replaying Weeks 4-5 of this season's real DraftKings boards
# (about 95 top-50 picks): the QB partial-game rule is principled and neutral-to-slightly-positive; the
# injury-exit rule never changed a pick; dropping a receiver's games with the old QB ("qbctx") or
# demoting such lines ("qbflag") scored WORSE (45.3% -> 41.7%), so those are off. The QB change is
# still surfaced as an informational note ("qbnote") that does not affect ranking. Small sample --
# the weekly frozen record (nfl_prop_record.py) is what will settle these properly.
DEFAULT_RULES = ("partial", "exit", "qbnote")
PARTIAL_QB_SHARE = 0.5       # a QB with under half his team's passing yards that game didn't play it
INJURY_EXIT_RATIO = 0.35     # a very low game followed by a missed game = likely left hurt


def _team_context(df):
    """Per (team, week): total team passing yards and which QB led them, plus the weeks each team
    actually played -- everything the role/partial-game rules below need, from box scores alone."""
    qb = df[(df["position"] == "QB") & df["passing_yards"].notna()]
    if qb.empty:
        return {"tot": {}, "lead": {}, "team_weeks": {}}
    g = qb.groupby(["team", "week"])
    lead_rows = qb.loc[g["passing_yards"].idxmax().values]
    return {
        "tot": g["passing_yards"].sum().to_dict(),
        "lead": lead_rows.set_index(["team", "week"])["player_id"].to_dict(),
        "team_weeks": df.groupby("team")["week"].apply(lambda s: set(s.unique())).to_dict(),
    }


def _apply_context_rules(rows, stat_type, ctx, enabled=None):
    """Drops games that don't describe the player's current role, and says what it did.
    Not a generic outlier filter -- a big game (a 62-yard rusher) is real information about role,
    so only games the player clearly didn't play in the normal way are removed:
      1. QB passing stats: games where he threw under half his team's passing yards (came in late
         or left early -- e.g. an 18-yard relief game behind the starter).
      2. Anyone else: a very low game followed by a game he missed entirely while his team played
         (he most likely left hurt).
      3. Receivers/backs on pass-game stats: games with a different QB than the team's current one,
         when at least 3 games with the current QB remain; otherwise they're kept and flagged
         qb_changed so the number is shown as low-confidence.
    Returns (rows, notes, qb_changed)."""
    enabled = DEFAULT_RULES if enabled is None else enabled
    notes, qb_changed = [], False
    rows = rows.sort_values("week")
    is_passer = stat_type in PASSING_STATS and (rows["position"] == "QB").all()

    if is_passer and "partial" in enabled:
        share = rows.apply(lambda r: (r["passing_yards"] / ctx["tot"][(r["team"], r["week"])])
                           if ctx["tot"].get((r["team"], r["week"])) else 1.0, axis=1)
        keep = share >= PARTIAL_QB_SHARE
        if (~keep).any():
            notes.append(f"{int((~keep).sum())} partial game(s) removed (came in late or left early)")
            rows = rows[keep]
    elif not is_passer and "exit" in enabled:
        vals = rows[stat_type].astype(float)
        if len(rows) >= 4:
            played_weeks = set(rows["week"])
            drop = []
            for idx, r in rows.iterrows():
                others = vals.drop(idx)
                med = others.median()
                tw = ctx["team_weeks"].get(r["team"], set())
                if med > 0 and vals[idx] < INJURY_EXIT_RATIO * med and (r["week"] + 1) in tw                         and (r["week"] + 1) not in played_weeks:
                    drop.append(idx)
            if drop and len(rows) - len(drop) >= 3:
                rows = rows.drop(drop)
                notes.append(f"{len(drop)} injury-shortened game(s) removed")

    if ({"qbctx", "qbflag", "qbnote"} & set(enabled)) and stat_type in RECEIVING_STATS and not rows.empty:
        last = rows.iloc[-1]
        team_weeks = [w for (t, w) in ctx["lead"] if t == last["team"]]
        cur_qb = ctx["lead"].get((last["team"], max(team_weeks))) if team_weeks else None
        leads = [ctx["lead"].get((r["team"], r["week"])) for _, r in rows.iterrows()]
        if cur_qb and any(l is not None and l != cur_qb for l in leads):
            same = rows[[l == cur_qb for l in leads]]
            if "qbctx" in enabled and len(same) >= 3:
                notes.append(f"{len(rows) - len(same)} game(s) with a different QB removed")
                rows = same
            elif "qbctx" in enabled or "qbflag" in enabled:
                qb_changed = True
            if "qbnote" in enabled:
                notes.append("team changed QBs this season")
    return rows, notes, qb_changed


def project_player_stat(db_path, player_name, stat_type, threshold, season, opponent_team, upto_week=None):
    """Single-player, single-stat projection against a specific upcoming opponent.
    `opponent_team` MUST be the real next opponent (from the schedule) -- deliberately a
    required argument, not inferred from the player's last game, so a bye week or a
    mid-week opponent change can never silently reuse a stale matchup.
    Returns None if we don't have enough data (fewer than 3 games this season) rather than
    guessing from a tiny sample, same guard the MLB props use."""
    df = load_player_games(db_path, season, upto_week)
    return project_from_df(df, player_name, stat_type, threshold, opponent_team)


# --- teammate absences ("next man up") ----------------------------------------------------------------------------
# Fitted on every regular-season RB/WR/TE game 2015-2022 and checked on 2023-2025 (walk-forward): a player's result minus his
# season average rises with x = (what the absent same-position teammates usually produce, discounted by the share of the
# team's games they already missed) x (the player's share of the available same-position production). Pass-through k:
#   rushing yards   0.43   (clear: top-20% absence rows were +10.7 yds over season average; MAE 28.0 -> 27.2 there)
#   receptions      0.17   (small)
#   receiving yards 0.13   (small: top-20% absence rows were +3.5 yds; overall MAE did not improve)
# The uplift is k * (x - x_ref) because games with no absences run a touch BELOW season averages built partly from games with them.
# TD counts are scaled by the same percentage change as the matching yardage.
import os as _os
ABSENCE_ENABLED = _os.environ.get("PROPS_ABSENCE", "1") != "0"      # set PROPS_ABSENCE=0 on the host to switch the uplift off
ABSENCE_K = {"rushing_yards": 0.434, "receptions": 0.169, "receiving_yards": 0.134}
ABSENCE_REF = {"rushing_yards": 0.0, "receptions": 0.1, "receiving_yards": 0.5}
ABSENCE_TD_BASE = {"rushing_tds": "rushing_yards", "receiving_tds": "receiving_yards"}
ABSENCE_POS = {"RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE"}
OUT_STATUSES = {"out", "doubtful"}


def absence_uplift(df, team, player_name, stat_type, absent_names):
    """(extra of `stat_type` expected this week, [names of absent teammates behind it]) for an RB/WR/TE whose
    teammates `absent_names` (lower-case display names) are out. (0.0, []) when nothing calibrated applies."""
    base = ABSENCE_TD_BASE.get(stat_type, stat_type)
    if base not in ABSENCE_K or not absent_names:
        return 0.0, []
    t = df[(df["team"] == team) & df["position"].isin(ABSENCE_POS)]
    weeks = sorted(df[df["team"] == team]["week"].unique())
    if len(weeks) < 3 or t.empty:
        return 0.0, []
    me = t[t["player_display_name"].str.lower() == player_name.lower()]
    if me.empty or len(me) < 3:
        return 0.0, []
    pos = ABSENCE_POS[me.iloc[-1]["position"]]
    last3 = set(weeks[-3:])
    lost, who, tot = 0.0, [], 0.0
    for pid, g in t.groupby("player_id"):
        if ABSENCE_POS[g.iloc[-1]["position"]] != pos:
            continue
        name = g.iloc[-1]["player_display_name"]
        avg = float(g[base].astype(float).mean())
        if name.lower() in absent_names:
            if len(g) >= 2 and last3 & set(g["week"]):
                weight = len(g) / len(weeks)
                lost += avg * weight
                if weight >= 0.3:
                    who.append(name)
        elif len(g) >= 3:
            tot += avg
    if tot <= 0:
        return 0.0, []
    mine = float(me[base].astype(float).mean())
    x = lost * mine / tot
    return ABSENCE_K[base] * (x - ABSENCE_REF[base]), who


def project_from_df(df, player_name, stat_type, threshold, opponent_team, allowed_cache=None, context_rules=True, absent=None):
    """Same projection as project_player_stat, but on an already-loaded player_games table
    (and an optional dict to reuse the per-position defense-allowed rates) -- lets hundreds
    of sportsbook lines be scored in one pass instead of re-reading the db for each one."""
    family = STAT_FAMILY[stat_type]
    pos_group = STAT_POSITION_GROUP[stat_type]
    members = POSITION_GROUP_MEMBERS[pos_group]

    player_rows = df[df["player_display_name"].str.lower() == player_name.lower()]
    notes, qb_changed = [], False
    if context_rules and len(player_rows):
        if allowed_cache is not None:
            ctx = allowed_cache.setdefault("_ctx", _team_context(df))
        else:
            ctx = _team_context(df)
        enabled = DEFAULT_RULES if context_rules is True else tuple(context_rules)
        player_rows, notes, qb_changed = _apply_context_rules(player_rows, stat_type, ctx, enabled)
    if len(player_rows) < 3:
        return None

    values = player_rows[stat_type].astype(float)
    n = len(values)
    player_mean, own_std = values.mean(), values.std(ddof=0) or 0.0

    league_avg = df[df["position"].isin(members)][stat_type].astype(float).mean()
    if family == "yardage":
        typical = YARDAGE_CV[stat_type] * player_mean
        player_std = max(MIN_YARDAGE_STD,
                         math.sqrt((n * own_std ** 2 + PRIOR_GAMES * typical ** 2) / (n + PRIOR_GAMES)))
    else:
        player_std = own_std
        prior = COUNT_PRIOR_GAMES.get(stat_type, 0)
        if prior and league_avg == league_avg:  # league_avg is NaN-safe check
            player_mean = (values.sum() + prior * league_avg) / (n + prior)
    if allowed_cache is not None and pos_group in allowed_cache:
        all_allowed = allowed_cache[pos_group]
    else:
        all_allowed = compute_defense_allowed_rates(df, {pos_group: members})
        if allowed_cache is not None:
            allowed_cache[pos_group] = all_allowed
    allowed = all_allowed.get((opponent_team, pos_group), {})
    opp_allowed = allowed.get(stat_type)

    if opp_allowed is not None and league_avg:
        raw_factor = opp_allowed / league_avg
        damped_factor = 1 + (raw_factor - 1) * DEFENSE_WEIGHT
    else:
        damped_factor = 1.0
    adjusted_mean = player_mean * damped_factor
    boost, boost_for = 0.0, []
    if absent:
        team = player_rows.iloc[-1]["team"]
        boost, boost_for = absence_uplift(df, team, player_name, stat_type, absent.get(team, set()))
        if boost and stat_type in ABSENCE_TD_BASE:        # TD counts move by the same percentage as the matching yardage
            base_avg = float(player_rows[ABSENCE_TD_BASE[stat_type]].astype(float).mean())
            factor = min(max(1 + boost / max(base_avg, 1.0), 0.85), 1.6)
            boost = adjusted_mean * (factor - 1)
        adjusted_mean = max(adjusted_mean + boost, 0.0)
        if boost_for and abs(boost) >= 0.05:
            unit = "yds" if family == "yardage" else ("" if stat_type != "receptions" else "rec")
            notes = list(notes) + [f"{boost:+.1f} {unit} with {', '.join(boost_for)} out".replace("  ", " ")]

    if family == "yardage":
        prob = _normal_sf(threshold, adjusted_mean, player_std)
    else:
        prob = _poisson_sf(threshold, adjusted_mean)

    return {
        "player": player_rows.iloc[-1]["player_display_name"], "team": player_rows.iloc[-1]["team"],
        "stat": stat_type, "threshold": threshold, "probability": prob,
        "season_avg": round(player_mean, 1), "matchup_adjusted_avg": round(adjusted_mean, 1),
        "opponent": opponent_team, "games_played": len(player_rows),
        "notes": notes, "qb_changed": qb_changed, "boost": round(boost, 2), "boost_for": boost_for,
    }
