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


def project_player_stat(db_path, player_name, stat_type, threshold, season, opponent_team, upto_week=None):
    """Single-player, single-stat projection against a specific upcoming opponent.
    `opponent_team` MUST be the real next opponent (from the schedule) -- deliberately a
    required argument, not inferred from the player's last game, so a bye week or a
    mid-week opponent change can never silently reuse a stale matchup.
    Returns None if we don't have enough data (fewer than 3 games this season) rather than
    guessing from a tiny sample, same guard the MLB props use."""
    df = load_player_games(db_path, season, upto_week)
    return project_from_df(df, player_name, stat_type, threshold, opponent_team)


def project_from_df(df, player_name, stat_type, threshold, opponent_team, allowed_cache=None):
    """Same projection as project_player_stat, but on an already-loaded player_games table
    (and an optional dict to reuse the per-position defense-allowed rates) -- lets hundreds
    of sportsbook lines be scored in one pass instead of re-reading the db for each one."""
    family = STAT_FAMILY[stat_type]
    pos_group = STAT_POSITION_GROUP[stat_type]
    members = POSITION_GROUP_MEMBERS[pos_group]

    player_rows = df[df["player_display_name"].str.lower() == player_name.lower()]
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

    if family == "yardage":
        prob = _normal_sf(threshold, adjusted_mean, player_std)
    else:
        prob = _poisson_sf(threshold, adjusted_mean)

    return {
        "player": player_rows.iloc[-1]["player_display_name"], "team": player_rows.iloc[-1]["team"],
        "stat": stat_type, "threshold": threshold, "probability": prob,
        "season_avg": round(player_mean, 1), "matchup_adjusted_avg": round(adjusted_mean, 1),
        "opponent": opponent_team, "games_played": len(player_rows),
    }
