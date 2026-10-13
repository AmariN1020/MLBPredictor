"""
nfl_prop_record.py

A real, forward-looking record of how the prop board does -- instead of reconstructing a past
week after the fact (which can quietly use information that wasn't known at kickoff).

Every hourly refresh, each line whose game hasn't started is written (and re-written, so the
last write is as close to kickoff as the refresh cadence allows) to a small sqlite file kept
beside the NFL database. The moment a game is no longer "pre" its rows stop changing: that is the
frozen board. Once the game is final and the player's box score is in, the row is graded.

Kept in its own file (not inside nfl_real.db) because that database is rebuilt/reseeded on its
own schedule -- a record of past boards must survive that.

Grading: a pick is "right" if the player's actual stat landed on the side we leaned versus the
book's line (lines end in .5, so there are no pushes). A player with no box-score row that week
is voided, not counted either way -- a book would void it too.
"""
import datetime
import os
import sqlite3
import threading

import pandas as pd

TOP_N = 50
_lock = threading.Lock()

STAT_COLUMNS = ("passing_yards", "passing_tds", "passing_interceptions", "rushing_yards", "rushing_tds",
                "receiving_yards", "receiving_tds", "receptions")


def _path(nfl_db_path):
    return os.path.join(os.path.dirname(os.path.abspath(nfl_db_path)), "nfl_prop_record.db")


def _connect(nfl_db_path):
    c = sqlite3.connect(_path(nfl_db_path))
    c.execute("""CREATE TABLE IF NOT EXISTS snapshots (
        season INTEGER, week INTEGER, event_id TEXT, player TEXT, stat_type TEXT, label TEXT,
        team TEXT, opponent TEXT, line REAL, projection REAL, prob_over REAL,
        flagged INTEGER, frozen_at TEXT, actual REAL, void INTEGER DEFAULT 0, graded_at TEXT,
        PRIMARY KEY (season, event_id, player, stat_type))""")
    return c


def _rank_key(row):
    """Same ordering the Props tab uses: believable leans first, strongest first."""
    return (bool(row["flagged"]), -abs(row["prob_over"] - 0.5))


def freeze(board, predictions, season, nfl_db_path):
    """Write/refresh every not-yet-started line that has a projection. Returns how many."""
    week_of = {}
    for p in predictions.values():
        week_of[frozenset((p["home_team"], p["away_team"]))] = p["week"]
    now = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    rows = []
    for e in board:
        if e.get("game_state") != "pre" or "prob_over" not in e:
            continue
        week = week_of.get(frozenset((e.get("team"), e.get("opponent"))))
        if week is None:
            continue
        rows.append((season, week, e["event_id"], e["our_name"], e["stat_type"], e["label"], e["team"],
                     e["opponent"], e["line"], e["projection"], e["prob_over"],
                     int(bool(e.get("big_gap") or e.get("qb_changed"))), now))
    if not rows:
        return 0
    with _lock:
        c = _connect(nfl_db_path)
        c.executemany("""INSERT OR REPLACE INTO snapshots
            (season, week, event_id, player, stat_type, label, team, opponent, line, projection,
             prob_over, flagged, frozen_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""", rows)
        c.commit()
        c.close()
    return len(rows)


def grade(season, nfl_db_path):
    """Grade every frozen row whose game is final and whose stats are in. Returns rows graded."""
    with _lock:
        rec = _connect(nfl_db_path)
        pending = pd.read_sql("SELECT rowid AS rid, * FROM snapshots WHERE season=? AND graded_at IS NULL",
                              rec, params=[season])
        if pending.empty:
            rec.close()
            return 0
        src = sqlite3.connect(nfl_db_path)
        finals = pd.read_sql("SELECT week, home_team, away_team FROM real_games WHERE season=? AND home_score IS NOT NULL",
                             src, params=[season])
        stats = pd.read_sql("SELECT player_display_name AS player, week, "
                            + ", ".join(STAT_COLUMNS) + " FROM player_games WHERE season=?", src, params=[season])
        src.close()
        done = {(int(r.week), frozenset((r.home_team, r.away_team))) for r in finals.itertuples()}
        lookup = stats.drop_duplicates(["player", "week"]).set_index(["player", "week"]).sort_index()
        now = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
        graded = 0
        for r in pending.itertuples():
            if (int(r.week), frozenset((r.team, r.opponent))) not in done:
                continue
            key = (r.player, int(r.week))
            if key in lookup.index:
                val = lookup.loc[key]
                rec.execute("UPDATE snapshots SET actual=?, void=0, graded_at=? WHERE rowid=?",
                            (float(val[r.stat_type]), now, int(r.rid)))
            else:
                rec.execute("UPDATE snapshots SET actual=NULL, void=1, graded_at=? WHERE rowid=?", (now, int(r.rid)))
            graded += 1
        rec.commit()
        rec.close()
    return graded


def update(board, predictions, season, nfl_db_path):
    frozen = freeze(board, predictions, season, nfl_db_path)
    graded = grade(season, nfl_db_path)
    print(f"prop record: froze {frozen} pre-game lines, graded {graded}")


def summary(season, nfl_db_path):
    """Top-50-per-week hit rates, overall and by week, from the frozen boards."""
    try:
        with _lock:
            c = _connect(nfl_db_path)
            df = pd.read_sql("SELECT * FROM snapshots WHERE season=?", c, params=[season])
            c.close()
    except Exception:
        return {"available": False}
    if df.empty:
        return {"available": False, "frozen_lines": 0}

    def hit(r):
        return (r["actual"] > r["line"]) == (r["prob_over"] >= 0.5)

    weeks, tot_hit, tot_n, tot_void = [], 0, 0, 0
    for week, wk in df.groupby("week"):
        ranked = sorted((r for _, r in wk.iterrows()), key=_rank_key)[:TOP_N]
        # pd.notna, not truthiness: a missing value read back from sqlite is NaN, which is truthy
        graded = [r for r in ranked if pd.notna(r["graded_at"]) and not r["void"]]
        voided = sum(1 for r in ranked if pd.notna(r["graded_at"]) and r["void"])
        pending = sum(1 for r in ranked if pd.isna(r["graded_at"]))
        h = sum(1 for r in graded if hit(r))
        weeks.append({"week": int(week), "right": h, "graded": len(graded), "void": voided, "pending": pending,
                      "rate": (h / len(graded)) if graded else None})
        tot_hit += h
        tot_n += len(graded)
        tot_void += voided
    all_graded = df[df["graded_at"].notna() & (df["void"] == 0)]
    under_rate = float((all_graded["actual"] <= all_graded["line"]).mean()) if len(all_graded) else None
    return {"available": tot_n > 0, "top_n": TOP_N, "weeks": sorted(weeks, key=lambda w: w["week"]),
            "right": tot_hit, "graded": tot_n, "void": tot_void,
            "rate": (tot_hit / tot_n) if tot_n else None,
            "frozen_lines": int(len(df)), "all_lines_under_rate": under_rate}
