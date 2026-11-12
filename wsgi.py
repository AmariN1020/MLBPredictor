"""
Production entry point (gunicorn wsgi:app).

Nothing heavy happens at import time. app.py starts _boot on the first web request (Render's
health check hits /healthz within seconds), after gunicorn has finished importing -- starting
threads during import was silently going missing on the host. Serve-first: the site is up on
the data already on disk, then catches up on new games in the background.
"""
import concurrent.futures, netrc, pickle  # noqa: F401,E401  (warm lazy imports on the main thread)
import datetime
import os
import shutil
import sqlite3
import traceback

import ingest_mlb_stats, pick_accuracy_tracker, train_on_real_data  # noqa: F401,E401
import app as A
from app import app, init_state, start_background_threads, BOOT, STATE, boot_event
from ingest_mlb_stats import build_dataset
from pick_accuracy_tracker import compute_rolling_pick_accuracy

DB = os.environ.get("DB_PATH", "mlb_real.db")
SEASON = int(os.environ.get("SEASON", "2026"))
SEED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seed", "mlb_real.db")

NFL_DB = os.environ.get("NFL_DB_PATH", "nfl_real.db")
NFL_SEED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seed", "nfl_real.db")

NCAAB_DB = os.environ.get("NCAAB_DB_PATH", "ncaab_real.db")
NCAAB_SEED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seed", "ncaab_real.db")

NBA_DB = os.environ.get("NBA_DB_PATH", "nba_real.db")
NBA_SEED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seed", "nba_real.db")

if not os.path.exists(DB):
    os.makedirs(os.path.dirname(os.path.abspath(DB)), exist_ok=True)
    shutil.copy(SEED, DB)

def _nfl_db_needs_reseed():
    """True if the persistent disk's NFL db predates the qb/rb/wr/te starter-missing
    feature (a new real_games column, backfilled across all 21 historical seasons in the
    new seed) -- without this, the live disk would just keep its old schema forever, since
    the daily refresh only re-ingests the CURRENT season, not the full history this feature
    needed to be trained on. Self-describing (checks for the actual column) rather than a
    version number, so it naturally becomes a no-op once the disk has caught up."""
    try:
        conn = sqlite3.connect(NFL_DB)
        cols = [r[1] for r in conn.execute("PRAGMA table_info(real_games)").fetchall()]
        conn.close()
        return "qb_missing_diff" not in cols
    except Exception:
        return True


if not os.path.exists(NFL_DB) or _nfl_db_needs_reseed():
    os.makedirs(os.path.dirname(os.path.abspath(NFL_DB)), exist_ok=True)
    shutil.copy(NFL_SEED, NFL_DB)

if not os.path.exists(NCAAB_DB) and os.path.exists(NCAAB_SEED):
    os.makedirs(os.path.dirname(os.path.abspath(NCAAB_DB)), exist_ok=True)
    shutil.copy(NCAAB_SEED, NCAAB_DB)

if not os.path.exists(NBA_DB) and os.path.exists(NBA_SEED):
    # The seed is a snapshot of everything stats.nba.com / ESPN gave us when it was built; the app then
    # catches up new games itself. (If the seed is missing the NBA section simply stays "not ready".)
    os.makedirs(os.path.dirname(os.path.abspath(NBA_DB)), exist_ok=True)
    shutil.copy(NBA_SEED, NBA_DB)


def _is_stale():
    try:
        conn = sqlite3.connect(DB)
        last = conn.execute("SELECT MAX(official_date) FROM real_games WHERE season=?", (SEASON,)).fetchone()[0]
        conn.close()
    except Exception:
        return True
    return last is None or last < (datetime.date.today() - datetime.timedelta(days=1)).isoformat()


def _boot():
    try:
        boot_event("init_state starting")
        BOOT["stage"] = "init_state (training model + loading live MLB data)"
        init_state(DB, SEASON)
        boot_event("init_state done -> site is ready")
        BOOT["stage"] = "starting background threads"
        start_background_threads(DB, SEASON, daily_ingest=True)
        BOOT["stage"] = "ready (catching up new games in the background)"
        if _is_stale():
            boot_event("catch-up ingest starting")
            today = datetime.date.today()
            build_dataset([(f"{SEASON}-03-01", (today + datetime.timedelta(days=14)).isoformat(), SEASON)], DB)
            boot_event("catch-up ingest done; rebuilding")
            BOOT["stage"] = "rebuilding with newly pulled games"
            init_state(DB, SEASON)
            STATE["pick_accuracy"] = compute_rolling_pick_accuracy(DB)
        BOOT["stage"] = "ready"
        boot_event("all done")
    except BaseException:
        BOOT["error"] = traceback.format_exc()[-1500:]
        BOOT["stage"] = "FAILED"
        boot_event("FAILED")
        traceback.print_exc()


A.BOOT_FN = _boot
