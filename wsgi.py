"""
Production entry point (gunicorn wsgi:app). Binds the port immediately and builds the
site's data in a background thread -- app.py shows a "warming up" page until it's ready.

On first boot the persistent disk is empty, so the bundled seed database is copied over
and a catch-up ingest brings it current. After that the app refreshes its own data daily.
"""
import datetime
import os
import shutil
import sqlite3
import threading

# Import everything the boot thread will need HERE, on the main thread, before it starts --
# lazy imports inside worker threads were deadlocking on Python's import locks.
import concurrent.futures, netrc, pickle  # noqa: F401,E401
import ingest_mlb_stats, pick_accuracy_tracker, train_on_real_data  # noqa: F401
from app import app, init_state, start_background_threads

DB = os.environ.get("DB_PATH", "mlb_real.db")
SEASON = int(os.environ.get("SEASON", "2026"))
SEED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seed", "mlb_real.db")

if not os.path.exists(DB):
    os.makedirs(os.path.dirname(os.path.abspath(DB)), exist_ok=True)
    shutil.copy(SEED, DB)


def _catch_up_if_stale():
    """Seed data can be days old -- pull anything newer before serving."""
    from ingest_mlb_stats import build_dataset
    try:
        conn = sqlite3.connect(DB)
        last = conn.execute("SELECT MAX(official_date) FROM real_games WHERE season=?", (SEASON,)).fetchone()[0]
        conn.close()
    except Exception:
        last = None
    today = datetime.date.today()
    if last is None or last < (today - datetime.timedelta(days=1)).isoformat():
        print(f"Data last updated {last}; running catch-up ingest...")
        build_dataset([(f"{SEASON}-03-01", (today + datetime.timedelta(days=14)).isoformat(), SEASON)], DB)
        return True
    return False


def _boot():
    import traceback
    from app import BOOT
    try:
        _boot_inner()
    except Exception:
        BOOT["error"] = traceback.format_exc()[-1500:]
        BOOT["stage"] = "FAILED"
        traceback.print_exc()


def _boot_inner():
    """Serve first, catch up second. The site comes up on the data already on disk (seed
    or last daily refresh) within seconds; the catch-up ingest -- slow from a cloud host,
    since it makes hundreds of sequential MLB API calls -- then runs in the background and
    the site rebuilds itself when it finishes."""
    from app import BOOT, STATE
    from pick_accuracy_tracker import compute_rolling_pick_accuracy
    BOOT["stage"] = "init_state (training model + loading live MLB data)"
    init_state(DB, SEASON)
    BOOT["stage"] = "starting background threads"
    start_background_threads(DB, SEASON, daily_ingest=True)
    BOOT["stage"] = "ready (catching up new games in the background)"
    try:
        if _catch_up_if_stale():
            BOOT["stage"] = "rebuilding with newly pulled games"
            init_state(DB, SEASON)
            STATE["pick_accuracy"] = compute_rolling_pick_accuracy(DB)
    except Exception as e:
        print(f"Background catch-up failed (site keeps serving existing data): {e}")
    BOOT["stage"] = "ready"


# Start a couple of seconds after import finishes, not during it.
_t = threading.Timer(2.0, _boot)
_t.daemon = True
_t.start()
