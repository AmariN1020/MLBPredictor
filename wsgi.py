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
    from app import BOOT
    BOOT["stage"] = "catch-up ingest (pulling new games)"
    try:
        _catch_up_if_stale()
    except Exception as e:
        print(f"Catch-up ingest failed (continuing with existing data): {e}")
    BOOT["stage"] = "init_state (training model + loading live MLB data)"
    init_state(DB, SEASON)
    BOOT["stage"] = "starting background threads"
    start_background_threads(DB, SEASON, daily_ingest=True)


threading.Thread(target=_boot, daemon=True).start()
