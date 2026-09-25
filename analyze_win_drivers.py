"""
analyze_win_drivers.py

Background research/tracking companion to train_on_real_data.py.

Every run re-evaluates ALL of train_on_real_data.FEATURE_SETS via the same honest
chronological (TimeSeriesSplit) cross-validation evaluate() uses, and logs each combo's
accuracy/log-loss/coefficients to a persistent `model_history` table in mlb_real.db --
so as more games complete we build a real record of what's stayed consistently predictive
of a win, not just a single point-in-time snapshot.

Note this is NOT a separate promotion step: evaluate() (called on every app.py restart)
already picks whichever live-eligible FEATURE_SETS entry has the lowest CV log loss and
deploys it. So a genuinely new signal added to FEATURE_SETS -- like rest_days_diff/
streak_diff/runs_trend_diff (see team_form_features.py, added 2026-09) -- is automatically
considered and can get deployed on its own the next time the model retrains, with no manual
"promotion" bookkeeping. This script's only job is to keep a historical log of how every
candidate has performed over time, useful for spotting a real trend vs. one-run noise.

Next research targets (not yet implemented -- both need a schema change + historical
backfill, unlike rest_days/streak/runs_trend which were computable purely from existing
real_games columns): day/night game flag, and a starting pitcher's recent-3-starts form
vs. their season-to-date rate.

Usage:
    python3 analyze_win_drivers.py --db mlb_real.db --once
    python3 analyze_win_drivers.py --db mlb_real.db --loop --interval-hours 24
"""
import argparse
import datetime
import json
import sqlite3
import time

from train_on_real_data import load_and_clean, build_features, FEATURE_SETS, cross_validated_eval, _NOT_LIVE_ELIGIBLE
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def ensure_history_table(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS model_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_at TEXT,
            n_games INTEGER,
            date_range_start TEXT,
            date_range_end TEXT,
            feature_set_name TEXT,
            features TEXT,
            is_candidate INTEGER,
            is_winner INTEGER,
            accuracy REAL,
            accuracy_std REAL,
            log_loss REAL,
            brier REAL,
            baseline_accuracy REAL,
            coefficients TEXT
        )
    """)
    conn.commit()


def fit_coefficients(df, features):
    """One full-data fit per set purely to record standardized coefficients (sign/magnitude,
    comparable across features) for the history log -- not used for CV scoring."""
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.1))
    pipe.fit(df[features].astype(float), df["home_won"])
    clf = pipe.named_steps["logisticregression"]
    return dict(zip(features, [round(float(c), 4) for c in clf.coef_[0]]))


def run_once(db_path):
    run_at = datetime.datetime.now().isoformat()
    print(f"\n=== analyze_win_drivers run at {run_at} ===")

    df = load_and_clean(db_path)
    df = build_features(df)

    live_eligible = [n for n in FEATURE_SETS if n not in _NOT_LIVE_ELIGIBLE]

    results = {}
    for name in live_eligible:
        stats = cross_validated_eval(df, FEATURE_SETS[name], label=name)
        results[name] = stats

    winner = min(live_eligible, key=lambda n: results[n]["ll"])
    print(f"\n=> lowest log loss this run: '{winner}' -- this is what evaluate() will "
          f"actually deploy next time app.py/predict_upcoming.py restarts.")

    conn = sqlite3.connect(db_path)
    ensure_history_table(conn)
    rows = []
    for name in live_eligible:
        coefs = fit_coefficients(df, FEATURE_SETS[name])
        s = results[name]
        rows.append((
            run_at, len(df), str(df["official_date"].min()), str(df["official_date"].max()),
            name, json.dumps(FEATURE_SETS[name]), 0, int(name == winner),
            s["acc"], s["acc_std"], s["ll"], s["brier"], s["baseline_acc"], json.dumps(coefs),
        ))
    conn.executemany("""
        INSERT INTO model_history (run_at, n_games, date_range_start, date_range_end,
            feature_set_name, features, is_candidate, is_winner, accuracy, accuracy_std,
            log_loss, brier, baseline_accuracy, coefficients)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, rows)
    conn.commit()
    conn.close()
    print(f"Logged {len(rows)} rows to model_history in {db_path}.")


def run_loop(db_path, interval_hours):
    while True:
        try:
            run_once(db_path)
        except Exception as e:
            print(f"analyze_win_drivers run failed (will retry next cycle): {e}")
        time.sleep(interval_hours * 3600)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="mlb_real.db")
    parser.add_argument("--loop", action="store_true", help="repeat forever in the background")
    parser.add_argument("--interval-hours", type=float, default=24)
    parser.add_argument("--once", action="store_true", help="default if --loop isn't passed")
    args = parser.parse_args()

    if args.loop:
        run_loop(args.db, args.interval_hours)
    else:
        run_once(args.db)
