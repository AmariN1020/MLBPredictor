# Going from synthetic to real data

## Current state (checkpoint, 2026-08-14)

**To resume:** `cd C:\Users\amari` then `python3 "...\files\app.py" --db mlb_real.db`,
wait ~2-4 min for training + live fetches, open `http://127.0.0.1:5000`.

**Model:** `pyth_diff + era_diff`, ~54.5% accuracy vs ~53.0% baseline, on 6,161
games (2024-2026). This beat every other feature tried (FIP, team OPS,
OPS-vs-hand, bullpen fatigue, hot streak, h2h) in the ablation -- see the
dated sections below for why each one didn't help. This is a real, repeatedly
confirmed ceiling for box-score-level single-game MLB prediction.

**App has 3 tabs** (Predictions/Teams/Live), a picks chat (`/api/ask`,
regex-parsed, not an LLM call), a date-nav, and per-player roster stats
(browsing only, not a model input).

**Most actionable recent finding:** confidence-tiered picks are real --
top-3-most-confident-per-day picks hit ~59% historically, the single top
pick per day hits ~65% (verified on held-out CV data, not noise). Combining
picks into one all-or-nothing bet does NOT preserve that rate -- empirically
19.3% of days had all 3 hit together, matching 0.59^3 ~= 20.7%, not 59%.

**Not yet built:** park factors (flagged as the one legitimate remaining
gap, expected impact still small), real betting-odds integration (needs a
paid Odds API key), surfacing the confidence-tier hit rates inside the picks
chat UI itself.

**Full chronological history of every fix/decision below.**

Two scripts, two different data sources, because MLB Stats API and odds data
don't come from the same place.

## 1. `ingest_mlb_stats.py` -- real games, real stats (free, no key needed)

Pulls straight from `statsapi.mlb.com` (verified live in this session -- real
gamePks, real scores, real probable pitchers). Computes, from real data:
- team win% (replaces synthetic `true_skill`)
- starting pitcher ERA for both probable starters (replaces `starting_pitcher_diff`)
- last-10-games win% per team as of each game date (replaces `hot_streak_diff`)
- head-to-head win% this season as of each game date (replaces `h2h_diff`)

**Not included yet:** bullpen fatigue. That needs a boxscore pull per recent
game to sum relief innings -- left as `compute_bullpen_fatigue()`, a stub with
the exact approach written in, so it's a deliberate next step rather than a
silent gap.

```bash
pip install requests pandas
python3 ingest_mlb_stats.py --start 2026-04-01 --end 2026-08-13 --db mlb_real.db
```

This can't run inside this sandbox (no outbound network here), but every
endpoint it calls was hit live and verified in this conversation.

## 2. `odds_ingest.py` -- real betting lines (needs a paid plan for history)

MLB Stats API has no odds data at all. This uses The Odds API:

```bash
export ODDS_API_KEY="your_key_here"
python3 odds_ingest.py
```

**The actual cost/limitation to know about:** the free tier (500 requests/month)
only gets you *today's* live odds -- enough to test the "today's pick" feature,
not enough to backfill a real historical season. To make "Best picks from last
season" reflect real games instead of synthetic ones, you need The Odds API's
historical endpoint, which is a paid plan. That's the one real dollar cost in
this whole project if you want it fully real end to end.

## Putting it together (current, as actually built)

1. `ingest_mlb_stats.py --seasons 2024,2025,2026 --db mlb_real.db` -> `real_games`
   (completed games, real outcomes, point-in-time features) and `upcoming_games`
   (scheduled/postponed games, no outcome fields).
2. `train_on_real_data.py --db mlb_real.db` -> trains + cross-validates + runs the
   feature ablation, prints the result. `app.py` and `predict_upcoming.py` both call
   its `evaluate()` directly rather than re-implementing training.
3. `app.py --db mlb_real.db` -> trains on start, fetches live standings/pitcher
   stats, precomputes every upcoming prediction, and serves it all at
   `http://127.0.0.1:5000` -- today's games as cards, any other game explorable
   via the dropdown, click-through for full starter/record detail.
4. `odds_ingest.py` is written but not wired in anywhere yet -- no ODDS_API_KEY
   has been supplied, so there's no real moneyline data joined in and no actual
   +EV/edge-vs-market calculation. Everything currently shown is a win
   probability, not a betting recommendation.

Bullpen fatigue stays a placeholder (`compute_bullpen_fatigue()`) -- deprioritized
since the ablation shows the current feature set is already near its ceiling
given available data; see below.

## Fixes made after the first real run (2026-08-13)

- **Bug:** `ingest_mlb_stats.py` counted a game as a real outcome whenever
  `abstractGameState == "Final"`, without checking a score actually existed. A
  small number of games (suspended/rescheduled edge cases) carried `Final` with
  no score, which silently became a fabricated `home_won = 0`. Fixed: a game
  now only counts as completed if it's `Final` *and* both scores are present.
- **Upcoming games are no longer discarded, but no longer contaminate stats
  either.** `fetch_schedule()` now returns completed and upcoming games as two
  disjoint lists. Upcoming games (not yet played, or mid-game) land in a new
  `upcoming_games` table -- team names, date, probable pitchers -- with no
  score or outcome field, so a future "today's games" view has something to
  show without any risk of them leaking into win_pct/hot_streak/h2h/training.
- **Evaluation was a single train/test split, which is noisy.**
  `train_on_real_data.py` now uses 5-fold chronological cross-validation
  (`TimeSeriesSplit`) with per-fold regularization tuning, plus feature scaling
  so coefficients are actually comparable across features. Result: the model
  now reliably beats the season-record-only baseline (60.1% vs 56.7% accuracy,
  averaged across folds) instead of losing to it on one split.
- **hot_streak/h2h were dropping ~22% of games** (any game before a team's
  10th game, or before two teams' first meeting, had no history and got
  dropped entirely). Now imputed as neutral (0 diff) with an indicator flag
  instead of dropped, so early-season games aren't thrown away.
- **Ablation result:** hot_streak_diff and h2h_diff don't improve the model
  (slightly worse log loss with them in), so the shipped model uses just
  `win_pct_diff` + `era_diff`. After proper scaling, `era_diff` is the
  stronger of the two (standardized coefficient +0.530 vs win_pct's +0.249) --
  the opposite of what the original unscaled coefficients suggested.

## Web app + accuracy pass (2026-08-13, later same day)

- **`app.py`** -- a local Flask front end (`python3 app.py --db mlb_real.db`,
  then open `http://127.0.0.1:5000`). Trains once at startup, fetches live
  standings/pitcher stats once, precomputes every prediction so clicks are
  instant. Shows a model-performance stat strip, today's games as cards
  (logo, record, home/away split, win probability bar), and any other
  scheduled/postponed game via a searchable dropdown. Click any game for a
  full breakdown: starter name, ERA, W-L, WHIP, strikeouts, innings, and
  team home/away split records.
- **Bug: look-ahead bias in `win_pct`.** The original `home_win_pct`/
  `away_win_pct` came from `fetch_standings()` -- the team's *current* season
  record, applied uniformly to every game all season, so an April game's
  features "knew" September's standings. Fixed with
  `compute_point_in_time_record()`: win% (and now Pythagorean win%) computed
  strictly from games *before* each game's date. This is why the honest
  baseline accuracy dropped from 56.7% to ~53% -- the old baseline was
  inflated by the same bug.
- **Added Pythagorean win expectation** (`runs_for^2 / (runs_for^2 +
  runs_against^2)`) as a candidate feature -- a standard sabermetric estimate
  of "true" team strength, less noisy than raw win-loss record over small
  samples of close games. `evaluate()` now runs a 4-way ablation (win% + era /
  pyth% + era / win% + pyth% + era / + hot-streak+h2h) and keeps whichever
  wins, restricted to feature sets `app.py`/`predict_upcoming.py` can actually
  compute live (hot_streak/h2h need full game-history lookups those tools
  don't do).
- **Multi-season ingest.** `ingest_mlb_stats.py` now takes `--seasons
  2024,2025,2026` (in addition to the original single-range `--start`/`--end`)
  and pulls each season with its own fresh point-in-time history, so a team's
  prior-season record never bleeds into the next season's "as of" stats
  (rosters turn over too much for that to be meaningful). This took the
  training set from ~1,745 games (partial 2026 only) to 6,632 games across
  three seasons.
- **What more data actually showed:** raw accuracy came down slightly (60.3%
  -> 58.3%) but the cross-validation fold variance roughly halved (+/-4.3pts
  -> +/-2.1pts). Read this as: the single-season number was somewhat lucky:
  58% with tight variance over 6,632 games is the more trustworthy estimate
  of what this feature set can actually do. `win_pct_diff`'s standardized
  coefficient also collapsed to near-zero once honestly computed at scale
  (+0.003) -- `era_diff` is doing nearly all the work, with `pyth_diff` adding
  a small amount on top.
- **Practical ceiling (as of the 2-feature model).** Given ~6,600 games and
  win%/Pythagorean%/ERA, model accuracy sat around 58%, baseline around 53%.
  This section stays as a record of that checkpoint -- see below for what
  came next.

## Teams tab, Live tab, picks chat, and a deeper feature rebuild (2026-08-14)

- **Teams tab** (`app.py`): click any of the 30 teams to see their full
  current-season schedule -- date, opponent, home/away, final score, W/L
  badge, record. Postponed games show a status tag instead of a fake score.
  Deliberately scoped to the current season only (the 3-season pull is for
  training volume, not what a team-history view should show).
- **Live tab**: a genuinely live-polling scoreboard (`/api/live`, fetched
  fresh every 20s while the tab is open, never cached) showing real inning/
  score for in-progress games. Explicitly *not* a live win-probability model --
  that's a different, much bigger problem (state-based training on
  play-by-play data, not "one row per game") flagged as a possible future
  project, not attempted here.
- **Picks chat** (`/api/ask`): a lightweight pattern parser (not an LLM call --
  no external dependency, no extra latency/cost) that handles queries like
  "3 best picks for today" or "best upset on 8/14": extracts a count, a mode
  (favorite vs. upset -- upset = the underdog whose probability sits closest
  to a toss-up, not just any underdog), and a date.
- **Bug: the ingest's future window was capped at "today".** The multi-season
  `--seasons` flag intentionally stops training data at today (no look-ahead),
  but that same cap also cut off `upcoming_games`, so "picks for tomorrow" had
  nothing to look at. Fixed: the current season's fetch window now extends 14
  days past today -- future dates just come back non-Final, landing safely in
  `upcoming_games`, never `real_games`.
- **Date-nav on the Predictions page**: prev/next/date-picker/today controls
  above the games grid, so any day (not just today) can be browsed directly,
  not only through the picks chat.
- **Bug: ERA had the exact same look-ahead bias as the original win_pct bug,
  undiscovered until this pass.** `fetch_pitcher_era` fetched a pitcher's
  `stats=season` line once per (pitcher, season) and reused it for every
  start that pitcher made that year -- so an April start used that pitcher's
  full-season (including September) ERA. Fixed with a genuinely point-in-time
  approach: `fetch_pitcher_game_log` pulls every start's raw line (IP, ER,
  HR, BB, HBP, K), and `compute_point_in_time_pitcher` sums only the starts
  strictly before the game being featurized.
- **New feature: FIP**, computed from that same game log --
  `((13*HR + 3*(BB+HBP) - 2*K) / IP) + constant`. Isolates what a pitcher
  actually controls, unlike ERA which is contaminated by defense and
  sequencing luck. The constant is *not* a stale published number -- 
  `fetch_league_fip_constant` computes it fresh per season from real league
  totals (summed across all 30 teams' season pitching lines), landing at
  ~3.07 for 2026, in line with real modern-era values.
- **New feature: team OPS, overall and split vs. LHP/RHP.** wRC+ (the
  original ask) turned out not to be practically self-computable
  point-in-time -- it needs park factors and year-specific linear weights
  that aren't exposed simply enough to replicate honestly. OPS is the
  well-established "good enough" substitute, computed the same rigorous way:
  `fetch_team_hitting_game_log` pulls every game's raw batting line (AB, H,
  BB, HBP, SF, TB) plus that game's `gamePk`, joined against the schedule to
  find the opposing probable starter and (`fetch_pitcher_hand`) their
  throwing hand, so a team's OPS-vs-lefties/righties as of any date can be
  computed honestly (`compute_point_in_time_team_offense`).
- **Missing player-level batting was deliberately left out of the model.**
  MLB's API has full per-player batting stats (AVG/OBP/SLG/OPS/etc.), but
  starting lineups usually aren't locked in until 1-2 hours before first
  pitch -- there's no reliable way to know today's actual 9 batters when
  generating a morning prediction. Team-level OPS (known in advance, tied to
  the announced starter's hand) is the workable version of this signal.
- **Ablation grew to 8 candidate feature sets**, still restricted at
  selection time to whatever `app.py`/`predict_upcoming.py` can compute live
  (everything except the hot_streak/h2h combo, which needs full game-history
  lookups those tools don't do). `ops_vs_hand` gets the same neutral-fallback
  imputation treatment as hot_streak/h2h, but falls back to that team's own
  overall `team_ops` rather than a generic league constant when the
  specific-hand history doesn't exist yet.
- **Not attempted:** real betting odds as an input (needs a paid Odds API
  key), and true live in-game win probability (a fundamentally different
  model, not a feature add).
- **What the honest numbers actually turned out to be, after fixing the ERA
  leak:** ~54.2-54.5% accuracy vs. a ~53% baseline. FIP and team OPS, despite
  being real signals computed correctly from day one, didn't move the
  needle -- the ablation kept landing on the simplest combo (Pythagorean% +
  ERA). That's the honest ceiling for this feature set on single-game MLB
  prediction, not a bug to keep chasing.

## Bullpen fatigue and player rosters (2026-08-14, later same day)

- **Bullpen fatigue, finally implemented** (`fetch_game_bullpen_ip`,
  `compute_point_in_time_bullpen_fatigue`): one boxscore call per game gives
  both teams' relief-pitcher innings for that game (the boxscore's `pitchers`
  list is in usage order, so `pitchers[0]` is always the actual starter --
  more reliable than matching `probablePitcher`, which occasionally differs
  from who really started). Feature is the team's average relief innings
  over their last 3 games, same "last N games" convention as hot_streak.
- **Scoped to the current season only, on request.** A full 3-season
  backfill would mean one boxscore call per game across ~6,600 games --
  by far the heaviest pull in this pipeline. Since bullpen fatigue is only
  ever used live for the current season anyway, `ingest_mlb_stats.py` now
  takes a `compute_bullpen` flag that's only `True` when `season ==
  datetime.now().year`, cutting this from ~6,600 calls to ~1,800. 2024/2025
  rows get `None` for this feature (same "honest gap, imputed as the real
  observed mean" treatment as the other partial-coverage features) rather
  than nothing.
- **Roster + player stats.** `app.py`'s Teams tab now shows each team's
  active roster (`fetch_team_roster`), split into batters and pitchers --
  fielding-only stats are skipped entirely since that's explicitly out of
  scope. Click any player for two side-by-side stat blocks: season averages
  and last-10-games form. Batters get AVG/OBP/SLG/OPS/hits/total
  bases/HR/RBI/K/BB/SB; pitchers get ERA/WHIP/IP/K/BB/HR-allowed/W-L.
  Last-10 stats are self-computed from each player's game log
  (`fetch_batter_game_log` + `summarize_last_n_batting`,
  `fetch_pitcher_game_log` + `summarize_last_n_pitching`) by summing raw
  counts over the last 10 entries first, then deriving rates -- not
  averaging each game's rate stat, which would distort low-AB games.
- **Deliberately NOT a model feature.** Individual player stats are fetched
  live, on-demand (only when a roster pill is actually clicked), not
  precomputed at startup or fed into the win-probability model -- consistent
  with the earlier finding that starting lineups aren't known far enough in
  advance to use individual batters as a pregame signal (see the "missing
  player-level batting" note above). This is a browsing/display feature.
- **Rosters refresh weekly** while the server stays running (a background
  daemon thread re-fetches every 7 days), on top of the existing "every
  restart refreshes everything" behavior for the more common case of
  restarting the app to pull fresh data.

## Persistent ingest caching (2026-08-18)

- **Problem:** re-running `ingest_mlb_stats.py --seasons 2026` to pick up a
  few new days of completed games still re-fetched all ~1,800 current-season
  bullpen boxscores from scratch every time, even though a completed game's
  boxscore never changes once it's final. That made a same-day incremental
  update take the same ~15-25 min as a full re-ingest.
- **Fix:** two persistent SQLite tables, `_cache_bullpen_ip` (keyed by
  `game_pk`) and `_cache_pitcher_hand` (keyed by `pitcher_id`), loaded at the
  start of `build_dataset` (`load_bullpen_cache`, `load_pitcher_hand_cache`)
  and saved back at the end (`save_bullpen_cache`, `save_pitcher_hand_cache`).
  `process_season` now only calls `fetch_game_bullpen_ip` for `game_pk`s not
  already in the cache. Boxscore fetch failures (network errors, surfaced as
  `{"home": None, "away": None}`) are deliberately never written to the cache
  so they retry on the next run instead of being treated as a permanent gap.
- **Net effect:** first run after this change still does a full boxscore
  pull (cache starts empty), but every run after that only fetches the
  handful of newly-completed games since the last ingest -- a daily update
  should drop from ~15-25 min to well under a minute of API time.

## Front-page redesign (2026-11-12)

- **Palette:** light by default (it no longer follows the device's dark setting), with a softer accent blue
  and cleaner neutrals. Dark mode is still there behind the toggle, but it is now a neutral graphite instead
  of navy.
- **Layout:** ESPN-style home page -- a live scoreboard strip under the header (MLB from `/api/live`, NFL
  from `/api/nfl/live`, refreshed every 30s, hidden when there are no games), a lead story with image plus
  three side stories, a two-column body (picks on the left, news rail on the right), and a Highlights video
  module. The old fixed-position NFL sidebar is gone; its odds / injury watch / trade rumors cards now live in
  the right rail, and the "Latest news" card is shared by both sports.
- **New backend piece:** `media_feed.py` + `GET /api/media/<mlb|nfl>`. Stories come from ESPN's public news
  endpoint (same source the NFL sidebar already used; paywalled items are skipped). Videos come from the
  official MLB / NFL YouTube channels' public RSS feeds and play through YouTube's own embedded player
  (youtube-nocookie.com), loaded only when you press play. Everything is cached for 10 minutes and the last good
  copy is kept if a feed goes down. All 30 videos in both feeds were checked as embeddable via YouTube oEmbed.
- `fetch_live_scoreboard` now also returns `start_time` (UTC) so the strip can show first-pitch times in the
  viewer's local time.
- Text and links from third-party feeds are escaped / restricted to https before they reach the page.

## NBA added, plus a News tab (2026-11-12)

**What exists now:** a third sport (MLB / NFL / NBA switch) with Home picks, Track record, Teams + schedule, Live scores,
Injuries, Props, plus a cross-sport **News** tab. Highlights (video) was removed from the home page as requested.

**Data sources (all verified live before use):**
- `nba_api` (stats.nba.com): one call per season returns every team's box score; another returns every player's. Used for ratings,
  four factors, rest and availability. Works from a home connection; **cloud hosts are sometimes blocked by stats.nba.com -- not
  verified on Render**. The site therefore boots from `seed/nba_real.db` first and only then tries to catch up (a block just means
  the data stops advancing; nothing breaks).
- ESPN public APIs: scoreboard + DraftKings spread/total, core odds (moneylines; **closing lines are kept for finished games back to
  2018**), injuries, news, and `propBets` (lines **with prices**; boards for finished games are kept for this season only).
- RealTimeSportsAPI (realtimesportsapi.com): **not used.** It needs an account/key, its free tier is 125 calls/month, and its own
  NBA page lists odds as "not available" and says nothing about props. ESPN covers everything it would have added.

**Files:** `ingest_nba_stats.py` (one `TeamStateEngine` computes every pre-game feature, used for training AND live predictions),
`train_on_nba_data.py` (walk-forward by season; grades against the real market), `nba_live_scores.py`, `nba_prop_lines.py`,
`nba_props.py`, `nba_prop_backtest.py` (+ its output `nba_prop_backtest.json`), `nba_site.py`, `media_feed.py` (news).

**What the testing found (don't re-litigate without new data):**
1. *What decides games* (measured on 9.5k games): net rating / Elo are the backbone; **who is missing from the rotation is the biggest
   swing factor** (home team wins 40.9% when depleted, 68.0% when the visitor is); **back-to-backs matter** (home on a b2b 48.4%,
   visitor on one 60.9%); the **four factors add nothing beyond net rating** (they are its components); home court is ~54-55% and shrinking.
   The pasted article's "54.4% home win rate in 2025-26" is actually the 2024-25 figure; 2025-26 was 55.4%.
2. *Model vs. the market:* walk-forward 2021-26 accuracy 66.7%; on the 3,842 games with real closing moneylines the model is 68.0% and
   the sportsbook 69.3%. Blending model + market gives the model ~zero (slightly negative) weight. When the model disagrees with the
   market by 4+ pts, the market's side wins ~59%. Flat-betting every model pick at real prices: about -4% ROI.
3. *Props:* the projection itself beats season-average and last-5 average (points MAE 4.64 vs 4.93 / 4.85), but against 16,825 real
   DraftKings props (169 games) the model's picks hit 50.9% vs a 53.3% break-even (-4.7% ROI). It is overconfident against the book,
   so the board shows a **calibrated** probability (market price blended with the model, weights fitted in the backtest) rather than
   the raw one. Overs hit only 47.0%; "always under" is the least-bad strategy at -1.7%. Sample is 22 game days -- small.
4. A bug found and fixed along the way: last season's roster kept a stale "last seen" marker, so players who left a team counted as
   "missing" for the whole next season. Fixed in `_Team.reset_season`.

**To refresh:** `python3 ingest_nba_stats.py --seasons 2018,...,2026 --db nba_real.db` (re-pulls history; closing lines already stored
are reused), then `python3 nba_prop_backtest.py --db nba_real.db --calibrate` and copy both outputs into the repo.
Forward-looking prop record (freeze-and-grade like the NFL one) is NOT built; the backtest is the evidence for now.

## NFL moneylines and spreads (2026-11-12)

NFL game cards and the game detail now show DraftKings' spread, total and moneylines next to the model, with the sportsbook's own
(margin-removed) win chance, the gap, and expected profit per $1 on each side if the model were right -- the same layout as NBA.
- New `nfl_market.py` pulls lines from ESPN (scoreboard for spread/total, core odds for moneylines) every 15 minutes and `nfl_site.apply_market()`
  re-attaches them to the existing predictions without retraining. Only the games ESPN currently lists (the current week) have lines; later
  weeks show no market numbers rather than a guess. All 14 games of the week tested had all of them.
- The "Model != market" badge only fires when the two pick **different winners** or are **15+ points apart**. A flat 4-point flag (the NBA
  setting, which was measured) lit up 10 of 14 games, because the NFL model sits much closer to 50% than the market does (typical gap ~10 pts).
  15 is a judgement call, not a measured threshold -- the NFL has no equivalent of the NBA disagreement backtest yet.
- The detail view's caution line uses real season numbers from the NFL tracker (sportsbook favorite 69% vs. model 61% on the same 88 games
  since Oct 1 when tested).
- NOT done: an NFL "value" chat question and ROI at the moneylines in the NFL track record.

## Men's college basketball (NCAAB) added (2026-11-12)

A fourth sport: Home picks (with filters + search), Track record, Teams (365 teams, conference filter, search), Live scores, News, and an AP Top 25
rail card. **No player props, no injuries tab** (ESPN has no college injury report; a props board was not requested).

**Source:** ESPN only (no key, nothing new to deploy). The NCAA API (`henrygd/ncaa-api`) was checked and works, but it adds nothing we need for team picks and
its public instance is capped at 3 requests/second; it would only matter for box-score stats (one call per game), which a later version could add by self-hosting it.

**Files:** `ingest_ncaab_stats.py` (raw results stored once in `results`; one `CbbEngine` replays them for training AND live predictions; closing lines from ESPN),
`train_on_ncaab_data.py`, `ncaab_live_scores.py`, `ncaab_site.py`, `market_math.py`; data in `seed/ncaab_real.db` (13 MB: 43,282 D1 games 2018-19 on, 11.5k with real closing lines).

**Findings (measured, don't relitigate without new data):**
- Score-based model (Elo + scoring margin + schedule strength + conference-game flag...): walk-forward 2021-26 accuracy **72.0%**; Elo and margin do nearly all
  the work; AP rank and rest add nothing once those are known.
- On the 11,499 games with real closing moneylines: model **71.5%**, sportsbook **72.7%**, the sportsbook ahead every season. Blending gives the model ~0 weight.
- **The more the model disagrees with the market, the more often the market is right:** at a 4+ pt gap the model's side wins 44.2% (58% of games), 8+ 41.3%, 12+ 35.8%
  (15% of games), 16+ 32.3%; when they pick different winners the model wins 44.1%. Flat-betting every model pick at real prices: -2.9% ROI. The "Model != market" flag uses 12 pts.
- Early-season games (teams with few D1 games) are NOT less accurate (83% with zero D1 games played; mostly mismatches), so there is no "too early" guard.
- Only ~23 of a day's ~30 games (and almost none more than a day out) have a line, so "With lines" is the default filter and tomorrow's slate falls back to all games.

**Bugs found and fixed along the way:** rank "None" turned into NaN after a SQLite round-trip and poisoned the rank feature; a refresh that only fetches lines from `odds_from_year`
on would have *erased* older seasons' stored lines (real_games is rewritten whole) -- stored lines are now always kept; a nested f-string that only works on Python 3.12+ (Render runs 3.11);
and the shared Teams grid kept the previous sport's teams after switching sports (every sport's "loaded" flag is now reset on a switch).

**Refresh:** `python3 ingest_ncaab_stats.py --db ncaab_real.db` (incremental: re-reads the last few days, replays, keeps stored lines; add `--full` for everything).
