# GametimePicks

A sports prediction site for MLB, NFL, NBA and men's college basketball. It gives a win
probability for each game with a plain-English explanation, and grades its own past picks.

## What it does

- Game predictions for four sports, with the reasons behind each pick
- Track records built only from models that had not seen the games being graded
- Moneylines and spreads, plus player props for NFL and NBA
- Live scores, team pages, injuries, news and a chat box for questions

## How it works

Each sport follows the same pipeline: ingest real game data into SQLite, train a logistic
regression (tested season by season on later seasons only), then serve predictions from
Flask with background refresh threads. The front end is plain HTML, CSS and JavaScript.

**Stack:** Python 3.11, Flask, scikit-learn, pandas, SQLite, gunicorn, deployed on Render.

**Data:** MLB Stats API, nflverse, ESPN's public endpoints, `nba_api`, and Yahoo Sports RSS.

## What I learned about the results

The models do not beat the betting market, and betting their picks would have lost money.
The NBA player-prop picks hit about 51% against a break-even of about 53%. The site is
useful for understanding why a game leans one way, not for making money.

## Built with AI coding agents

I built this with Claude Code.

**What the agent did:** wrote most of the code, including the data ingestion, the models,
the Flask routes and the front end, and ran its own tests against the running app.

**What I did:** chose the sports and features, ran it on my own machine and reported what
broke, set rules for what counts in the records (unfinished games stay visible but never
count), decided what to show and what to remove, and approved merges to the deployed branch.

**Mistakes that had to be caught and fixed** (most were found by testing the real app):

- An edit deleted the line that started the NBA background thread, so NBA never loaded.
  Isolated tests passed; only booting the full app showed it.
- The app marked itself ready before the NBA predictions existed, causing 500 errors.
- A data refresh erased stored college betting lines for older seasons, which quietly
  changed the reported numbers.
- A database round trip turned empty rankings into `NaN` and broke model training.
- Code used an f-string that only works on Python 3.12, while the server runs 3.11.
- A login password was hardcoded as a default in `app.py`. It has since been removed.

## Run it locally

In PowerShell, pick your own login values:

```powershell
pip install -r requirements.txt
$env:SITE_USER = "choose-a-name"
$env:SITE_PASSWORD = "choose-a-password"
Copy-Item seed\*.db .
python app.py --db mlb_real.db
```

Then open http://127.0.0.1:5000. The copy step starts every sport from the bundled data in
`seed/`, and the app fetches newer games on top of it.
