"""
nfl_sidebar.py

Real sidebar content for the NFL side of the site -- news, trade-rumor headlines,
this week's odds, and a condensed league-wide injury watch. Every item here is
sourced from a live, verified feed: ESPN's public news endpoint (same category of
source as the scoreboard/summary endpoints already relied on elsewhere in this app
-- unofficial/undocumented, but free and widely used for exactly this), or this
app's own already-real injury/odds data. Nothing here is synthetic or guessed.

Deliberately NOT included: a "fantasy start/sit" section. Checked for a usable free
source (ESPN's fantasy API) and it 404s -- rather than fake this with a keyword
filter that would mostly be noise, it's left out. Worth revisiting if a real source
turns up.
"""
import requests

NEWS_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/news"
TRADE_KEYWORDS = ("trade", "traded", "trading")


def fetch_news(limit=20):
    try:
        r = requests.get(NEWS_URL, params={"limit": limit}, timeout=10)
        r.raise_for_status()
        articles = r.json().get("articles", [])
    except Exception as e:
        print(f"NFL news fetch failed (continuing without it): {e}")
        return []
    out = []
    for a in articles:
        images = a.get("images") or []
        link = ((a.get("links") or {}).get("web") or {}).get("href")
        if not a.get("headline") or not link:
            continue
        out.append({
            "headline": a["headline"], "description": a.get("description"),
            "published": a.get("published"), "link": link,
            "image": images[0].get("url") if images else None,
        })
    return out


def split_news_and_trades(articles, news_limit=8, trade_limit=5):
    """One fetch, two lists -- a trade rumor is just a news item whose headline
    mentions a trade, not a separately available feed."""
    trades, news = [], []
    for a in articles:
        headline = (a["headline"] or "").lower()
        (trades if any(k in headline for k in TRADE_KEYWORDS) else news).append(a)
    return news[:news_limit], trades[:trade_limit]


def build_odds_board(games, limit=8):
    """This week's spread/over-under for upcoming games -- sourced from the same
    scoreboard snapshot nfl_live_scores.py already polls for live scores (ESPN's
    scoreboard carries real DraftKings odds per game), so this costs nothing extra."""
    upcoming = [g for g in games if g.get("state") == "pre" and g.get("odds")]
    upcoming.sort(key=lambda g: g.get("detail") or "")
    board = []
    for g in upcoming[:limit]:
        board.append({
            "home_team": g["home_team"], "away_team": g["away_team"],
            "home_name": g["home_name"], "away_name": g["away_name"],
            "detail": g.get("detail"),
            "odds_details": g["odds"]["details"], "over_under": g["odds"]["over_under"],
        })
    return board


def build_injury_watch(injuries, limit=8):
    """League-wide (not team-filtered, unlike the game-day digest) condensed list of
    the most notable current injury statuses, worst-first -- just the top handful for
    a sidebar glance, with a link to the full Injuries tab for everything else."""
    if not injuries:
        return []
    order = {"Out": 0, "Doubtful": 1, "Questionable": 2}
    notable = [p for p in injuries.get("players", []) if p.get("status") in order]
    notable.sort(key=lambda p: order[p["status"]])
    return notable[:limit]
