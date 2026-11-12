"""
media_feed.py

News for the home page and the News tab, for MLB, NFL and NBA.

Sources -- both verified live, both free and key-less:
  * ESPN's public news endpoint (up to 50 stories per sport): headline, blurb, image, link back to
    the article. Items of type "Media" are ESPN video clips; we show their thumbnail and link out to
    espn.com rather than trying to play ESPN's files ourselves.
  * Yahoo Sports' public RSS feeds (50 per sport): headline, blurb, link, publisher (Yahoo Sports,
    SB Nation, ProFootball Talk, ...), and sometimes a picture. This is what makes the News tab broader
    than ESPN alone.

Everything is cached for a few minutes in memory: the pages ask on every load and the upstream feeds do
not need to be hit that often. If a feed is down we keep serving the last good copy rather than an empty page.
"""
import datetime
import email.utils
import html
import re
import threading
import time
import xml.etree.ElementTree as ET

import requests

TTL_SECONDS = 600
HEADERS = {"User-Agent": "Mozilla/5.0 (GametimePicks)"}
SPORTS = ("mlb", "nfl", "nba", "ncaab")

ESPN_NEWS = {
    "mlb": "https://site.api.espn.com/apis/site/v2/sports/baseball/mlb/news",
    "nfl": "https://site.api.espn.com/apis/site/v2/sports/football/nfl/news",
    "nba": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/news",
    "ncaab": "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/news",
}
_YAHOO_PATH = {"ncaab": "college-basketball"}
YAHOO_RSS = {s: "https://sports.yahoo.com/%s/rss/" % _YAHOO_PATH.get(s, s) for s in SPORTS}

_lock = threading.Lock()
_cache = {}  # (kind, sport) -> (fetched_at, value)


def _cached(kind, sport, loader):
    key = (kind, sport)
    now = time.time()
    with _lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < TTL_SECONDS:
            return hit[1]
    try:
        value = loader(sport)
    except Exception as e:  # keep the last good copy if the feed is down
        print(f"news feed ({kind}/{sport}) failed, keeping previous copy: {e}")
        return hit[1] if hit else []
    with _lock:
        _cache[key] = (now, value)
    return value


def _best_image(images):
    usable = [i for i in (images or []) if i.get("url")]
    return max(usable, key=lambda i: i.get("width") or 0)["url"] if usable else None


def _load_espn(sport):
    r = requests.get(ESPN_NEWS[sport], params={"limit": 50}, headers=HEADERS, timeout=10)
    r.raise_for_status()
    out = []
    for a in r.json().get("articles", []):
        link = ((a.get("links") or {}).get("web") or {}).get("href")
        if not a.get("headline") or not link or a.get("premium"):
            continue  # skip paywalled items
        out.append({
            "headline": a["headline"], "description": a.get("description") or "", "link": link,
            "image": _best_image(a.get("images")), "published": a.get("published"),
            "is_video": a.get("type") == "Media", "source": "ESPN", "sport": sport,
        })
    return out


def _iso(rfc822):
    try:
        return email.utils.parsedate_to_datetime(rfc822).astimezone(datetime.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    except Exception:
        return None


def _load_yahoo(sport):
    r = requests.get(YAHOO_RSS[sport], headers=HEADERS, timeout=10)
    r.raise_for_status()
    out = []
    for it in ET.fromstring(r.content).findall("./channel/item"):
        title, link = it.findtext("title"), it.findtext("link")
        if not title or not link:
            continue
        encoded = next((c.text for c in it if c.tag.endswith("}encoded")), "") or ""
        img = re.search(r'<img[^>]+src="(https://[^"]+)"', encoded)
        out.append({
            "headline": html.unescape(title), "description": html.unescape(it.findtext("description") or ""),
            "link": link, "image": img.group(1) if img else None, "published": _iso(it.findtext("pubDate") or ""),
            "is_video": False, "source": it.findtext("source") or it.findtext("publisher") or "Yahoo Sports", "sport": sport,
        })
    return out


def _norm(h):
    return re.sub(r"[^a-z0-9]+", " ", h.lower()).strip()


def get_media(sport):
    """{'stories': [...]} for the home page: ESPN stories that have a picture, newest first."""
    stories = [s for s in _cached("espn", sport, _load_espn) if s["image"]]
    return {"stories": stories}


def get_news(sport="all"):
    """Everything we can find for the News tab: ESPN + Yahoo, de-duplicated, newest first.
    sport is 'mlb', 'nfl', 'nba', or 'all'."""
    sports = SPORTS if sport == "all" else (sport,)
    items = []
    for s in sports:
        items += _cached("espn", s, _load_espn) + _cached("yahoo", s, _load_yahoo)
    seen, out = set(), []
    for it in sorted(items, key=lambda x: x.get("published") or "", reverse=True):
        k = _norm(it["headline"])
        if k in seen:
            continue
        seen.add(k)
        out.append(it)
    return {"stories": out}
