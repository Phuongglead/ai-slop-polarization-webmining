"""Incremental daily crawler for X (twscrape).

Per influencer it fetches recent posts, and re-visits posts younger than LOOKBACK_DAYS
because replies keep arriving for a few days. Tweets already in the database are skipped
when deciding what to expand, so each run only pays for new content.

Output: data-ai-slop-detector/raw/YYYY-MM-DD/<influencer>_HHMMSS.json in the seed format plus
id / user_id / created_at / in_reply_to_id / mentions / lang, so webmining.ingest can read both.

Accounts (one-time setup, stored outside git):
    twscrape --db data-ai-slop-detector/twscrape_accounts.db add_cookie <name> "<cookie string>"
"""
import asyncio
import json
import time
from datetime import datetime, timedelta, timezone

from . import config, storage

LOOKBACK_DAYS = 3
POSTS_PER_INFLUENCER = 20
COMMENTS_PER_POST = 200
REPLIES_PER_COMMENT = 50


def seed_influencers():
    return sorted(p.stem for p in config.SEED_RAW_DIR.glob("*.json"))


def _record(tw) -> dict:
    return {
        "id": tw.id, "username": tw.user.username, "user_id": tw.user.id,
        "content": tw.rawContent, "likes": tw.likeCount, "retweet": tw.retweetCount,
        "share": tw.quoteCount, "views": tw.viewCount, "replies": tw.replyCount,
        "link": tw.url, "lang": tw.lang,
        "created_at": tw.date.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "in_reply_to_id": tw.inReplyToTweetId,
        "mentions": [u.username for u in (tw.mentionedUsers or [])],
        "replies_content": [],
    }


async def _replies(api, tweet_id, limit):
    from twscrape import gather
    return await gather(api.tweet_replies(tweet_id, limit=limit))


async def crawl_influencer(api, username, known_ids: set, since, stats: dict, log=print):
    from twscrape import gather
    user = await api.user_by_login(username)
    if user is None:
        stats["error"] = "account not found"
        log(f"  {username}: not found")
        return []
    posts = await gather(api.user_tweets(user.id, limit=POSTS_PER_INFLUENCER))
    out = []
    for p in posts:
        if p.retweetedTweet is not None or p.date < since:
            continue  # retweets belong to someone else; old posts no longer get replies
        rec = _record(p)
        for c in await _replies(api, p.id, COMMENTS_PER_POST):
            crec = _record(c)
            if c.replyCount and c.id not in known_ids:
                crec["replies_content"] = [_record(r) for r in await _replies(api, c.id, REPLIES_PER_COMMENT)]
                stats["replies"] += len(crec["replies_content"])
            elif c.id in known_ids:
                stats["skipped_known"] += 1
            rec["replies_content"].append(crec)
        stats["comments"] += len(rec["replies_content"])
        out.append(rec)
        await asyncio.sleep(1)
    stats["posts"] = len(out)
    log(f"  {username}: {stats['posts']} posts, {stats['comments']} comments, {stats['replies']} replies")
    return out


async def crawl(influencers=None, known_ids=frozenset(), log=print):
    """Returns (files written, one stats dict per influencer)."""
    from twscrape import API
    api = API(str(config.TWSCRAPE_ACCOUNTS_DB), raise_when_no_account=True)
    if not await api.pool.accounts_info():
        raise RuntimeError(f"no X accounts in {config.TWSCRAPE_ACCOUNTS_DB}; see webmining/crawler.py docstring")
    today = datetime.now(timezone.utc)
    out_dir = config.RAW_DIR / today.strftime("%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    since = today - timedelta(days=LOOKBACK_DAYS)
    written, all_stats = [], []
    for name in influencers or seed_influencers():
        stats = {"crawl_date": today.strftime("%Y-%m-%d"), "influencer": name, "posts": 0, "comments": 0,
                 "replies": 0, "skipped_known": 0, "error": None}
        t0 = time.time()
        try:
            data = await crawl_influencer(api, name, known_ids, since, stats, log)
        except Exception as e:  # keep going: one blocked account should not stop the run
            stats["error"] = str(e)[:300]
            log(f"  {name}: error {e}")
            data = []
        stats["seconds"] = round(time.time() - t0, 1)
        all_stats.append(stats)
        if data:
            # one file per run, so several runs on the same day are all ingested
            path = out_dir / f"{name}_{today.strftime('%H%M%S')}.json"
            path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            written.append(path)
        await asyncio.sleep(5)
    return written, all_stats


STATS_COLS = ["run_id", "crawl_date", "influencer", "posts", "comments", "replies", "skipped_known",
              "seconds", "error"]


def run(con, run_id, influencers=None, log=print) -> list:
    known = {i for (i,) in con.execute("SELECT tweet_id FROM tweets WHERE level > 0")}
    written, stats = asyncio.run(crawl(influencers, known, log))
    storage.replace_rows(con, "crawl_stats", [{**s, "run_id": run_id} for s in stats], STATS_COLS)
    con.commit()
    ok = sum(1 for s in stats if not s["error"])
    log(f"crawl: {ok}/{len(stats)} accounts ok, {sum(s['comments'] for s in stats)} comments, "
        f"{sum(s['replies'] for s in stats)} replies")
    return written
