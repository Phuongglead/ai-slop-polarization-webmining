"""Load raw crawl JSON (seed dataset and daily crawls) into the tweets table.

Raw format (same as data_preparation/scrape.py, plus optional fields written by webmining.crawler):
    [ {username, content, likes, retweet, share, views, replies, link,
       id?, user_id?, created_at?, in_reply_to_id?, mentions?, lang?,
       replies_content: [ ...same shape, nested... ]}, ... ]
"""
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config, storage

TWITTER_EPOCH_MS = 1288834974657
_STATUS_RE = re.compile(r"/status/(\d+)")
_MENTION_RE = re.compile(r"(?<![\w@])@(\w{1,15})")
_REPLY_PREFIX_RE = re.compile(r"^(?:\s*@\w{1,15})+")


def snowflake_time(tweet_id: int) -> str:
    """Tweet ids are Twitter snowflakes: the top bits are a millisecond timestamp."""
    ms = (tweet_id >> 22) + TWITTER_EPOCH_MS
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def tweet_id_of(item: dict):
    if item.get("id"):
        return int(item["id"])
    m = _STATUS_RE.search(item.get("link") or "")
    return int(m.group(1)) if m else None


def body_mentions(content: str) -> list:
    """@mentions written in the text body; the auto-inserted reply prefix ('@a @b ...') is skipped
    because it duplicates the reply edge."""
    body = _REPLY_PREFIX_RE.sub("", content or "", count=1)
    return sorted({m.lower() for m in _MENTION_RE.findall(body)})


def _walk(items, influencer, root_id, parent_id, level, source, first_seen, out):
    for it in items or []:
        tid = tweet_id_of(it)
        if tid is None:
            continue
        if level == 0:
            influencer, root_id = it.get("username", ""), tid
        created = it.get("created_at") or snowflake_time(tid)
        out.append({
            "tweet_id": tid,
            "author": it.get("username", ""),
            "influencer": influencer,
            "root_post_id": root_id,
            # crawler records the exact parent; seed data only has the nesting
            "parent_tweet_id": int(it["in_reply_to_id"]) if it.get("in_reply_to_id") else parent_id,
            "level": level,
            "content": it.get("content", ""),
            "likes": it.get("likes"), "retweets": it.get("retweet"), "quotes": it.get("share"),
            "views": it.get("views"), "replies": it.get("replies"),
            "created_at": created,
            "link": it.get("link"),
            "lang": it.get("lang"),
            "source": source,
            "first_seen": first_seen or created[:10],
            # X's mentionedUsers also lists the reply prefix, so use the body text for both sources
            "_mentions": body_mentions(it.get("content", "")),
        })
        _walk(it.get("replies_content"), influencer, root_id, tid, min(level + 1, 2),
              source, first_seen, out)
    return out


def parse_file(path: Path, source: str, first_seen=None) -> list:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return _walk(data, None, None, None, 0, source, first_seen, [])


def store(con, rows) -> int:
    new = storage.upsert_tweets(con, rows)
    storage.insert_mentions(con, [(r["tweet_id"], m) for r in rows for m in r["_mentions"]])
    return new


# --------------------------------------------------------------------------- text features

_pp = None


def _text_feature_funcs():
    global _pp
    if _pp is None:
        sys.path.insert(0, str(config.ROOT / "data_preparation"))
        import process_posts  # noqa: E402  (existing cleaning utilities)
        _pp = process_posts
    return _pp


def text_features(content: str, author: str, exclude=()) -> dict:
    pp = _text_feature_funcs()
    content = content or ""
    cleaned = pp.clean_text_for_posts_LSA(content, author=author)
    return {
        "n_chars": len(content),
        "num_emojis": pp.count_emojis(content),
        "num_text_emojis": pp.count_text_emojis(content),
        "num_caps_words": pp.count_caps_locked_words(content),
        "num_unicode_chars": pp.count_unicode_chars(content),
        "contains_media": int(pp.contains_media_link(content)),
        "contains_link": int(pp.contains_link(content)),
        "num_tagged_people": pp.count_tagged_people(content, exclude_authors=list(exclude)),
        "tagged_grok": int(pp.tagged_grok(content)),
        "used_slang": int(pp.used_slang_or_abbreviation(content, cleaned)),
    }


TF_COLS = ["tweet_id", "n_chars", "num_emojis", "num_text_emojis", "num_caps_words",
           "num_unicode_chars", "contains_media", "contains_link", "num_tagged_people",
           "tagged_grok", "used_slang"]


def fill_text_features(con) -> int:
    """Compute text features for every tweet that does not have them yet."""
    todo = con.execute("""
        SELECT t.tweet_id, t.content, t.author, t.influencer, p.author
        FROM tweets t LEFT JOIN text_features f ON f.tweet_id = t.tweet_id
        LEFT JOIN tweets p ON p.tweet_id = t.parent_tweet_id
        WHERE f.tweet_id IS NULL""").fetchall()
    rows = []
    for tid, content, author, influencer, parent_author in todo:
        feats = text_features(content, author, exclude=[x for x in (influencer, parent_author) if x])
        feats["tweet_id"] = tid
        rows.append(feats)
    storage.replace_rows(con, "text_features", rows, TF_COLS)
    return len(rows)


# --------------------------------------------------------------------------- seed dataset

def _seed_sequence(files):
    """Reproduce the comment numbering of data_preparation/process_comments.py
    (files in glob order, posts in order, comments depth-first, posts themselves skipped)
    so the existing per-comment scores can be joined back to real tweet ids."""
    seq = []

    def dfs(c):
        seq.append((tweet_id_of(c), c.get("username", ""), c.get("content", "")))
        for r in c.get("replies_content") or []:
            dfs(r)

    for f in files:
        with open(f, encoding="utf-8") as fh:
            for post in json.load(fh):
                for c in post.get("replies_content") or []:
                    dfs(c)
    return seq


def ingest_seed(con, log=print) -> dict:
    files = list(config.SEED_RAW_DIR.glob("*.json"))  # same order as process_comments.py
    n_new = 0
    for f in files:
        n_new += store(con, parse_file(f, "seed"))
    log(f"seed: {len(files)} files, {n_new} new tweets")

    seq = _seed_sequence(files)
    processed = pd.read_csv(config.SEED_PROCESSED_CSV, dtype=str, keep_default_na=False)
    scores = pd.read_pickle(config.SEED_SCORES_PKL)
    if len(seq) != len(processed) or len(processed) != len(scores):
        raise RuntimeError(f"seed size mismatch: raw={len(seq)} processed={len(processed)} "
                           f"scores={len(scores)}")
    same_user = sum(a == b for (_, a, _), b in zip(seq, processed["commenter_id"]))
    same_text = sum(a == b for (_, _, a), b in zip(seq, processed["comment_content"]))
    log(f"seed alignment: commenter match {same_user}/{len(seq)}, content match {same_text}/{len(seq)}")
    if same_user != len(seq):
        raise RuntimeError("seed comment order does not match processed_comments.csv")

    ids = [tid for tid, _, _ in seq]
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    score_rows = [{
        "tweet_id": tid, "ai_confidence": float(a), "sentiment_label": s, "sentiment_prob": float(p),
        "scorer": "seed", "scored_at": now,
    } for tid, a, s, p in zip(ids, scores["ai_confidence"], scores["sentiment_label"],
                              scores["sentiment_prob"])]
    storage.replace_rows(con, "scores", score_rows,
                         ["tweet_id", "ai_confidence", "sentiment_label", "sentiment_prob",
                          "scorer", "scored_at"])

    b = lambda col: (processed[col] == "True").astype(int)  # noqa: E731
    feats = pd.DataFrame({
        "tweet_id": ids,
        "n_chars": processed["comment_content"].str.len(),
        "num_emojis": processed["num_emojis"].astype(int),
        "num_text_emojis": processed["num_text_emojis"].astype(int),
        "num_caps_words": processed["num_caps_words"].astype(int),
        "num_unicode_chars": processed["num_unicode_chars"].astype(int),
        "contains_media": b("contains_media"), "contains_link": b("contains_link"),
        "num_tagged_people": processed["num_tagged_people"].astype(int),
        "tagged_grok": b("tagged_grok"), "used_slang": b("used_slang"),
    }).drop_duplicates("tweet_id", keep="last")
    storage.replace_rows(con, "text_features", feats.to_dict("records"), TF_COLS)
    n_posts = fill_text_features(con)  # the root posts were not in processed_comments.csv
    log(f"seed: {len(score_rows)} scored comments joined, text features for {n_posts} posts computed")
    return {"files": len(files), "new_tweets": n_new, "scored": len(score_rows)}


# --------------------------------------------------------------------------- daily crawls

def ingest_crawled(con, log=print) -> int:
    """Ingest every raw/YYYY-MM-DD/*.json file not ingested before."""
    con.execute("CREATE TABLE IF NOT EXISTS ingested_files (path TEXT PRIMARY KEY, ingested_at TEXT)")
    done = {p for (p,) in con.execute("SELECT path FROM ingested_files")}
    n_new = 0
    for f in sorted(config.RAW_DIR.glob("*/*.json")):
        key = f.relative_to(config.DATA_DIR).as_posix()
        if key in done:
            continue
        rows = parse_file(f, "crawl", first_seen=f.parent.name)
        new = store(con, rows)
        n_new += new
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        con.execute("INSERT INTO ingested_files VALUES (?, ?)", (key, now))
        con.execute("INSERT OR REPLACE INTO ingest_stats VALUES (?, ?, ?, ?)", (key, now, len(rows), new))
    n_feat = fill_text_features(con)
    log(f"crawl ingest: {n_new} new tweets, text features for {n_feat}")
    return n_new
