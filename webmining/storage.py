"""SQLite storage: one row per tweet (posts, comments and replies), plus scores and daily snapshots."""
import sqlite3
from contextlib import contextmanager

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS tweets (
    tweet_id        INTEGER PRIMARY KEY,
    author          TEXT NOT NULL,
    influencer      TEXT NOT NULL,      -- owner of the thread (author of the root post)
    root_post_id    INTEGER NOT NULL,
    parent_tweet_id INTEGER,            -- NULL for root posts
    level           INTEGER NOT NULL,   -- 0 post, 1 comment, 2 reply to a comment
    content         TEXT,
    likes INTEGER, retweets INTEGER, quotes INTEGER, views INTEGER, replies INTEGER,
    created_at      TEXT NOT NULL,      -- UTC ISO timestamp
    link            TEXT,
    lang            TEXT,
    source          TEXT NOT NULL,      -- 'seed' (initial dataset) or 'crawl'
    first_seen      TEXT NOT NULL       -- date the pipeline first stored it
);
CREATE INDEX IF NOT EXISTS ix_tweets_created ON tweets(created_at);
CREATE INDEX IF NOT EXISTS ix_tweets_parent ON tweets(parent_tweet_id);
CREATE INDEX IF NOT EXISTS ix_tweets_author ON tweets(author);

CREATE TABLE IF NOT EXISTS mentions (
    tweet_id  INTEGER NOT NULL,
    mentioned TEXT NOT NULL,            -- explicit @mention in the body (not the reply prefix)
    PRIMARY KEY (tweet_id, mentioned)
);

CREATE TABLE IF NOT EXISTS text_features (
    tweet_id INTEGER PRIMARY KEY,
    n_chars INTEGER, num_emojis INTEGER, num_text_emojis INTEGER, num_caps_words INTEGER,
    num_unicode_chars INTEGER, contains_media INTEGER, contains_link INTEGER,
    num_tagged_people INTEGER, tagged_grok INTEGER, used_slang INTEGER
);

CREATE TABLE IF NOT EXISTS scores (
    tweet_id        INTEGER PRIMARY KEY,
    ai_confidence   REAL,               -- P(AI-generated) from the SOTA detector
    sentiment_label TEXT,               -- negative / neutral / positive
    sentiment_prob  REAL,
    scorer          TEXT,               -- 'seed' or the model ids used
    scored_at       TEXT
);

CREATE TABLE IF NOT EXISTS runs (
    run_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at  TEXT, finished_at TEXT,
    mode        TEXT, as_of TEXT, status TEXT, message TEXT,
    n_new_tweets INTEGER
);

CREATE TABLE IF NOT EXISTS daily_metrics (
    as_of TEXT PRIMARY KEY,
    n_tweets INTEGER, n_new_tweets INTEGER, n_users INTEGER, n_edges INTEGER,
    n_scored INTEGER, ai_ratio REAL, ai_ratio_new REAL,
    pos_ratio REAL, neg_ratio REAL, neu_ratio REAL,
    n_communities INTEGER, modularity REAL, ai_assortativity REAL,
    pagerank_iters INTEGER, pagerank_max_diff_vs_nx REAL
);

CREATE TABLE IF NOT EXISTS user_metrics (
    as_of TEXT, user TEXT,
    is_influencer INTEGER, n_tweets INTEGER, n_scored INTEGER,
    ai_mean REAL, ai_label INTEGER, propagated_ai REAL,
    pagerank REAL, hub REAL, authority REAL,
    in_degree INTEGER, out_degree INTEGER, w_in_degree REAL, w_out_degree REAL,
    betweenness REAL, community INTEGER,
    pos_ratio REAL, neg_ratio REAL, suspicion REAL,
    PRIMARY KEY (as_of, user)
);

CREATE TABLE IF NOT EXISTS community_metrics (
    as_of TEXT, community INTEGER,
    size INTEGER, n_scored_users INTEGER, ai_user_ratio REAL, ai_mean REAL,
    top_users TEXT, influencers TEXT,
    PRIMARY KEY (as_of, community)
);

CREATE TABLE IF NOT EXISTS influencer_opinion (
    as_of TEXT, influencer TEXT,
    n_comments INTEGER, n_ai INTEGER, ai_ratio REAL,
    pos_ai REAL, neg_ai REAL, pos_human REAL, neg_human REAL,
    hype_lift REAL, defame_lift REAL, spam_type TEXT,
    hype_lo REAL, hype_hi REAL, defame_lo REAL, defame_hi REAL,   -- 95% bootstrap intervals
    PRIMARY KEY (as_of, influencer)
);

CREATE TABLE IF NOT EXISTS crawl_stats (
    run_id INTEGER, crawl_date TEXT, influencer TEXT,
    posts INTEGER, comments INTEGER, replies INTEGER,
    skipped_known INTEGER,              -- comments already stored, so their replies were not re-fetched
    seconds REAL, error TEXT,
    PRIMARY KEY (run_id, influencer)
);

CREATE TABLE IF NOT EXISTS ingest_stats (
    file TEXT PRIMARY KEY, ingested_at TEXT,
    parsed INTEGER, new INTEGER          -- parsed - new = duplicates / already-known tweets
);
"""

# columns added after the first release; ALTER TABLE keeps existing databases usable
_MIGRATIONS = {"influencer_opinion": ["hype_lo REAL", "hype_hi REAL", "defame_lo REAL", "defame_hi REAL"]}


def connect(path=None) -> sqlite3.Connection:
    path = path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=OFF")
    con.executescript(SCHEMA)
    for table, cols in _MIGRATIONS.items():
        have = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        for col in cols:
            if col.split()[0] not in have:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {col}")
    return con


@contextmanager
def session(path=None):
    con = connect(path)
    try:
        yield con
        con.commit()
    finally:
        con.close()


TWEET_COLS = ["tweet_id", "author", "influencer", "root_post_id", "parent_tweet_id", "level",
              "content", "likes", "retweets", "quotes", "views", "replies",
              "created_at", "link", "lang", "source", "first_seen"]


def upsert_tweets(con, rows) -> int:
    """Insert new tweets; for known ones only refresh the engagement counters. Returns #new."""
    before = con.execute("SELECT COUNT(*) FROM tweets").fetchone()[0]
    cols = ", ".join(TWEET_COLS)
    marks = ", ".join("?" for _ in TWEET_COLS)
    con.executemany(
        f"""INSERT INTO tweets ({cols}) VALUES ({marks})
            ON CONFLICT(tweet_id) DO UPDATE SET
              likes=excluded.likes, retweets=excluded.retweets, quotes=excluded.quotes,
              views=excluded.views, replies=excluded.replies""",
        [tuple(r.get(c) for c in TWEET_COLS) for r in rows],
    )
    return con.execute("SELECT COUNT(*) FROM tweets").fetchone()[0] - before


def insert_mentions(con, pairs):
    con.executemany("INSERT OR IGNORE INTO mentions (tweet_id, mentioned) VALUES (?, ?)", pairs)


def replace_rows(con, table, rows, cols):
    if not rows:
        return
    marks = ", ".join("?" for _ in cols)
    con.executemany(f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) VALUES ({marks})",
                    [tuple(r.get(c) for c in cols) for r in rows])
