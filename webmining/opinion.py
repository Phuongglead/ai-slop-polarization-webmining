"""Opinion mining on comments (Lecture 6).

Comments are treated as opinions about the thread owner (the influencer), i.e. the target
of a level-1 comment is the influencer, as in target-dependent Twitter sentiment analysis.
AI-generated comments are framed as opinion spam (Lecture 6, problem 5 "opinion filtering"):
    hype spam     - AI comments are disproportionately positive towards the target
    defaming spam - AI comments are disproportionately negative towards the target
"""
import numpy as np
import pandas as pd

from . import config

MIN_AI_COMMENTS = 20
LIFT = 1.2


def scored_comments(con, as_of: str) -> pd.DataFrame:
    return pd.read_sql_query("""
        SELECT t.tweet_id, lower(t.author) AS author, lower(t.influencer) AS influencer, t.level,
               t.created_at, s.ai_confidence, s.sentiment_label
        FROM tweets t JOIN scores s ON s.tweet_id = t.tweet_id
        WHERE t.level > 0 AND lower(t.author) <> lower(t.influencer) AND t.created_at <= ?""",
        con, params=(f"{as_of}T23:59:59Z",))


MIN_HUMAN_COMMENTS = 20
N_BOOT = 1000


def spam_type(hype_lift, defame_lift, n_ai, n_human, hype_lo=None, defame_lo=None):
    """A thread owner is flagged only when the lift is large (>= LIFT) AND its 95% bootstrap
    interval excludes 1, so owners with very few positive/negative human comments are not
    flagged by chance."""
    if n_ai < MIN_AI_COMMENTS or n_human < MIN_HUMAN_COMMENTS:
        return "insufficient"
    hype = hype_lift >= LIFT and (hype_lo is None or hype_lo > 1)
    defame = defame_lift >= LIFT and (defame_lo is None or defame_lo > 1)
    if hype and defame:
        return "polarising"
    return "hype" if hype else "defaming" if defame else "none"


def _lift_ci(k_ai, n_ai, k_hu, n_hu, rng):
    """Percentile bootstrap of p_ai / p_human. Resampling n Bernoulli outcomes and taking the mean
    is a Binomial(n, p)/n draw, so no per-comment loop is needed."""
    if n_ai == 0 or n_hu == 0:
        return float("nan"), float("nan")
    a = rng.binomial(n_ai, k_ai / n_ai, N_BOOT) / n_ai
    h = rng.binomial(n_hu, k_hu / n_hu, N_BOOT) / n_hu
    lift = a / np.maximum(h, 0.5 / n_hu)  # half-count floor avoids division by zero
    return float(np.percentile(lift, 2.5)), float(np.percentile(lift, 97.5))


def influencer_opinion(df: pd.DataFrame, seed=42) -> pd.DataFrame:
    """Per influencer: sentiment of AI-like vs human-like comments, the lift between them and
    its 95% bootstrap interval."""
    rng = np.random.default_rng(seed)
    df = df.assign(is_ai=df.ai_confidence >= config.AI_THRESHOLD,
                   pos=df.sentiment_label == "positive", neg=df.sentiment_label == "negative")
    rows = []
    for inf, g in df.groupby("influencer"):
        ai, hu = g[g.is_ai], g[~g.is_ai]
        pos_ai, neg_ai = (ai.pos.mean(), ai.neg.mean()) if len(ai) else (float("nan"),) * 2
        pos_hu, neg_hu = (hu.pos.mean(), hu.neg.mean()) if len(hu) else (float("nan"),) * 2
        hype = pos_ai / pos_hu if pos_hu else float("nan")
        defame = neg_ai / neg_hu if neg_hu else float("nan")
        hype_lo, hype_hi = _lift_ci(ai.pos.sum(), len(ai), hu.pos.sum(), len(hu), rng)
        defame_lo, defame_hi = _lift_ci(ai.neg.sum(), len(ai), hu.neg.sum(), len(hu), rng)
        rows.append({
            "influencer": inf, "n_comments": len(g), "n_ai": len(ai), "ai_ratio": len(ai) / len(g),
            "pos_ai": pos_ai, "neg_ai": neg_ai, "pos_human": pos_hu, "neg_human": neg_hu,
            "hype_lift": hype, "defame_lift": defame,
            "spam_type": spam_type(hype, defame, len(ai), len(hu), hype_lo, defame_lo),
            "hype_lo": hype_lo, "hype_hi": hype_hi, "defame_lo": defame_lo, "defame_hi": defame_hi,
        })
    return pd.DataFrame(rows)


def user_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    return (df.assign(pos_ratio=df.sentiment_label == "positive",
                      neg_ratio=df.sentiment_label == "negative")
              .groupby("author")[["pos_ratio", "neg_ratio"]].mean())
