"""Score newly crawled comments with the same models used for the seed dataset:
AI-text detector (helper/detect.py) and Twitter-RoBERTa sentiment (tweetnlp's model).
Models are cached under data-ai-slop-detector/hf_cache so nothing lands on the system drive."""
import os
from datetime import datetime, timezone

from . import config, storage

os.environ.setdefault("HF_HOME", str(config.DATA_DIR / "hf_cache"))

AI_MODEL = "yuchuantian/AIGC_detector_env3"           # 0 = human, 1 = AI
SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"

_models = {}


def _load():
    if not _models:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        for key, mid in (("ai", AI_MODEL), ("sent", SENTIMENT_MODEL)):
            tok = AutoTokenizer.from_pretrained(mid)
            model = AutoModelForSequenceClassification.from_pretrained(mid).eval()
            _models[key] = (tok, model)
        _models["torch"] = torch
    return _models


def _predict(key, texts, batch_size=32):
    m = _load()
    torch = m["torch"]
    tok, model = m[key]
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], return_tensors="pt", truncation=True, max_length=256,
                  padding=True)
        with torch.no_grad():
            out.extend(torch.softmax(model(**enc).logits, dim=-1).tolist())
    return out, model.config.id2label


def score_texts(texts):
    ai_probs, _ = _predict("ai", texts)
    sent_probs, id2label = _predict("sent", texts)
    res = []
    for ai, sp in zip(ai_probs, sent_probs):
        k = max(range(len(sp)), key=sp.__getitem__)
        res.append({"ai_confidence": ai[1], "sentiment_label": id2label[k].lower(),
                    "sentiment_prob": sp[k]})
    return res


def score_unscored(con, limit=None, log=print) -> int:
    """Score every comment (level > 0) that has no scores yet."""
    q = """SELECT t.tweet_id, t.content FROM tweets t LEFT JOIN scores s ON s.tweet_id = t.tweet_id
           WHERE s.tweet_id IS NULL AND t.level > 0 AND length(trim(t.content)) > 0"""
    todo = con.execute(q + (f" LIMIT {int(limit)}" if limit else "")).fetchall()
    if not todo:
        log("scoring: nothing to score")
        return 0
    try:
        results = score_texts([c for _, c in todo])
    except ImportError as e:
        log(f"scoring skipped ({e}); install torch + transformers to score new comments")
        return 0
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [{"tweet_id": tid, **r, "scorer": f"{AI_MODEL}|{SENTIMENT_MODEL}", "scored_at": now}
            for (tid, _), r in zip(todo, results)]
    storage.replace_rows(con, "scores", rows, ["tweet_id", "ai_confidence", "sentiment_label",
                                               "sentiment_prob", "scorer", "scored_at"])
    log(f"scoring: {len(rows)} comments scored")
    return len(rows)
