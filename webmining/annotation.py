"""Manual ground truth for account-level evaluation.

The AI labels come from a detector (pseudo-labels), so the group annotates a stratified sample:

    python -m webmining.annotation export   # -> annotation/accounts_to_label.csv
    # each member fills its own column annotator_1..annotator_3 with 1 (AI/bot-like) or 0 (human)
    python -m webmining.annotation evaluate # agreement (Cohen's kappa) + pseudo-label / suspicion quality
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score

from . import config, storage

PATH = config.ANNOTATION_DIR / "accounts_to_label.csv"
N_PER_BIN = 20


def export(n_bins=10, seed=42):
    con = storage.connect()
    as_of = con.execute("SELECT MAX(as_of) FROM daily_metrics").fetchone()[0]
    users = pd.read_sql_query("""SELECT user, n_scored, ai_mean, suspicion FROM user_metrics
                                 WHERE as_of = ? AND is_influencer = 0 AND ai_label IS NOT NULL""",
                              con, params=(as_of,))
    users["bin"] = pd.qcut(users.suspicion.rank(method="first"), n_bins, labels=False)
    sample = users.groupby("bin").sample(N_PER_BIN, random_state=seed).sample(frac=1, random_state=seed)
    rows = []
    for u in sample.itertuples():
        tw = con.execute("""SELECT content, link FROM tweets WHERE lower(author) = ? AND level > 0
                            ORDER BY created_at DESC LIMIT 3""", (u.user,)).fetchall()
        rows.append({"user": u.user, "profile": f"https://x.com/{u.user}",
                     **{f"comment_{i + 1}": c for i, (c, _) in enumerate(tw)},
                     **{f"link_{i + 1}": l for i, (_, l) in enumerate(tw)},
                     "annotator_1": "", "annotator_2": "", "annotator_3": "", "notes": ""})
    config.ANNOTATION_DIR.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(PATH, index=False, encoding="utf-8-sig")
    # model outputs are kept apart so annotators are not biased by them
    sample[["user", "ai_mean", "suspicion"]].to_csv(config.ANNOTATION_DIR / "model_scores.csv", index=False)
    print(f"wrote {len(rows)} accounts to {PATH}")


def evaluate():
    ann = pd.read_csv(PATH)
    scores = pd.read_csv(config.ANNOTATION_DIR / "model_scores.csv")
    cols = [c for c in ("annotator_1", "annotator_2", "annotator_3") if ann[c].notna().any()]
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            both = ann[[a, b]].dropna()
            print(f"Cohen's kappa {a} vs {b}: {cohen_kappa_score(both[a], both[b]):.3f} (n={len(both)})")
    ann["gold"] = ann[cols].mean(axis=1).round()  # majority vote
    df = ann.dropna(subset=["gold"]).merge(scores, on="user")
    y = df.gold.astype(int)
    print(f"gold labels: {len(df)}, AI share {y.mean():.2f}")
    for name in ("ai_mean", "suspicion"):
        print(f"{name}: AUC {roc_auc_score(y, df[name]):.3f}, "
              f"F1@0.5 {f1_score(y, (df[name] >= config.AI_THRESHOLD).astype(int)):.3f}")


if __name__ == "__main__":
    {"export": export, "evaluate": evaluate}[sys.argv[1] if len(sys.argv) > 1 else "export"]()
