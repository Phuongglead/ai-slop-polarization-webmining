"""Build dashboard/public/final_merged_data_nlp.csv for the Next.js exploration dashboard.

Same merge as merging.ipynb: processed comments + TweetNLP (sentiment, irony, hate, offensive)
+ Empath categories, aligned row by row. The TweetNLP outputs are taken from
final_detection_processed.pkl instead of re-running the four models.

Run from the repo root:  python dashboard/prepare_data.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dashboard" / "public" / "final_merged_data_nlp.csv"

NLP = ["sentiment_label", "sentiment_prob", "irony_label", "irony_prob",
       "hate_label", "hate_prob", "offensive_label", "offensive_prob"]
EMPATH = ["hate", "aggression", "violence", "anger", "rage", "negative_emotion",
          "positive_emotion", "politics", "government", "swearing_terms"]

comments = pd.read_csv(ROOT / "data_preparation" / "outputs" / "processed_comments.csv", dtype=str,
                       keep_default_na=False)
empath = pd.read_csv(ROOT / "data_preparation" / "outputs" / "empath_features_comments.csv", usecols=EMPATH)
scored = pd.read_pickle(ROOT / "data-ai-slop-detector" / "final_detection_processed.pkl")

if not len(comments) == len(empath) == len(scored):
    raise SystemExit(f"row count mismatch: {len(comments)}, {len(empath)}, {len(scored)}")
same = (comments["commenter_id"].values == scored["commenter_id"].astype(str).values).mean()
if same < 0.999:
    raise SystemExit(f"rows are not aligned (commenter match {same:.3%})")

df = pd.concat([comments.reset_index(drop=True), scored[NLP].reset_index(drop=True),
                empath.reset_index(drop=True)], axis=1)
df["cleaned_content"] = df["cleaned_content_Empath"]

# The dashboard splits the file on newlines and toggles on every double quote,
# so text fields are flattened to one line and inner double quotes become single quotes.
for col in ("comment_content", "cleaned_content", "cleaned_content_LSA", "cleaned_content_Empath"):
    df[col] = df[col].str.replace(r"[\r\n]+", " ", regex=True).str.replace('"', "'", regex=False)

OUT.parent.mkdir(exist_ok=True)
df.to_csv(OUT, index=False)
print(f"{len(df):,} rows, {df.shape[1]} columns -> {OUT}")
