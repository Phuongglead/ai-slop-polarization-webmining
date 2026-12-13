import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from tqdm import tqdm
import numpy as np
import re

tqdm.pandas()  # để dùng progress_apply

# ============================
# 1. Load CSV
# ============================
print("🔹 Loading CSV...")
df = pd.read_csv(r'data_preparation/outputs/processed_comments.csv')
print(f"   → Loaded {len(df)} rows")

# ============================
# 4. LSA (TF-IDF → SVD)
# ============================
print("🔹 Running TF-IDF...")
tfidf = TfidfVectorizer(max_features=5000)
X_tfidf = tfidf.fit_transform(df["cleaned_content_LSA"].fillna(""))
print("   → TF-IDF done.")
lsa_dim = 256
svd = TruncatedSVD(n_components=lsa_dim)
X_lsa = svd.fit_transform(X_tfidf)
lsa_df = pd.DataFrame(X_lsa, columns=[f"lsa_dim_{i}" for i in range(lsa_dim)])
print("   → SVD done.")

df["vectorise_text"] = lsa_df.progress_apply(lambda row: row.values.tolist(), axis=1)

# ============================
# 6. Export CSV
# ============================
print("🔹 Exporting CSV files...")
df_drop = df.drop(columns=["cleaned_content_Empath", "cleaned_content_LSA"])
df_drop.to_csv("data-ai-slop-detector/final_vectorized_comments_new.csv", index=False)
lsa_df.to_csv("data-ai-slop-detector/lsa_features_comments_new.csv", index=False)

print("✅ All tasks completed!")
