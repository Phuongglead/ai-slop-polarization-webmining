from pathlib import Path
import pandas as pd


KEYS = ['commenter_id', 'comment_id', 'post_id']


def load_label_map(final_detection_path: Path) -> pd.DataFrame:
    """Load final_detection.pkl and return DataFrame with KEYS + ['label'].

Raises if required key columns or label are missing.
"""
    df = pd.read_pickle(final_detection_path)
    missing = [k for k in KEYS + ['label'] if k not in df.columns]
    if missing:
        raise ValueError(f"final_detection is missing required columns: {missing}")
    return df[KEYS + ['label']].drop_duplicates()


def attach_label_to_file(feature_csv: Path, label_df: pd.DataFrame) -> Path:
    """Attach label column to feature CSV by left-joining on KEYS.

    Returns path to the new CSV written.
    """
    print(f"Processing: {feature_csv}")
    if not feature_csv.exists():
        print(f"  -> file not found, skipping: {feature_csv}")
        return None

    feat = pd.read_csv(feature_csv)
    missing_keys = [k for k in KEYS if k not in feat.columns]
    if missing_keys:
        print(f"  -> file missing key columns {missing_keys}, skipping")
        return None

    merged = feat.merge(label_df, on=KEYS, how='left')

    out_path = feature_csv.with_name(feature_csv.stem + '_with_label' + feature_csv.suffix)
    merged.to_csv(out_path, index=False)

    n_total = len(merged)
    n_labeled = merged['label'].notna().sum()
    print(f"  -> written {out_path} ({n_labeled}/{n_total} rows labeled)")
    return out_path


def main(final_detection_path: str, input_files: list):
    final_path = Path(final_detection_path)
    if not final_path.exists():
        raise FileNotFoundError(f"final_detection file not found: {final_path}")

    label_df = load_label_map(final_path)

    for f in input_files:
        p = Path(f)
        attach_label_to_file(p, label_df)


if __name__ == '__main__':
    # Edit these variables to match your files/paths
    FINAL_DETECTION_PATH = r'data-ai-slop-detector/final_detection.pkl'

    # A sample list of feature CSVs to attach labels to. Edit as needed.
    INPUT_FILES = [
        r'data_preparation/outputs/final_vectorized_posts.csv'
        # add more paths if you have other files (e.g., outputs/final.csv)
    ]

    main(FINAL_DETECTION_PATH, INPUT_FILES)
