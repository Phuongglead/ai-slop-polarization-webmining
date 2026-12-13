# from pathlib import Path
# import pandas as pd
# import numpy as np
# from sklearn.model_selection import train_test_split
# from sklearn.metrics import (
#     accuracy_score, precision_score, recall_score,
#     f1_score, roc_auc_score, confusion_matrix, classification_report
# )
# import joblib

# from xgboost import XGBClassifier


# # ---------------------------------------------------------------------
# # Feature selection
# # ---------------------------------------------------------------------
# def select_feature_columns(
#     df: pd.DataFrame,
#     start_col: str = 'num_emojis',
#     exclude_cols=None
# ):
#     """
#     Select numeric feature columns starting from `start_col`,
#     excluding specified columns.
#     """
#     if exclude_cols is None:
#         exclude_cols = set()

#     cols = list(df.columns)

#     if start_col not in cols:
#         raise ValueError(f"Start column '{start_col}' not found")

#     start_idx = cols.index(start_col)

#     feature_cols = [
#         c for c in cols[start_idx:]
#         if c not in exclude_cols
#         and pd.api.types.is_numeric_dtype(df[c])
#     ]

#     return feature_cols


# # ---------------------------------------------------------------------
# # Data preparation
# # ---------------------------------------------------------------------
# def prepare_data(df: pd.DataFrame, feature_cols, label_col='label'):
#     """
#     Convert string labels ('LABEL_0', 'LABEL_1') to numeric (0, 1).
#     """
#     if label_col not in df.columns:
#         raise ValueError(f"Label column '{label_col}' not found")

#     X = df[feature_cols].copy().fillna(0)

#     label_map = {
#         'LABEL_0': 0,
#         'LABEL_1': 1
#     }

#     y = df[label_col].map(label_map)

#     if y.isna().any():
#         bad_vals = df.loc[y.isna(), label_col].unique()
#         raise ValueError(f"Unknown label values found: {bad_vals}")

#     return X.values, y.values.astype(int), X.columns.tolist()


# # ---------------------------------------------------------------------
# # Training & evaluation
# # ---------------------------------------------------------------------
# def train_and_evaluate(X_train, X_test, y_train, y_test):
#     """
#     Train XGBClassifier and evaluate on test set.
#     """

#     model = XGBClassifier(
#         n_estimators=300,
#         max_depth=6,
#         learning_rate=0.05,
#         eval_metric='logloss',
#         random_state=42,
#         n_jobs=-1
#     )

#     model.fit(X_train, y_train)

#     y_pred = model.predict(X_test)

#     metrics = {
#         'accuracy': float(accuracy_score(y_test, y_pred)),
#         'precision': float(precision_score(y_test, y_pred, zero_division=0)),
#         'recall': float(recall_score(y_test, y_pred, zero_division=0)),
#         'f1': float(f1_score(y_test, y_pred, zero_division=0))
#     }

#     if len(np.unique(y_test)) == 2:
#         y_proba = model.predict_proba(X_test)[:, 1]
#         metrics['roc_auc'] = float(roc_auc_score(y_test, y_proba))

#     metrics['confusion_matrix'] = confusion_matrix(y_test, y_pred).tolist()
#     metrics['classification_report'] = classification_report(
#         y_test, y_pred, zero_division=0
#     )

#     return model, metrics


# # ---------------------------------------------------------------------
# # Main
# # ---------------------------------------------------------------------
# def main(
#     input_path_str: str,
#     outdir_str: str,
#     start_col: str = 'num_emojis',
#     label_col: str = 'label',
#     test_size: float = 0.2,
#     random_state: int = 42
# ):
#     # EXCLUDE_COLS = {
#     #     'sentiment_label', 'sentiment_prob',
#     #     'irony_label', 'irony_prob',
#     #     'hate_label', 'hate_prob',
#     #     'offensive_label', 'offensive_prob',
#     #     'ai_confidence', 'num_emojis','num_text_emojis','num_caps_words','num_unicode_chars','contains_media','contains_link','num_tagged_people,tagged_grok','used_slang'
#     # }

#     EXCLUDE_COLS = {
#         'sentiment_label', 'sentiment_prob',
#         'irony_label', 'irony_prob',
#         'hate_label', 'hate_prob',
#         'offensive_label', 'offensive_prob',
#         'ai_confidence',
#     }

#     input_path = Path(input_path_str)
#     outdir = Path(outdir_str)
#     outdir.mkdir(parents=True, exist_ok=True)

#     df = pd.read_pickle(input_path)

#     # Feature selection
#     # feature_cols = select_feature_columns(
#     #     df,
#     #     start_col=start_col,
#     #     exclude_cols=EXCLUDE_COLS
#     # )
#     cols = ['num_emojis','num_text_emojis','num_caps_words','num_unicode_chars','contains_media','contains_link','num_tagged_people','tagged_grok','used_slang']


#     feature_cols = [
#         c for c in cols
#         if c not in EXCLUDE_COLS
#         and pd.api.types.is_numeric_dtype(df[c])
#     ]


#     print(f"Using {len(feature_cols)} feature columns")

#     # Prepare data
#     X, y, feature_names = prepare_data(df, feature_cols, label_col)

#     # Debug label distribution
#     print("Label distribution (full):", np.bincount(y))

#     # Stratified split
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y,
#         test_size=test_size,
#         random_state=random_state,
#         stratify=y
#     )

#     print("Train label distribution:", np.bincount(y_train))
#     print("Test label distribution:", np.bincount(y_test))

#     # Train & evaluate
#     model, metrics = train_and_evaluate(X_train, X_test, y_train, y_test)

#     # Save artifacts
#     joblib.dump(model, outdir / "xgb_model.joblib")
#     pd.DataFrame({'feature': feature_names}).to_csv(
#         outdir / "xgb_features.csv", index=False
#     )

#     import json
#     with open(outdir / "xgb_metrics.json", 'w', encoding='utf-8') as f:
#         json.dump(metrics, f, indent=2)

#     # Print results
#     print("\nTraining complete. Metrics:")
#     for k, v in metrics.items():
#         if k in ('confusion_matrix', 'classification_report'):
#             continue
#         print(f"  {k}: {v}")

#     print("\nConfusion matrix:")
#     print(metrics['confusion_matrix'])

#     print("\nClassification report:\n")
#     print(metrics['classification_report'])


# # ---------------------------------------------------------------------
# # Entry point
# # ---------------------------------------------------------------------
# if __name__ == '__main__':

#     input_path = r'data-ai-slop-detector/filtered/filtered.pkl'
#     outdir = r'models'

#     main(
#         input_path_str=input_path,
#         outdir_str=outdir,
#         start_col='num_emojis',
#         label_col='label',
#         test_size=0.2,
#         random_state=42
#     )



# # if __name__ == '__main__':
# #     # Simple invocation: set the input path and parameters here and run.
# #     # Edit these values directly when you want to run with different data/params.
# #     input = r'data-ai-slop-detector/label_full1.csv'   # path to your pickle file
# #     outdir = r'models'               # directory to save model and metrics
# #     start_col = 'num_emojis'         # start selecting features from this column
# #     label_col = 'label'              # label column
# #     test_size = 0.2
# #     random_state = 42
# #     stratify = True                  # set to True to use stratified split when possible

# #     main(input, outdir, start_col=start_col, label_col=label_col,
# #          test_size=test_size, random_state=random_state, stratify=stratify)



from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)
import joblib
import json
from xgboost import XGBClassifier

# ---------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------
def select_feature_columns(df: pd.DataFrame, start_col: str = 'num_emojis', exclude_cols=None):
    if exclude_cols is None:
        exclude_cols = set()
    cols = list(df.columns)
    if start_col not in cols:
        raise ValueError(f"Start column '{start_col}' not found")
    start_idx = cols.index(start_col)
    feature_cols = [
        c for c in cols[start_idx:]
        if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])
    ]
    return feature_cols

# ---------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------
def prepare_data(df: pd.DataFrame, feature_cols, label_col='label'):
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found")

    X = df[feature_cols].copy().fillna(0)
    label_map = {'LABEL_0': 0, 'LABEL_1': 1}
    y = df[label_col].map(label_map)

    if y.isna().any():
        bad_vals = df.loc[y.isna(), label_col].unique()
        raise ValueError(f"Unknown label values found: {bad_vals}")

    return X.values, y.values.astype(int), X.columns.tolist()

# ---------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------
def train_and_evaluate(X_train, X_test, y_train, y_test):
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, zero_division=0)),
        'f1': float(f1_score(y_test, y_pred, zero_division=0))
    }

    if len(np.unique(y_test)) == 2:
        y_proba = model.predict_proba(X_test)[:, 1]
        metrics['roc_auc'] = float(roc_auc_score(y_test, y_proba))

    metrics['confusion_matrix'] = confusion_matrix(y_test, y_pred).tolist()
    metrics['classification_report'] = classification_report(y_test, y_pred, zero_division=0)

    return model, metrics

# ---------------------------------------------------------------------
# Main Logic
# ---------------------------------------------------------------------
def main(
    input_path_str: str,
    base_outdir_str: str,
    label_col: str = 'label',
    test_size: float = 0.2,
    random_state: int = 42
):
    EXCLUDE_COLS = {
        'sentiment_label', 'sentiment_prob',
        'irony_label', 'irony_prob',
        'hate_label', 'hate_prob',
        'offensive_label', 'offensive_prob',
        'ai_confidence',
    }

    input_path = Path(input_path_str)
    
    # --- TẠO THƯ MỤC RIÊNG CHO TỪNG FILE ---
    # Ví dụ: input là 'filtered1.pkl' -> tạo thư mục 'models/filtered1/'
    file_id = input_path.stem 
    outdir = Path(base_outdir_str) / file_id
    outdir.mkdir(parents=True, exist_ok=True)

    # --- IN HEADER RÕ RÀNG ---
    print("\n" + "="*60)
    print(f" >>> ĐANG XỬ LÝ FILE: {input_path.name}")
    print(f" >>> Output folder: {outdir}")
    print("="*60)

    try:
        df = pd.read_pickle(input_path)
    except FileNotFoundError:
        print(f"LỖI: Không tìm thấy file {input_path}")
        return

    # cols = ['num_emojis','num_text_emojis','num_caps_words','num_unicode_chars','contains_media','contains_link','num_tagged_people','tagged_grok','used_slang']

    # feature_cols = [
    #     c for c in cols
    #     if c not in EXCLUDE_COLS
    #     and pd.api.types.is_numeric_dtype(df[c])
    # ]

    feature_cols = select_feature_columns(
        df,
        start_col='num_emojis',
        exclude_cols=EXCLUDE_COLS
    )

    print(f"File {input_path.name}: Using {len(feature_cols)} feature columns")

    X, y, feature_names = prepare_data(df, feature_cols, label_col)
    
    print(f"File {input_path.name}: Train label dist: {np.bincount(y)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    model, metrics = train_and_evaluate(X_train, X_test, y_train, y_test)

    # Save artifacts
    joblib.dump(model, outdir / "xgb_model.joblib")
    
    # Save Feature Importance
    fi_df = pd.DataFrame({'feature': feature_names, 'importance': model.feature_importances_})
    fi_df = fi_df.sort_values(by='importance', ascending=False)
    fi_df.to_csv(outdir / "xgb_features.csv", index=False)

    with open(outdir / "xgb_metrics.json", 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    # Print results specific to this file
    print(f"\n--- KẾT QUẢ CHO FILE: {input_path.name} ---")
    for k, v in metrics.items():
        if k in ('confusion_matrix', 'classification_report'):
            continue
        print(f"  {k}: {v}")

    print("\nConfusion matrix:")
    print(metrics['confusion_matrix'])
    print("\nClassification report:")
    print(metrics['classification_report'])
    
    # In thêm Feature Importance (Optional)
    print("\nTop 5 Feature quan trọng nhất (XGBoost):")
    print(fi_df.head(5).to_string(index=False))
    print("-" * 60 + "\n")


# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------
if __name__ == '__main__':
    
    base_dir = r'data-ai-slop-detector/filtered'
    out_dir = r'models/xgb'
    
    # Danh sách các file cần chạy
    files_to_process = [
        'filtered1.pkl',
        'filtered2.pkl',
        'filtered3.pkl',
        'filtered4.pkl',
        'filtered5.pkl',
        'filtered6.pkl',
        'filtered7.pkl'

    ]

    # Vòng lặp chạy qua từng file
    for filename in files_to_process:
        full_path = Path(base_dir) / filename
        main(
            input_path_str=full_path,
            base_outdir_str=out_dir,
            label_col='label',
            test_size=0.2,
            random_state=42
        )