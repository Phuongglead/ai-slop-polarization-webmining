"""svm_train_table.py

Train a Linear SVM on a CSV where all columns except the last are numeric features
and the last column is the label (label_0 / label_1 or 0/1).

Edit the `input` and `outdir` variables at the bottom and run:
    python .\data_preparation\svm_train_table.py

Outputs saved to outdir:
 - svm_model_table.joblib
 - svm_metrics_table.json
 - svm_features_table.csv
 - svm_feature_coefs_table.csv (if coefficients available)
"""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import joblib
import json
from sklearn.ensemble import BaggingClassifier


def select_feature_columns(
    df: pd.DataFrame,
    start_col: str = 'num_emojis',
    exclude_cols=None
):
    """
    Select numeric feature columns starting from `start_col`,
    excluding specified columns.
    """
    if exclude_cols is None:
        exclude_cols = set()

    cols = list(df.columns)

    if start_col not in cols:
        raise ValueError(f"Start column '{start_col}' not found")

    start_idx = cols.index(start_col)

    feature_cols = [
        c for c in cols[start_idx:]
        if c not in exclude_cols
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    return feature_cols

def load_table_xy(csv_path: Path):
    """Load CSV where last column is label and rest are features.

    Returns X (numpy array), y (numpy int array), feature_names (list).
    """
    df = pd.read_csv(csv_path)
    if df.shape[1] < 2:
        raise ValueError("Expected at least 2 columns (features + label)")

    feature_df = df.iloc[:, :-1]
    label_ser = df.iloc[:, -1]

    # map labels
    mapping = {
        'LABEL_0': 0,
        'LABEL_1': 1
    }

    y_mapped = label_ser.map(mapping)
    if y_mapped.isna().any():
        unknowns = pd.unique(label_ser[y_mapped.isna()])
        raise ValueError(f"Unknown label values found (expected label_0/label_1 or 0/1): {unknowns}")

    X = feature_df.values.astype(float)
    y = y_mapped.values.astype(int)
    feature_names = feature_df.columns.tolist()
    return X, y, feature_names


def train_and_evaluate_table(X_train, X_test, y_train, y_test):
    """
    Train an Ensemble of LinearSVCs using Bagging.
    """
    # 1. Định nghĩa mô hình cơ sở (Base Estimator)
    # Tăng max_iter để đảm bảo hội tụ
    base_svm = LinearSVC(
        class_weight='balanced', 
        max_iter=10000, 
        random_state=42,
        dual='auto' # Sklearn mới khuyến nghị để auto
    )

    # 2. Tạo Pipeline với Scaler (Quan trọng với SVM)
    # Lưu ý: Scaler phải nằm TRƯỚC Bagging hoặc nằm TRONG base estimator nếu muốn scale từng fold (thường scale toàn bộ trước thì nhanh hơn)
    # Tuy nhiên, để đúng chuẩn, ta nên scale feature rồi mới đưa vào mô hình.
    
    # Cách thiết lập chuẩn: Pipeline [Scaler -> Bagging[SVM]]
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('bagging_svm', BaggingClassifier(
            estimator=base_svm,
            n_estimators=100,  # SỐ LƯỢNG SVM: Ở đây dùng 10 SVM con
            max_samples=0.8,  # Mỗi SVM học trên 80% dữ liệu ngẫu nhiên
            max_features=1.0, # Dùng tất cả features
            bootstrap=True,   # Có lặp lại mẫu (Replacement)
            n_jobs=-1,        # Chạy song song tất cả CPU core -> Tốc độ nhanh hơn
            random_state=42
        ))
    ])

    print(f"Training Bagging Ensemble with 100 LinearSVC models...")
    pipeline.fit(X_train, y_train)

    # Dự đoán
    y_pred = pipeline.predict(X_test)

    # Tính toán metrics
    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, average='binary' if len(np.unique(y_test))==2 else 'weighted', zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, average='binary' if len(np.unique(y_test))==2 else 'weighted', zero_division=0)),
        'f1': float(f1_score(y_test, y_pred, average='binary' if len(np.unique(y_test))==2 else 'weighted', zero_division=0)),
    }

    # ROC AUC (BaggingClassifier hỗ trợ predict_proba hoặc decision_function tùy base estimator)
    if len(np.unique(y_test)) == 2:
        try:
            # Với Bagging + LinearSVC, ta dùng decision_function hoặc predict_proba
            if hasattr(pipeline, "predict_proba"):
                scores = pipeline.predict_proba(X_test)[:, 1]
            else:
                scores = pipeline.decision_function(X_test)
            metrics['roc_auc'] = float(roc_auc_score(y_test, scores))
        except Exception as e:
            print(f"Warning: Could not calculate ROC AUC: {e}")
            metrics['roc_auc'] = None

    metrics['confusion_matrix'] = confusion_matrix(y_test, y_pred).tolist()
    metrics['classification_report'] = classification_report(y_test, y_pred, zero_division=0)

    # Lưu ý: Với Bagging, ta không có 1 bộ coefficient (w) duy nhất.
    # Ta phải lấy trung bình coef của các mô hình con nếu muốn xem feature importance.
    avg_coef = None
    try:
        # Truy cập vào bước bagging
        bagging_step = pipeline.named_steps['bagging_svm']
        # Lấy tất cả các estimators con
        all_coefs = []
        for estimator in bagging_step.estimators_:
            # Estimator ở đây là LinearSVC
            all_coefs.append(estimator.coef_)
        
        # Tính trung bình trọng số của 10 mô hình
        avg_coef = np.mean(all_coefs, axis=0)[0]
    except Exception as e:
        print(f"Warning: Could not extract averaged coefficients: {e}")
        avg_coef = None

    return pipeline, metrics, avg_coef



def main(input_csv: str, outdir: str, test_size: float = 0.2, random_state: int = 42, stratify: bool = True):
    csv_path = Path(input_csv)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    X, y, feature_names = load_table_xy(csv_path)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y if stratify and len(np.unique(y))>1 else None)

    model, metrics, coef = train_and_evaluate_table(X_train, X_test, y_train, y_test)

    # Save
    joblib.dump(model, outdir / 'svm_model_table.joblib')
    pd.DataFrame({'feature': feature_names}).to_csv(outdir / 'svm_features_table_full_lsa.csv', index=False)
    with open(outdir / 'svm_metrics_table_full.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    if coef is not None:
        fi_df = pd.DataFrame({'feature': feature_names, 'coef': coef})
        fi_df['abs_coef'] = fi_df['coef'].abs()
        fi_df = fi_df.sort_values('abs_coef', ascending=False)
        fi_df.to_csv(outdir / 'svm_feature_coefs_table_full.csv', index=False)

    print('Training complete. Artifacts saved to:', outdir)
    print('Metrics:')
    for k, v in metrics.items():
        if k in ('confusion_matrix', 'classification_report'):
            continue
        print(f'  {k}: {v}')
    print('\nConfusion matrix:')
    print(metrics['confusion_matrix'])
    print('\nClassification report:\n')
    print(metrics['classification_report'])


if __name__ == '__main__':
    # Edit these variables then run the script
    input_csv = r'data-ai-slop-detector/label_full1.csv'
    outdir = r'models/svm'
    main(input_csv, outdir)
