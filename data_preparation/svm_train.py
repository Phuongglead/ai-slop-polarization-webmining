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


def extract_vector_matrix(df: pd.DataFrame):
    """Find a column containing vectorized text and return an (N, D) numpy array.

    This will look for common column names and try to parse values that are lists,
    numpy arrays, or string representations like "[0.1, 0.2]" or "0.1 0.2 0.3".
    Returns (X, feature_names).
    """
    col = 'vectorise_text'
    s = df[col]

    # Find first non-null element to inspect type
    first = None
    for v in s:
        if pd.notna(v):
            first = v
            break

    if first is None:
        # empty column -> return empty array
        return np.zeros((len(s), 0)), []

    # If elements are already list/ndarray-like, stack directly (no parsing)
    if isinstance(first, (list, tuple, np.ndarray)):
        # convert each element to numpy array, pad missing with zeros of same length
        ref = np.array(first, dtype=float)
        def to_array(v):
            if pd.isna(v):
                return np.zeros_like(ref)
            return np.array(v, dtype=float)
        X = np.vstack([to_array(v) for v in s])
        D = X.shape[1]
        feature_names = [f'vec_{i}' for i in range(D)]
        return X, feature_names

    # If elements are strings, try parsing literal lists like "[0.1, 0.2]"
    if isinstance(first, str):
        import ast
        try:
            parsed = ast.literal_eval(first)
            if isinstance(parsed, (list, tuple)):
                ref = np.array(parsed, dtype=float)
                def parse_literal(v):
                    if pd.isna(v):
                        return np.zeros_like(ref)
                    return np.array(ast.literal_eval(v), dtype=float)
                X = np.vstack([parse_literal(v) for v in s])
                D = X.shape[1]
                feature_names = [f'vec_{i}' for i in range(D)]
                return X, feature_names
        except Exception:
            # fallback to whitespace-separated floats
            def parse_space(v):
                if pd.isna(v):
                    return None
                parts = str(v).strip().split()
                return np.array([float(x) for x in parts], dtype=float)

            test = parse_space(first)
            if test is None:
                raise ValueError(f"Could not parse vector column '{col}' (unexpected format)")
            X = np.vstack([parse_space(v) if pd.notna(v) else np.zeros_like(test) for v in s])
            D = X.shape[1]
            feature_names = [f'vec_{i}' for i in range(D)]
            return X, feature_names

    raise ValueError(f"Unsupported vector element type: {type(first)} in column {col}")

    # Build synthetic feature names
    D = X.shape[1]
    feature_names = [f'vec_{i}' for i in range(D)]
    return X, feature_names


def prepare_X_y_from_df(df: pd.DataFrame, X: np.ndarray, label_col='label'):
    """Given X matrix and dataframe, map labels and return X_trim, y, feature_names.

    Drops rows with missing labels and keeps X rows in sync.
    """
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found")

    y_raw = df[label_col]

    # map expected string labels to integers
    mapping = {
        'LABEL_0': 0,
        'LABEL_1': 1,
    }

    y_mapped = y_raw.map(mapping)
    if y_mapped.isna().any():
        unknowns = pd.unique(y_raw[y_mapped.isna()])
        raise ValueError(f"Unknown label values found (expected label_0/label_1 or 0/1): {unknowns}")

    # Drop rows with missing label just in case
    mask = ~y_mapped.isna()
    X_clean = X[mask.values]
    y_clean = y_mapped[mask].values.astype(int)

    # synthetic feature names
    feature_names = [f'vec_{i}' for i in range(X_clean.shape[1])]
    return X_clean, y_clean, feature_names


from sklearn.ensemble import BaggingClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
import numpy as np

def train_and_evaluate(X_train, X_test, y_train, y_test):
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


def main(input_path_str: str, outdir_str: str, label_col: str = 'label', test_size: float = 0.2, random_state: int = 42, stratify: bool = True):
    input_path = Path(input_path_str)
    outdir = Path(outdir_str)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path)

    X_raw, feature_names = extract_vector_matrix(df)
    X, y, feature_names = prepare_X_y_from_df(df, X_raw, label_col=label_col)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y if stratify and len(np.unique(y))>1 else None)

    model, metrics, coef = train_and_evaluate(X_train, X_test, y_train, y_test)

    # Save artifacts
    joblib.dump(model, outdir / 'svm_model.joblib')
    pd.DataFrame({'feature': feature_names}).to_csv(outdir / 'svm_features_1.csv', index=False)
    with open(outdir / 'svm_metrics_1.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    # Save coefficients if available
    if coef is not None:
        fi_df = pd.DataFrame({'feature': feature_names, 'coef': coef})
        fi_df['abs_coef'] = fi_df['coef'].abs()
        fi_df = fi_df.sort_values('abs_coef', ascending=False)
        fi_df.to_csv(outdir / 'svm_feature_coefs_1.csv', index=False)

    # Print summary to compare with XGB output
    print("Training complete. Model and artifacts saved to:", outdir)
    print("Metrics:")
    for k, v in metrics.items():
        if k in ('confusion_matrix', 'classification_report'):
            continue
        print(f"  {k}: {v}")
    print('\nConfusion matrix:')
    print(metrics['confusion_matrix'])
    print('\nClassification report:\n')
    print(metrics['classification_report'])


if __name__ == '__main__':
    # Edit these variables and run the script
    input = r'data-ai-slop-detector/label_full1.csv'
    outdir = r'models/svm'
    main(input, outdir)
