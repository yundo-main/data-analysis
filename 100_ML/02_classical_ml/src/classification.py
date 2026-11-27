import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score
)
import warnings
warnings.filterwarnings("ignore")

# ── 1. 데이터 준비 ────────────────────────────────────────────
np.random.seed(42)
n = 500

df = pd.DataFrame({
    "accuracy":    np.random.uniform(0.70, 0.99, n),
    "loss":        np.random.uniform(0.05, 0.40, n),
    "train_time":  np.random.exponential(30, n),
    "gpu_memory":  np.random.randint(4, 32, n).astype(float),
    "batch_size":  np.random.choice([16, 32, 64, 128], n).astype(float),
    "learning_rate": np.random.choice([0.1, 0.01, 0.001, 0.0001], n),
})

# 타깃: 정확도 등급 (A/B/C)
def grade(acc):
    if acc >= 0.95: return "A"
    if acc >= 0.90: return "B"
    return "C"

df["grade"] = df["accuracy"].apply(grade)

print("=== 클래스 분포 ===")
print(df["grade"].value_counts())

# 특성과 타깃 분리
feature_cols = ["loss", "train_time", "gpu_memory", "batch_size", "learning_rate"]
X = df[feature_cols]
y = df["grade"]

# ── 2. 학습/테스트 분리 ───────────────────────────────────────
# stratify=y: 각 분할에서 클래스 비율을 유지
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n학습: {len(X_train)}건, 테스트: {len(X_test)}건")

# ── 3. 모델 비교 ──────────────────────────────────────────────
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),        # 정규화 (로지스틱 회귀는 스케일에 민감)
        ("model",  LogisticRegression(max_iter=1000, random_state=42))
    ]),
    "Random Forest": Pipeline([
        # 랜덤 포레스트는 스케일 불변 → scaler 불필요 (추가해도 무방)
        ("model", RandomForestClassifier(n_estimators=100, random_state=42))
    ]),
    "Gradient Boosting": Pipeline([
        ("model", GradientBoostingClassifier(n_estimators=100, random_state=42))
    ]),
    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  SVC(kernel="rbf", probability=True, random_state=42))
    ]),
}

print("\n=== 모델 비교 (5-Fold 교차 검증) ===")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, pipeline in models.items():
    scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")
    results[name] = scores
    print(f"  {name:25s}: {scores.mean():.4f} ± {scores.std():.4f}")

# 최고 모델 선택
best_name = max(results, key=lambda k: results[k].mean())
print(f"\n최고 모델: {best_name}")

# ── 4. 최고 모델로 최종 평가 ──────────────────────────────────
best_pipeline = models[best_name]
best_pipeline.fit(X_train, y_train)
y_pred = best_pipeline.predict(X_test)

print(f"\n=== {best_name} 테스트 성능 ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ── 5. 특성 중요도 (Random Forest) ────────────────────────────
rf_pipeline = models["Random Forest"]
rf_pipeline.fit(X_train, y_train)
importances = rf_pipeline.named_steps["model"].feature_importances_

print("=== 특성 중요도 ===")
for feat, imp in sorted(zip(feature_cols, importances), key=lambda x: -x[1]):
    bar = "█" * int(imp * 50)
    print(f"  {feat:15s}: {bar} {imp:.4f}")
