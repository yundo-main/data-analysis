import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib
import os

np.random.seed(42)
n = 500
df = pd.DataFrame({
    "loss":        np.random.uniform(0.05, 0.40, n),
    "train_time":  np.random.exponential(30, n),
    "gpu_memory":  np.random.randint(4, 32, n).astype(float),
    "batch_size":  np.random.choice([16., 32., 64., 128.], n),
    "learning_rate": np.random.choice([0.1, 0.01, 0.001, 0.0001], n),
})
# 결측값 추가
df.loc[np.random.choice(n, 20), "gpu_memory"] = np.nan

accuracy = (0.95 - 0.6*df["loss"] + 0.005*np.log(df["batch_size"])
            + np.random.normal(0, 0.02, n)).clip(0.5, 1.0)
df["grade"] = pd.cut(accuracy, bins=[0, 0.85, 0.92, 1.0], labels=["C","B","A"])

X = df.drop("grade", axis=1)
y = df["grade"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                     stratify=y, random_state=42)

# ── Pipeline 구성 ──────────────────────────────────────────────
pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),  # 결측값: 중앙값 대체
    ("scaler",  StandardScaler()),                  # 표준화
    ("model",   RandomForestClassifier(random_state=42)),
])

# ── 하이퍼파라미터 튜닝 (GridSearchCV) ────────────────────────
# Pipeline 파라미터명: {스텝명}__{파라미터명}
param_grid = {
    "model__n_estimators":  [50, 100, 200],
    "model__max_depth":     [None, 5, 10],
    "model__min_samples_split": [2, 5],
}

grid_search = GridSearchCV(
    pipe, param_grid,
    cv=5, scoring="f1_macro",
    n_jobs=-1, verbose=1
)
grid_search.fit(X_train, y_train)

print(f"\n최적 파라미터: {grid_search.best_params_}")
print(f"최고 CV F1:   {grid_search.best_score_:.4f}")

best_pipe = grid_search.best_estimator_
y_pred = best_pipe.predict(X_test)
print("\n=== 테스트 성능 ===")
print(classification_report(y_test, y_pred))

# ── 모델 저장 (joblib) ────────────────────────────────────────
os.makedirs("02_classical_ml/src", exist_ok=True)
joblib.dump(best_pipe, "02_classical_ml/src/best_classifier.pkl")
print("모델 저장: 02_classical_ml/src/best_classifier.pkl")

# 로드 및 재사용
loaded = joblib.load("02_classical_ml/src/best_classifier.pkl")
print(f"로드 후 예측 (첫 3건): {loaded.predict(X_test.head(3)).tolist()}")
