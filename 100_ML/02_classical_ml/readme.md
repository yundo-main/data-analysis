# Step 2: 머신러닝 기초

> **학습 목표**
> 1. 지도학습(분류·회귀)과 비지도학습(클러스터링)의 차이를 이해한다
> 2. Scikit-learn Pipeline으로 전처리 + 모델을 하나의 객체로 묶는다
> 3. 교차 검증과 하이퍼파라미터 튜닝으로 모델 성능을 체계적으로 개선한다
> 4. 평가 지표(Accuracy, F1, ROC-AUC, RMSE)를 목적에 맞게 선택한다

---

## ML 문제 유형 분류

![머신러닝 문제 유형 분류: 지도학습(분류·회귀)과 비지도학습(클러스터링)](diagrams/ml-problem-types.svg)

---

## 환경 설정

```bash
source ~/mlops-venv/bin/activate
pip install scikit-learn pandas numpy matplotlib seaborn joblib
```

---

## 1. 분류 (Classification)

### 개념: 결정 경계

분류 모델은 특성 공간에서 **결정 경계(decision boundary)**를 그려 클래스를 구분합니다.

```
Accuracy(y축)
  │  ● ● ● ●   (A등급: accuracy > 0.95)
  │  ● ● ●
  ┼ ─ ─ ─ ─ ─  ← 결정 경계
  │  ○ ○ ○ ○   (B등급: 0.90 < accuracy ≤ 0.95)
  │
  └──────────────── Loss(x축)
```

`02_classical_ml/src/classification.py`
```python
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
```

---

## 2. 회귀 (Regression)

회귀는 연속적인 수치를 예측합니다. "다음 실험의 정확도는?" 같은 질문에 답합니다.

`02_classical_ml/src/regression.py`
```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)
n = 500

# 실제 관계: accuracy = 0.9 - 0.5*loss + 0.01*log(batch) + noise
loss         = np.random.uniform(0.05, 0.40, n)
batch_size   = np.random.choice([16, 32, 64, 128], n).astype(float)
train_time   = np.random.exponential(30, n)
gpu_memory   = np.random.randint(4, 32, n).astype(float)
learning_rate = np.random.choice([0.1, 0.01, 0.001, 0.0001], n)

accuracy = (
    0.95
    - 0.6 * loss
    + 0.01 * np.log(batch_size)
    - 0.001 * learning_rate
    + np.random.normal(0, 0.02, n)   # 노이즈
).clip(0.5, 1.0)

df = pd.DataFrame({
    "loss": loss, "batch_size": batch_size, "train_time": train_time,
    "gpu_memory": gpu_memory, "learning_rate": learning_rate, "accuracy": accuracy
})

X = df.drop("accuracy", axis=1)
y = df["accuracy"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ── 모델 비교 ─────────────────────────────────────────────────
models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  LinearRegression())
    ]),
    "Ridge (L2 정규화)": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  Ridge(alpha=1.0))
    ]),
    "Lasso (L1 정규화, 특성 선택)": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  Lasso(alpha=0.001))
    ]),
    "Random Forest": Pipeline([
        ("model", RandomForestRegressor(n_estimators=100, random_state=42))
    ]),
    "Gradient Boosting": Pipeline([
        ("model", GradientBoostingRegressor(n_estimators=100, random_state=42))
    ]),
}

print("=== 회귀 모델 비교 (CV RMSE) ===")
for name, pipe in models.items():
    mse_scores = cross_val_score(pipe, X_train, y_train,
                                  cv=5, scoring="neg_mean_squared_error")
    rmse = np.sqrt(-mse_scores).mean()
    print(f"  {name:35s}: RMSE = {rmse:.5f}")

# ── 최종 평가 ─────────────────────────────────────────────────
best = models["Gradient Boosting"]
best.fit(X_train, y_train)
y_pred = best.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)

print(f"\n=== Gradient Boosting 테스트 성능 ===")
print(f"  RMSE: {rmse:.5f}  (낮을수록 좋음)")
print(f"  MAE:  {mae:.5f}   (낮을수록 좋음)")
print(f"  R²:   {r2:.4f}   (1에 가까울수록 좋음)")

# ── 정규화 효과 설명 ──────────────────────────────────────────
lasso = models["Lasso (L1 정규화, 특성 선택)"]
lasso.fit(X_train, y_train)
coef = lasso.named_steps["model"].coef_
print("\n=== Lasso 계수 (0이면 해당 특성 제거됨) ===")
for feat, c in zip(X.columns, coef):
    print(f"  {feat:15s}: {c:+.5f}  {'← 제거됨' if abs(c) < 1e-6 else ''}")
```

---

## 3. 클러스터링 (Clustering)

레이블 없이 데이터를 유사한 그룹으로 묶습니다.  
"어떤 실험 조건끼리 비슷한가?" 를 자동으로 발견합니다.

`02_classical_ml/src/clustering.py`
```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

np.random.seed(42)
n = 300

df = pd.DataFrame({
    "accuracy":    np.random.uniform(0.70, 0.99, n),
    "loss":        np.random.uniform(0.05, 0.40, n),
    "train_time":  np.random.exponential(30, n),
    "gpu_memory":  np.random.randint(4, 32, n).astype(float),
})

X = StandardScaler().fit_transform(df)

# ── 1. 최적 K 결정 (Elbow Method) ────────────────────────────
inertias = []
sil_scores = []
K_range = range(2, 9)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X, km.labels_))

best_k = K_range[np.argmax(sil_scores)]
print(f"최적 K (실루엣 기준): {best_k}")

# ── 2. K-Means 클러스터링 ─────────────────────────────────────
km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["cluster_kmeans"] = km.fit_predict(X)

print("\n=== K-Means 클러스터별 평균 ===")
print(df.groupby("cluster_kmeans")[["accuracy", "loss", "train_time"]].mean().round(3))

# ── 3. 실루엣 점수 해석 ───────────────────────────────────────
# 실루엣 점수: -1 ~ 1 (1에 가까울수록 클러스터가 잘 분리됨)
final_sil = silhouette_score(X, df["cluster_kmeans"])
print(f"\n실루엣 점수: {final_sil:.4f}")
print("해석: 0.2↑=약한 구조, 0.5↑=중간, 0.7↑=강한 구조")

# ── 4. PCA로 2D 시각화 ────────────────────────────────────────
# PCA: 고차원 데이터를 주요 분산 방향으로 2D로 압축
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1],
                       c=df["cluster_kmeans"], cmap="tab10", alpha=0.6, s=20)
plt.colorbar(scatter)
plt.title(f"K-Means (K={best_k}) — PCA 2D")
plt.xlabel("PC1")
plt.ylabel("PC2")

# ── 5. DBSCAN (밀도 기반, 이상치 자동 탐지) ──────────────────
# eps: 이웃 반경, min_samples: 최소 이웃 수
# 이상치는 cluster = -1로 표시됨
dbscan = DBSCAN(eps=0.8, min_samples=5)
df["cluster_dbscan"] = dbscan.fit_predict(X)

n_clusters = len(set(df["cluster_dbscan"])) - (1 if -1 in df["cluster_dbscan"].values else 0)
n_outliers = (df["cluster_dbscan"] == -1).sum()
print(f"\nDBSCAN — 클러스터 수: {n_clusters}, 이상치: {n_outliers}건")

plt.subplot(1, 2, 2)
scatter2 = plt.scatter(X_2d[:, 0], X_2d[:, 1],
                        c=df["cluster_dbscan"], cmap="tab10", alpha=0.6, s=20)
plt.colorbar(scatter2)
plt.title(f"DBSCAN — {n_clusters}클러스터 + {n_outliers}이상치")
plt.xlabel("PC1")
plt.ylabel("PC2")

plt.tight_layout()
plt.savefig("02_classical_ml/src/clustering.png", dpi=150)
print("시각화 저장: 02_classical_ml/src/clustering.png")
```

---

## 4. Scikit-learn Pipeline

Pipeline은 전처리와 모델을 하나로 묶어, 데이터 누수(data leakage)를 방지하고 코드를 단순화합니다.

```
Pipeline 없이:                    Pipeline 사용:
─────────────────────────────     ──────────────────────────────
scaler.fit(X_train)               pipe = Pipeline([
X_train_s = scaler.transform(..)     ("imputer", SimpleImputer()),
X_test_s  = scaler.transform(..)     ("scaler",  StandardScaler()),
model.fit(X_train_s, y_train)        ("model",   RandomForest()),
pred = model.predict(X_test_s)    ])
                                  pipe.fit(X_train, y_train)
↑ 실수하기 쉽고 코드가 김         pred = pipe.predict(X_test)
                                  ↑ 깔끔하고 실수 없음
```

`02_classical_ml/src/pipeline_tuning.py`
```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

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
joblib.dump(best_pipe, "02_classical_ml/src/best_classifier.pkl")
print("모델 저장: 02_classical_ml/src/best_classifier.pkl")

# 로드 및 재사용
loaded = joblib.load("02_classical_ml/src/best_classifier.pkl")
print(f"로드 후 예측 (첫 3건): {loaded.predict(X_test.head(3)).tolist()}")
```

---

## 5. 평가 지표 선택 가이드

```
문제 유형          클래스 불균형?    추천 지표
────────────────   ──────────────    ───────────────────────────────
이진 분류          균형              Accuracy, F1
이진 분류          불균형            F1, ROC-AUC, Precision-Recall
다중 분류          균형              Accuracy, Macro F1
다중 분류          불균형            Weighted F1
회귀               -                 RMSE (이상치 민감), MAE (로버스트), R²
```

> **Accuracy의 함정**: 암 진단 데이터에서 음성이 99%라면, 항상 "음성"이라고만 예측해도 Accuracy = 99%입니다. 이럴 때는 F1이나 ROC-AUC를 써야 합니다.

---

## 실습 과제

### 기초
- [ ] `python 02_classical_ml/src/classification.py` — 4가지 모델 CV 점수 비교, 최고 모델 확인
- [ ] `python 02_classical_ml/src/regression.py` — Lasso의 0이 된 계수 확인 (특성 선택 효과)
- [ ] `python 02_classical_ml/src/clustering.py` — K-Means vs DBSCAN 시각화 비교

### 중급
- [ ] `pipeline_tuning.py` 실행 — GridSearchCV 결과에서 최적 파라미터 확인
- [ ] `sklearn.datasets.load_wine()` 데이터로 분류 파이프라인 구성 (3클래스)
- [ ] 실험 데이터에서 "정확도 등급 예측" 모델을 학습하고 `best_classifier.pkl`로 저장

### 심화
- [ ] `RandomizedSearchCV`로 더 넓은 하이퍼파라미터 공간 탐색 (GridSearch보다 빠름)
- [ ] `StratifiedKFold`로 클래스 비율을 유지하는 교차 검증 구현
- [ ] 학습된 모델의 예측 결과를 인프라 PostgreSQL `experiments` 테이블에 저장

---

## 참고 자료
- [Scikit-learn 공식 문서](https://scikit-learn.org/stable/)
- [Scikit-learn Pipeline 가이드](https://scikit-learn.org/stable/modules/pipeline.html)
- [모델 평가 지표](https://scikit-learn.org/stable/modules/model_evaluation.html)
