import mlflow
import mlflow.sklearn
import mlflow.pytorch
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import os

# ── 1. MLflow 추적 서버 설정 ──────────────────────────────────
# 로컬 파일 기반 (기본): mlruns/ 폴더에 저장
os.makedirs("04_experiment_tracking/src", exist_ok=True)
mlflow.set_tracking_uri("./mlruns")

# 실험 이름 지정 (없으면 생성)
mlflow.set_experiment("model-grade-classification")

# ── 2. 데이터 준비 ────────────────────────────────────────────
np.random.seed(42)
n = 500
loss        = np.random.uniform(0.05, 0.40, n)
batch_size  = np.random.choice([16., 32., 64., 128.], n)
train_time  = np.random.exponential(30, n)
gpu_memory  = np.random.randint(4, 32, n).astype(float)
lr          = np.random.choice([0.1, 0.01, 0.001, 0.0001], n)
accuracy    = (0.95 - 0.6*loss + 0.01*np.log(batch_size)
               + np.random.normal(0, 0.02, n)).clip(0.5, 1.0)

df = pd.DataFrame({
    "loss": loss, "batch_size": batch_size,
    "train_time": train_time, "gpu_memory": gpu_memory, "lr": lr
})
y = pd.cut(accuracy, bins=[0, 0.85, 0.92, 1.0], labels=["C", "B", "A"])

X_train, X_test, y_train, y_test = train_test_split(
    df, y, test_size=0.2, stratify=y, random_state=42
)

# ── 3. MLflow Run으로 실험 기록 ───────────────────────────────
params_list = [
    {"n_estimators": 50,  "max_depth": 5,    "min_samples_split": 2},
    {"n_estimators": 100, "max_depth": 10,   "min_samples_split": 2},
    {"n_estimators": 200, "max_depth": None, "min_samples_split": 5},
]

for params in params_list:
    # with mlflow.start_run(): 블록 안의 모든 내용이 하나의 실험 실행
    with mlflow.start_run(run_name=f"RF_n{params['n_estimators']}_d{params['max_depth']}"):

        # ① 파라미터 기록
        mlflow.log_params(params)
        mlflow.log_param("model_type", "RandomForest")
        mlflow.log_param("test_size", 0.2)

        # ② 모델 학습
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model",  RandomForestClassifier(**params, random_state=42))
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        # ③ 지표 기록
        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred, average="macro")
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_macro", f1)

        # ④ 모델 아티팩트 저장 (자동으로 mlruns/에 저장됨)
        mlflow.sklearn.log_model(pipe, artifact_path="model")

        print(f"  n_estimators={params['n_estimators']:3d}  "
              f"depth={str(params['max_depth']):4s}  "
              f"acc={acc:.4f}  f1={f1:.4f}")
        print(f"    run_id: {mlflow.active_run().info.run_id[:8]}...")

print("\nMLflow UI 실행: mlflow ui --port 5000")
print("브라우저에서 http://localhost:5000 접속")
