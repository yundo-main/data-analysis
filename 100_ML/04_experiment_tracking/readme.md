# Step 4: 실험 관리 & MLOps 브릿지

> **학습 목표**
> 1. MLflow로 실험 파라미터·지표·아티팩트를 자동으로 추적한다
> 2. MLflow Model Registry로 모델 버전을 관리한다
> 3. 학습 결과를 인프라 PostgreSQL에 자동 연동하는 브릿지를 구현한다
> 4. 이 과정(ML 학습)과 MLOps 인프라가 어떻게 연결되는지 이해한다

---

## 왜 실험 관리가 필요한가

모델을 개발하다 보면 이런 일이 생깁니다.

```
실험 관리 없이:                      MLflow 사용 시:
──────────────────────────────       ─────────────────────────────────
"어제 어떤 파라미터 썼더라?"          UI에서 모든 실험 파라미터 한눈에
"accuracy 0.93이 어떤 모델이지?"     지표별 정렬·필터·비교 가능
"이 모델.pt 파일이 어느 실험거야?"    run_id로 모델-실험 1:1 연결
스프레드시트에 수동 기록...           자동 저장, 시각화, API 접근
```

---

## 환경 설정

```bash
source ~/mlops-venv/bin/activate
pip install mlflow sqlalchemy psycopg2-binary torch scikit-learn pandas numpy
```

---

## 1. MLflow 기초

`04_experiment_tracking/src/mlflow_basic.py`
```python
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

# ── 1. MLflow 추적 서버 설정 ──────────────────────────────────
# 로컬 파일 기반 (기본): mlruns/ 폴더에 저장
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
```

```bash
# 실험 실행 후 UI 확인
python 04_experiment_tracking/src/mlflow_basic.py
mlflow ui --port 5000
```

---

## 2. MLflow + PyTorch 학습 자동 추적

`04_experiment_tracking/src/mlflow_pytorch.py`
```python
import torch
import torch.nn as nn
import torch.optim as optim
import mlflow
import mlflow.pytorch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

mlflow.set_tracking_uri("./mlruns")
mlflow.set_experiment("pytorch-mlp-experiment")


class MLP(nn.Module):
    def __init__(self, input_dim, hidden, output_dim, dropout=0.2):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h),
                       nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def make_data(n=1000):
    np.random.seed(42)
    X = np.random.randn(n, 5).astype(np.float32)
    y = ((X[:, 0] - X[:, 1] + 0.5 * X[:, 2]) > 0).astype(int) * 2
    y += ((X[:, 0] + X[:, 1]) > 0.3).astype(int)
    y = y.clip(0, 2)
    split = int(0.8 * n)
    train_ds = TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(y[:split]))
    val_ds   = TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(y[split:]))
    return (DataLoader(train_ds, batch_size=32, shuffle=True),
            DataLoader(val_ds,   batch_size=32))


def run_experiment(hidden_dims, lr, epochs, dropout):
    train_loader, val_loader = make_data()
    device = torch.device("cpu")

    model     = MLP(5, hidden_dims, 3, dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    run_name = f"MLP_{'x'.join(map(str, hidden_dims))}_lr{lr}_ep{epochs}"

    with mlflow.start_run(run_name=run_name):
        # 파라미터 자동 기록
        mlflow.log_params({
            "hidden_dims": str(hidden_dims),
            "learning_rate": lr,
            "epochs": epochs,
            "dropout": dropout,
            "optimizer": "Adam",
        })

        best_val_acc = 0
        for epoch in range(1, epochs + 1):
            # 학습
            model.train()
            tr_correct = 0
            for X_b, y_b in train_loader:
                optimizer.zero_grad()
                out  = model(X_b)
                loss = criterion(out, y_b)
                loss.backward()
                optimizer.step()
                tr_correct += (out.argmax(1) == y_b).sum().item()
            tr_acc = tr_correct / len(train_loader.dataset)

            # 검증
            model.eval()
            vl_correct, vl_loss_sum = 0, 0
            with torch.no_grad():
                for X_b, y_b in val_loader:
                    out = model(X_b)
                    vl_loss_sum += criterion(out, y_b).item()
                    vl_correct  += (out.argmax(1) == y_b).sum().item()
            vl_acc  = vl_correct / len(val_loader.dataset)
            vl_loss = vl_loss_sum / len(val_loader)

            # 에포크별 지표 기록 (step=epoch으로 시계열 추적)
            mlflow.log_metrics({
                "train_accuracy": tr_acc,
                "val_accuracy":   vl_acc,
                "val_loss":       vl_loss,
            }, step=epoch)

            if vl_acc > best_val_acc:
                best_val_acc = vl_acc

        # 최종 지표
        mlflow.log_metric("best_val_accuracy", best_val_acc)

        # 모델 아티팩트 저장
        mlflow.pytorch.log_model(model, artifact_path="model")

        run_id = mlflow.active_run().info.run_id
        print(f"  {run_name}: best_val_acc={best_val_acc:.4f}  run_id={run_id[:8]}")
        return run_id, best_val_acc


if __name__ == "__main__":
    experiments = [
        {"hidden_dims": [32],       "lr": 0.01,  "epochs": 20, "dropout": 0.1},
        {"hidden_dims": [64, 32],   "lr": 0.001, "epochs": 30, "dropout": 0.2},
        {"hidden_dims": [128,64,32],"lr": 0.001, "epochs": 30, "dropout": 0.3},
    ]
    results = []
    for exp in experiments:
        run_id, acc = run_experiment(**exp)
        results.append((run_id, acc, exp))

    best = max(results, key=lambda x: x[1])
    print(f"\n최고 실험: run_id={best[0][:8]}  acc={best[1]:.4f}")
    print(f"파라미터: {best[2]}")
```

---

## 3. 인프라 PostgreSQL 브릿지

이 과정에서 학습한 결과를 인프라의 PostgreSQL에 자동으로 저장합니다.  
이것이 학습 결과와 인프라를 잇는 핵심입니다.

```
학습 (완료)                                 인프라 (저장소)
─────────────────────────────────           ──────────────────────────
mlflow run_id, best_val_acc            →    PostgreSQL experiments 테이블
모델 파라미터 (hidden_dims, lr, ...)   →    experiments.params (JSONB)
학습 완료 이벤트                       →    MongoDB raw_events 컬렉션
```

`04_experiment_tracking/src/infra_bridge.py`
```python
"""
학습 결과 → 인프라 PostgreSQL/MongoDB 자동 저장 브릿지

전제 조건:
  - 인프라 docker compose postgres + mongo 실행 중
  - 인프라 step1_app/database.py, crud.py 접근 가능
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__),
                             "../../T1_MLOps_Data_Infrastructure/step1_app"))

import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from datetime import datetime

# 인프라 모듈 import
from database import SessionLocal
from crud import create_model, create_experiment, get_model
from mongo_crud import insert_event, insert_log


class SimpleMLP(nn.Module):
    def __init__(self, input_dim=5, hidden=64, output_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, output_dim)
        )
    def forward(self, x): return self.net(x)


def train_and_save_to_t1(
    model_name: str,
    version: str,
    framework: str,
    hidden: int,
    lr: float,
    epochs: int,
):
    """
    1. 모델 학습
    2. MLflow에 실험 추적
    3. 인프라 PostgreSQL에 모델 + 실험 저장
    4. 인프라 MongoDB에 이벤트 + 로그 기록
    """
    print(f"\n{'='*55}")
    print(f"  학습 시작: {model_name} {version}")
    print(f"{'='*55}")

    # ── 인프라 PostgreSQL: 모델 등록 ──────────────────────────────
    db = SessionLocal()
    pg_model = create_model(db, model_name, version, framework)
    print(f"\n[INFRA-PG] 모델 등록: id={pg_model.id}")

    # ── 인프라 MongoDB: 학습 시작 이벤트 ─────────────────────────
    insert_event("train_start", "t0_bridge", {
        "model_id": pg_model.id,
        "model_name": model_name,
        "version": version,
        "hidden": hidden,
        "lr": lr,
        "epochs": epochs,
    })
    insert_log(pg_model.id, "INFO", "학습 파이프라인 시작",
               {"hidden": hidden, "lr": lr, "epochs": epochs})
    print(f"[INFRA-Mongo] train_start 이벤트 기록")

    # ── MLflow: 실험 추적 ──────────────────────────────────────
    mlflow.set_tracking_uri("./mlruns")
    mlflow.set_experiment("t0-t1-bridge")

    # ── 데이터 준비 ────────────────────────────────────────────
    np.random.seed(42)
    n = 800
    X = np.random.randn(n, 5).astype(np.float32)
    y = ((X[:, 0] - X[:, 1] + 0.5*X[:, 2]) > 0).astype(int) * 2
    y += ((X[:, 0] + X[:, 1]) > 0.3).astype(int)
    y = y.clip(0, 2)
    split = int(0.8 * n)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(y[:split])),
        batch_size=32, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(y[split:])),
        batch_size=32
    )

    model     = SimpleMLP(hidden=hidden)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_acc = 0
    best_val_loss = float("inf")

    with mlflow.start_run(run_name=f"{model_name}_{version}"):
        mlflow.log_params({
            "model_name": model_name,
            "version":    version,
            "hidden":     hidden,
            "lr":         lr,
            "epochs":     epochs,
            "pg_model_id": pg_model.id,   # 인프라와의 연결 고리
        })

        for epoch in range(1, epochs + 1):
            model.train()
            for X_b, y_b in train_loader:
                optimizer.zero_grad()
                loss = criterion(model(X_b), y_b)
                loss.backward()
                optimizer.step()

            model.eval()
            correct, loss_sum = 0, 0
            with torch.no_grad():
                for X_b, y_b in val_loader:
                    out = model(X_b)
                    loss_sum += criterion(out, y_b).item()
                    correct  += (out.argmax(1) == y_b).sum().item()
            val_acc  = correct / len(val_loader.dataset)
            val_loss = loss_sum / len(val_loader)

            mlflow.log_metrics({"val_accuracy": val_acc,
                                 "val_loss": val_loss}, step=epoch)

            if val_acc > best_val_acc:
                best_val_acc  = val_acc
                best_val_loss = val_loss

            if epoch % 5 == 0:
                print(f"  에포크 {epoch:3d}/{epochs}  "
                      f"val_acc={val_acc:.4f}  val_loss={val_loss:.4f}")

        mlflow.log_metric("best_val_accuracy", best_val_acc)
        mlflow.pytorch.log_model(model, "model")
        run_id = mlflow.active_run().info.run_id

    # ── 인프라 PostgreSQL: 실험 결과 저장 ─────────────────────────
    pg_exp = create_experiment(
        db,
        model_id=pg_model.id,
        accuracy=round(best_val_acc, 4),
        loss=round(best_val_loss, 4),
        params={
            "hidden":   hidden,
            "lr":       lr,
            "epochs":   epochs,
            "mlflow_run_id": run_id,   # MLflow와 연결
        }
    )
    print(f"\n[INFRA-PG] 실험 저장: exp_id={pg_exp.id}  "
          f"accuracy={pg_exp.accuracy}  loss={pg_exp.loss}")

    # ── 인프라 MongoDB: 학습 완료 이벤트 + 로그 ──────────────────
    insert_event("train_end", "t0_bridge", {
        "model_id":    pg_model.id,
        "exp_id":      pg_exp.id,
        "accuracy":    best_val_acc,
        "mlflow_run_id": run_id,
    })
    insert_log(pg_model.id, "INFO", "학습 완료 — 모델 저장",
               {"best_val_accuracy": best_val_acc,
                "mlflow_run_id": run_id[:8]})
    print(f"[INFRA-Mongo] train_end 이벤트 기록")

    db.close()

    print(f"\n[요약]")
    print(f"  MLflow  run_id   : {run_id[:12]}...")
    print(f"  INFRA-PG model_id : {pg_model.id}")
    print(f"  INFRA-PG exp_id  : {pg_exp.id}")
    print(f"  최고 검증 정확도  : {best_val_acc:.4f}")

    return {
        "mlflow_run_id": run_id,
        "pg_model_id":   pg_model.id,
        "pg_exp_id":     pg_exp.id,
        "best_val_acc":  best_val_acc,
    }


if __name__ == "__main__":
    # 여러 하이퍼파라미터로 실험 → 전부 인프라에 자동 저장
    configs = [
        {"model_name": "mlp-small",  "version": "v1.0", "framework": "pytorch",
         "hidden": 32,  "lr": 0.01,  "epochs": 20},
        {"model_name": "mlp-medium", "version": "v1.0", "framework": "pytorch",
         "hidden": 64,  "lr": 0.001, "epochs": 30},
        {"model_name": "mlp-large",  "version": "v1.0", "framework": "pytorch",
         "hidden": 128, "lr": 0.001, "epochs": 30},
    ]
    results = [train_and_save_to_t1(**cfg) for cfg in configs]

    best = max(results, key=lambda r: r["best_val_acc"])
    print(f"\n{'='*55}")
    print(f"  최고 모델: pg_model_id={best['pg_model_id']}")
    print(f"  정확도:    {best['best_val_acc']:.4f}")
    print(f"  MLflow:    {best['mlflow_run_id'][:12]}...")
    print(f"{'='*55}")
```

---

## 4. 전체 흐름 확인

```bash
# 1. 인프라 컨테이너 실행 (인프라 프로젝트 디렉토리에서)
docker compose -f docker/docker-compose.yml up -d postgres mongo

# 2. 브릿지 실행
source ~/mlops-venv/bin/activate
cd 04_experiment_tracking/src
python infra_bridge.py

# 3. 인프라 PostgreSQL에 저장된 결과 확인
docker exec -it mlops-postgres psql -U mlops -d mlops_db \
  -c "SELECT m.name, e.accuracy, e.loss, e.params->'mlflow_run_id' AS run_id
      FROM experiments e JOIN models m ON m.id = e.model_id
      ORDER BY e.accuracy DESC;"

# 4. MLflow UI에서 실험 추적 확인
mlflow ui --port 5000
# → http://localhost:5000

# 5. 인프라 FastAPI로 결과 조회
cd T1_MLOps_Data_Infrastructure/step1_app
uvicorn main:app --reload --port 8000
curl http://localhost:8000/experiments/1/stats
```

---

## 5. 학습 → 인프라 연결 전체 구조

```
학습 코드 (04_experiment_tracking/src/infra_bridge.py)
    │
    ├── MLflow
    │     ├── 파라미터 자동 기록 (hidden, lr, epochs)
    │     ├── 에포크별 지표 시계열 (val_accuracy, val_loss)
    │     └── 모델 아티팩트 저장 (.pt)
    │
    ├── 인프라 PostgreSQL
    │     ├── models 테이블: 모델 메타정보 (name, version, framework)
    │     └── experiments 테이블: 결과 (accuracy, loss, params+mlflow_run_id)
    │
    └── 인프라 MongoDB
          ├── raw_events: train_start, train_end 이벤트
          └── model_logs: 학습 진행 상황 로그
```

---

## 실습 과제

### 기초
- [ ] `python 04_experiment_tracking/src/mlflow_basic.py` 실행 후 `mlflow ui`로 3개 실험 비교
- [ ] `python 04_experiment_tracking/src/mlflow_pytorch.py` 실행 — 에포크별 val_accuracy 시계열 확인

### 중급
- [ ] 인프라 컨테이너 실행 후 `python 04_experiment_tracking/src/infra_bridge.py` 실행
- [ ] psql에서 `experiments.params->'mlflow_run_id'` 쿼리로 MLflow 연결 확인
- [ ] MLflow UI의 "Compare Runs"로 3개 모델 지표 비교 시각화

### 심화
- [ ] MLflow Model Registry에 최고 모델을 "Production" 스테이지로 등록
- [ ] `infra_bridge.py`에 "배포 성공/실패" 이벤트를 MongoDB에 추가 기록
- [ ] 인프라 FastAPI의 `/experiments/{id}/stats` 결과와 MLflow 지표를 비교 검증

---

## 참고 자료
- [MLflow 공식 문서](https://mlflow.org/docs/latest/)
- [MLflow Tracking 가이드](https://mlflow.org/docs/latest/tracking.html)
- [MLflow Model Registry](https://mlflow.org/docs/latest/model-registry.html)
- [PyTorch + MLflow 통합](https://mlflow.org/docs/latest/python_api/mlflow.pytorch.html)
