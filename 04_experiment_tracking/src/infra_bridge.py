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

try:
    # 인프라 모듈 import
    from database import SessionLocal
    from crud import create_model, create_experiment, get_model
    from mongo_crud import insert_event, insert_log
    INFRA_AVAILABLE = True
except ImportError:
    print("Warning: Could not import infra modules. Running in mock mode.")
    INFRA_AVAILABLE = False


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

    pg_model_id = -1
    
    if INFRA_AVAILABLE:
        # ── 인프라 PostgreSQL: 모델 등록 ──────────────────────────────
        db = SessionLocal()
        pg_model = create_model(db, model_name, version, framework)
        pg_model_id = pg_model.id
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
    else:
        print("[Mock] infra modules unavailable. Skipping DB insertions.")
        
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
            "pg_model_id": pg_model_id,   # 인프라와의 연결 고리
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

    pg_exp_id = -1
    if INFRA_AVAILABLE:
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
        pg_exp_id = pg_exp.id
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
    print(f"  INFRA-PG model_id : {pg_model_id}")
    print(f"  INFRA-PG exp_id  : {pg_exp_id}")
    print(f"  최고 검증 정확도  : {best_val_acc:.4f}")

    return {
        "mlflow_run_id": run_id,
        "pg_model_id":   pg_model_id,
        "pg_exp_id":     pg_exp_id,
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
