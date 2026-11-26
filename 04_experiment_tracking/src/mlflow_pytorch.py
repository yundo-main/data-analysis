import torch
import torch.nn as nn
import torch.optim as optim
import mlflow
import mlflow.pytorch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import os

os.makedirs("04_experiment_tracking/src", exist_ok=True)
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
