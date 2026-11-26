import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from neural_network import MLP
from dataset import make_loaders
import os

# 한글 폰트 설정 (WSL/Ubuntu)
plt.rcParams["axes.unicode_minus"] = False

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()   # 학습 모드 (Dropout, BatchNorm 활성화)
    total_loss = 0
    correct = 0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        # ① 기울기 초기화 (누적되므로 매번 초기화 필수)
        optimizer.zero_grad()
        # ② 순전파
        y_pred = model(X_batch)
        # ③ 손실 계산
        loss = criterion(y_pred, y_batch)
        # ④ 역전파
        loss.backward()
        # ⑤ 파라미터 업데이트
        optimizer.step()

        total_loss += loss.item()
        correct += (y_pred.argmax(dim=1) == y_batch).sum().item()

    avg_loss = total_loss / len(loader)
    accuracy = correct / len(loader.dataset)
    return avg_loss, accuracy


def evaluate(model, loader, criterion, device):
    model.eval()   # 평가 모드 (Dropout, BatchNorm 비활성화)
    total_loss = 0
    correct = 0

    with torch.no_grad():   # 기울기 추적 불필요 → 메모리 절약
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            total_loss += loss.item()
            correct += (y_pred.argmax(dim=1) == y_batch).sum().item()

    return total_loss / len(loader), correct / len(loader.dataset)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"디바이스: {device}")

    train_loader, val_loader, _ = make_loaders(batch_size=32)

    model     = MLP(input_dim=5, hidden_dims=[64, 32], output_dim=3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0
    EPOCHS = 30

    print(f"\n{'에포크':>6} {'학습손실':>10} {'검증손실':>10} {'학습정확도':>10} {'검증정확도':>10}")
    print("-" * 55)

    os.makedirs("03_deep_learning/src", exist_ok=True)
    
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        vl_loss, vl_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(vl_acc)

        if epoch % 5 == 0:
            print(f"{epoch:>6} {tr_loss:>10.4f} {vl_loss:>10.4f} "
                  f"{tr_acc:>10.4f} {vl_acc:>10.4f}")

        # 최고 모델 저장
        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), "03_deep_learning/src/best_model.pt")

    print(f"\n최고 검증 정확도: {best_val_acc:.4f} → 03_deep_learning/src/best_model.pt 저장")

    # ── 학습 곡선 시각화 ──────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history["train_loss"], label="학습 손실")
    ax1.plot(history["val_loss"],   label="검증 손실", linestyle="--")
    ax1.set_title("손실 곡선")
    ax1.set_xlabel("에포크")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(history["train_acc"], label="학습 정확도")
    ax2.plot(history["val_acc"],   label="검증 정확도", linestyle="--")
    ax2.set_title("정확도 곡선")
    ax2.set_xlabel("에포크")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("03_deep_learning/src/training_curves.png", dpi=150)
    print("학습 곡선 저장: 03_deep_learning/src/training_curves.png")

    return model, history


if __name__ == "__main__":
    main()
