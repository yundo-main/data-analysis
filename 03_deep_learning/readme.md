# Step 3: 딥러닝 입문

> **학습 목표**
> 1. 텐서(Tensor)가 무엇인지, NumPy ndarray와 어떻게 다른지 이해한다
> 2. `nn.Module`로 신경망 구조를 정의하고, 학습 루프를 직접 구현한다
> 3. `Dataset`과 `DataLoader`로 미니배치 학습을 구성한다
> 4. 모델을 저장하고 로드해 추론에 재사용한다

---

## 딥러닝 vs 머신러닝

```
머신러닝                              딥러닝
─────────────────────────────────     ─────────────────────────────────
특성 엔지니어링 → 모델               원본 데이터 → 신경망 (자동 특성 추출)

장점: 데이터 적어도 동작              장점: 복잡한 패턴 학습 가능
      해석 용이                              이미지/텍스트/시계열에 강함
      학습 빠름                       단점: 데이터·연산 많이 필요
단점: 복잡한 패턴 학습 한계                 해석 어려움 (블랙박스)
```

---

## 환경 설정

```bash
source ~/mlops-venv/bin/activate
pip install torch torchvision matplotlib numpy pandas scikit-learn
```

```python
import torch
print(f"PyTorch 버전: {torch.__version__}")
print(f"GPU 사용 가능: {torch.cuda.is_available()}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"사용 디바이스: {device}")
```

---

## 1. Tensor 기초

PyTorch의 핵심 자료구조입니다. NumPy ndarray와 거의 같지만 **GPU 연산**과 **자동 미분**을 지원합니다.

`03_deep_learning/src/tensor_basics.py`
```python
import torch
import numpy as np

# ── 1. Tensor 생성 ────────────────────────────────────────────
a = torch.tensor([1.0, 2.0, 3.0])          # 1D
b = torch.tensor([[1, 2, 3], [4, 5, 6]])   # 2D
c = torch.zeros(3, 4)
d = torch.ones(2, 3)
e = torch.randn(3, 3)                       # 표준정규분포

print(f"shape: {b.shape}")    # torch.Size([2, 3])
print(f"dtype: {b.dtype}")    # torch.int64
print(f"device: {a.device}")  # cpu

# ── 2. NumPy 상호 변환 ────────────────────────────────────────
arr = np.array([1.0, 2.0, 3.0])
t   = torch.from_numpy(arr)    # NumPy → Tensor (메모리 공유)
arr2 = t.numpy()               # Tensor → NumPy

# ── 3. 기본 연산 ──────────────────────────────────────────────
x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([4.0, 5.0, 6.0])

print(x + y)        # [5, 7, 9]
print(x * y)        # [4, 10, 18]  (원소별 곱)
print(x @ y)        # 32.0  (내적)
print(x.sum())
print(x.mean())

# ── 4. 자동 미분 (Autograd) — 딥러닝의 핵심 ──────────────────
# requires_grad=True: 이 텐서에 대한 기울기를 추적
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

# 순전파: y = w*x + b
x_data = torch.tensor(3.0)
y_pred = w * x_data + b   # y = 2*3 + 1 = 7
y_true = torch.tensor(7.5)

# 손실 계산 (MSE)
loss = (y_pred - y_true) ** 2  # (7 - 7.5)^2 = 0.25

# 역전파: 각 파라미터에 대한 기울기 자동 계산
loss.backward()

print(f"\n손실: {loss.item():.4f}")
print(f"∂loss/∂w = {w.grad.item():.4f}")  # 기울기
print(f"∂loss/∂b = {b.grad.item():.4f}")

# 이 기울기를 이용해 파라미터를 업데이트하는 것이 경사하강법
```

---

## 2. 신경망 구조 (nn.Module)

### 신경망이란

여러 층의 선형 변환과 비선형 활성화 함수를 쌓은 구조입니다.

```
입력층       은닉층1      은닉층2      출력층
[x1]                                  [y1]
[x2]  → [64노드] → [32노드] →         [y2]
[x3]      ReLU       ReLU             [y3]  → Softmax → 클래스 확률
[x4]
[x5]
```

`03_deep_learning/src/neural_network.py`
```python
import torch
import torch.nn as nn
import torch.optim as optim

# ── 1. 모델 정의 ──────────────────────────────────────────────
class MLP(nn.Module):
    """Multi-Layer Perceptron (다층 퍼셉트론)"""
    def __init__(self, input_dim: int, hidden_dims: list, output_dim: int,
                 dropout_rate: float = 0.2):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(prev_dim, h),
                nn.BatchNorm1d(h),       # 배치 정규화: 학습 안정화
                nn.ReLU(),               # 비선형 활성화
                nn.Dropout(dropout_rate) # 드롭아웃: 과적합 방지
            ]
            prev_dim = h
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


# ── 2. 모델 구조 확인 ─────────────────────────────────────────
model = MLP(input_dim=5, hidden_dims=[64, 32], output_dim=3)
print(model)

# 파라미터 수 계산
total_params = sum(p.numel() for p in model.parameters())
trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n전체 파라미터:    {total_params:,}")
print(f"학습 가능 파라미터: {trainable:,}")

# ── 3. 순전파 테스트 ──────────────────────────────────────────
x_dummy = torch.randn(8, 5)   # 배치크기=8, 특성=5
out = model(x_dummy)
print(f"\n입력 shape:  {x_dummy.shape}")  # (8, 5)
print(f"출력 shape:  {out.shape}")        # (8, 3)
```

---

## 3. Dataset & DataLoader

대용량 데이터를 미니배치로 나눠 학습합니다.

`03_deep_learning/src/dataset.py`
```python
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

class ExperimentDataset(Dataset):
    """
    커스텀 Dataset 클래스
    - __len__: 전체 샘플 수 반환
    - __getitem__: 인덱스로 샘플 1개 반환
    """
    def __init__(self, X: np.ndarray, y: np.ndarray):
        # float32: PyTorch 기본 부동소수점 타입
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)   # 분류: long(정수형)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def make_loaders(batch_size: int = 32):
    np.random.seed(42)
    n = 1000
    X = np.random.randn(n, 5).astype(np.float32)
    y_cont = 0.9 - 0.3 * X[:, 0] + 0.1 * X[:, 1] + np.random.normal(0, 0.05, n)
    y = (y_cont > 0.85).astype(int) * 2 + (y_cont > 0.75).astype(int)
    y = y.clip(0, 2)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    split = int(0.8 * n)
    train_ds = ExperimentDataset(X[:split], y[:split])
    val_ds   = ExperimentDataset(X[split:], y[split:])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)

    print(f"학습 배치 수: {len(train_loader)}  (배치크기={batch_size})")
    print(f"검증 배치 수: {len(val_loader)}")
    return train_loader, val_loader, scaler

if __name__ == "__main__":
    train_loader, val_loader, _ = make_loaders(batch_size=32)
    X_batch, y_batch = next(iter(train_loader))
    print(f"\n배치 X shape: {X_batch.shape}")
    print(f"배치 y shape: {y_batch.shape}")
    print(f"레이블 예시:  {y_batch[:8].tolist()}")
```

---

## 4. 학습 루프

딥러닝의 핵심입니다. 매 에포크마다 이 5단계를 반복합니다.

```
에포크 반복
    │
    ▼
①  배치 데이터 로드
    │
    ▼
②  순전파 (forward): 예측값 계산
    │  y_pred = model(X)
    ▼
③  손실 계산: loss = criterion(y_pred, y_true)
    │
    ▼
④  역전파 (backward): 기울기 계산
    │  optimizer.zero_grad()
    │  loss.backward()
    ▼
⑤  파라미터 업데이트
       optimizer.step()
```

`03_deep_learning/src/train.py`
```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from neural_network import MLP
from dataset import make_loaders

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
```

---

## 5. 모델 저장 및 추론

`03_deep_learning/src/inference.py`
```python
import torch
import numpy as np
from neural_network import MLP
from dataset import make_loaders

def load_model(path: str, input_dim: int, hidden_dims: list, output_dim: int):
    model = MLP(input_dim, hidden_dims, output_dim)
    # state_dict: 모델의 가중치만 저장한 딕셔너리
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()   # 추론 모드
    return model


def predict(model, X: np.ndarray) -> list:
    """
    NumPy 배열 → 예측 클래스 레이블
    """
    with torch.no_grad():
        X_tensor = torch.tensor(X, dtype=torch.float32)
        logits = model(X_tensor)
        probs  = torch.softmax(logits, dim=1)   # 클래스별 확률
        preds  = probs.argmax(dim=1)            # 최고 확률 클래스
    return preds.tolist(), probs.tolist()


if __name__ == "__main__":
    model = load_model("03_deep_learning/src/best_model.pt",
                       input_dim=5, hidden_dims=[64, 32], output_dim=3)
    print("모델 로드 완료")

    # 테스트 데이터로 추론
    _, val_loader, scaler = make_loaders(batch_size=32)
    X_batch, y_true = next(iter(val_loader))
    X_np = X_batch.numpy()

    preds, probs = predict(model, X_np)

    print("\n=== 추론 결과 (처음 10건) ===")
    print(f"{'실제':>6} {'예측':>6} {'확률(C/B/A)':>30}")
    labels = ["C", "B", "A"]
    for i in range(10):
        p = [f"{v:.3f}" for v in probs[i]]
        correct = "✓" if preds[i] == y_true[i].item() else "✗"
        print(f"  {labels[y_true[i].item()]:>4} {labels[preds[i]]:>4} {correct}  [{', '.join(p)}]")

    acc = sum(p == y.item() for p, y in zip(preds, y_true)) / len(preds)
    print(f"\n배치 정확도: {acc:.4f}")
```

---

## 6. 과적합과 정규화

```
학습 손실  ↓
검증 손실  ↓ → 정상 학습
         ↓(학습) ↑(검증) → 과적합 (Overfitting) 발생

과적합 대처:
  ① Dropout    — 학습 중 랜덤하게 뉴런을 끔 (MLP에 이미 포함됨)
  ② Weight Decay (L2) — optimizer에 weight_decay=1e-4 설정
  ③ 데이터 증강 — 학습 데이터를 인위적으로 늘림
  ④ 조기 종료   — 검증 손실이 n 에포크 연속 증가 시 중단
  ⑤ 배치 정규화 — BatchNorm1d (MLP에 이미 포함됨)
```

---

## 실습 과제

### 기초
- [ ] `python 03_deep_learning/src/tensor_basics.py` — 자동 미분(backward) 후 기울기 값 확인
- [ ] `python 03_deep_learning/src/dataset.py` — 배치 shape 확인
- [ ] `python 03_deep_learning/src/train.py` — 30 에포크 학습 후 `training_curves.png` 확인

### 중급
- [ ] `python 03_deep_learning/src/inference.py` — 학습된 모델로 추론, 정확도 확인
- [ ] `MLP` 구조 변경: `hidden_dims=[128, 64, 32]` 로 층 추가 후 성능 비교
- [ ] `learning_rate`를 0.01, 0.001, 0.0001로 바꾸며 학습 곡선 비교

### 심화
- [ ] 조기 종료(Early Stopping) 구현: 검증 손실이 5 에포크 연속 증가하면 중단
- [ ] 학습률 스케줄러를 `CosineAnnealingLR`로 변경하고 효과 비교
- [ ] 학습 완료 후 최고 모델의 accuracy/loss를 인프라 PostgreSQL에 자동 저장

---

## 참고 자료
- [PyTorch 공식 튜토리얼](https://pytorch.org/tutorials/)
- [nn.Module 문서](https://pytorch.org/docs/stable/nn.html)
- [Autograd 설명](https://pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html)
