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
