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
