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
