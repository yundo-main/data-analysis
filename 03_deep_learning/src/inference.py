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
