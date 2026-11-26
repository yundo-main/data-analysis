import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)
n = 500

# 실제 관계: accuracy = 0.9 - 0.5*loss + 0.01*log(batch) + noise
loss         = np.random.uniform(0.05, 0.40, n)
batch_size   = np.random.choice([16, 32, 64, 128], n).astype(float)
train_time   = np.random.exponential(30, n)
gpu_memory   = np.random.randint(4, 32, n).astype(float)
learning_rate = np.random.choice([0.1, 0.01, 0.001, 0.0001], n)

accuracy = (
    0.95
    - 0.6 * loss
    + 0.01 * np.log(batch_size)
    - 0.001 * learning_rate
    + np.random.normal(0, 0.02, n)   # 노이즈
).clip(0.5, 1.0)

df = pd.DataFrame({
    "loss": loss, "batch_size": batch_size, "train_time": train_time,
    "gpu_memory": gpu_memory, "learning_rate": learning_rate, "accuracy": accuracy
})

X = df.drop("accuracy", axis=1)
y = df["accuracy"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ── 모델 비교 ─────────────────────────────────────────────────
models = {
    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  LinearRegression())
    ]),
    "Ridge (L2 정규화)": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  Ridge(alpha=1.0))
    ]),
    "Lasso (L1 정규화, 특성 선택)": Pipeline([
        ("scaler", StandardScaler()),
        ("model",  Lasso(alpha=0.001))
    ]),
    "Random Forest": Pipeline([
        ("model", RandomForestRegressor(n_estimators=100, random_state=42))
    ]),
    "Gradient Boosting": Pipeline([
        ("model", GradientBoostingRegressor(n_estimators=100, random_state=42))
    ]),
}

print("=== 회귀 모델 비교 (CV RMSE) ===")
for name, pipe in models.items():
    mse_scores = cross_val_score(pipe, X_train, y_train,
                                  cv=5, scoring="neg_mean_squared_error")
    rmse = np.sqrt(-mse_scores).mean()
    print(f"  {name:35s}: RMSE = {rmse:.5f}")

# ── 최종 평가 ─────────────────────────────────────────────────
best = models["Gradient Boosting"]
best.fit(X_train, y_train)
y_pred = best.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)

print(f"\n=== Gradient Boosting 테스트 성능 ===")
print(f"  RMSE: {rmse:.5f}  (낮을수록 좋음)")
print(f"  MAE:  {mae:.5f}   (낮을수록 좋음)")
print(f"  R²:   {r2:.4f}   (1에 가까울수록 좋음)")

# ── 정규화 효과 설명 ──────────────────────────────────────────
lasso = models["Lasso (L1 정규화, 특성 선택)"]
lasso.fit(X_train, y_train)
coef = lasso.named_steps["model"].coef_
print("\n=== Lasso 계수 (0이면 해당 특성 제거됨) ===")
for feat, c in zip(X.columns, coef):
    print(f"  {feat:15s}: {c:+.5f}  {'← 제거됨' if abs(c) < 1e-6 else ''}")
