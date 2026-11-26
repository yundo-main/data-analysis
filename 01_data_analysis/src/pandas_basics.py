import pandas as pd
import numpy as np

# ── 1. 샘플 데이터셋 생성 (MLOps 도메인) ─────────────────────
np.random.seed(42)
n = 200

df = pd.DataFrame({
    "model_name":  np.random.choice(["bert", "gpt2", "roberta", "t5"], n),
    "framework":   np.random.choice(["pytorch", "tensorflow", "jax"], n),
    "accuracy":    np.random.uniform(0.70, 0.99, n).round(4),
    "loss":        np.random.uniform(0.05, 0.40, n).round(4),
    "train_time":  np.random.exponential(scale=30, size=n).round(1),  # 분
    "gpu_memory":  np.random.randint(4, 32, n),   # GB
    "batch_size":  np.random.choice([16, 32, 64, 128], n),
    "learning_rate": np.random.choice([0.1, 0.01, 0.001, 0.0001], n),
})

# 결측값 인위적으로 추가 (실제 데이터는 결측값이 흔함)
df.loc[np.random.choice(n, 15, replace=False), "gpu_memory"] = np.nan
df.loc[np.random.choice(n, 8,  replace=False), "train_time"] = np.nan

# ── 2. 기본 탐색 ──────────────────────────────────────────────
print("=== 데이터 크기 ===")
print(f"행: {df.shape[0]}, 열: {df.shape[1]}")

print("\n=== 처음 5행 ===")
print(df.head())

print("\n=== 데이터 타입 및 결측값 ===")
print(df.info())

print("\n=== 수치형 통계 ===")
print(df.describe().round(3))

print("\n=== 결측값 현황 ===")
missing = df.isnull().sum()
print(missing[missing > 0])

# ── 3. 데이터 선택 및 필터링 ──────────────────────────────────
# 열 선택
print(df["accuracy"].head())          # Series
print(df[["model_name", "accuracy"]].head())  # DataFrame

# 조건 필터
high_acc = df[df["accuracy"] > 0.95]
print(f"\n정확도 > 0.95: {len(high_acc)}건")

# 복합 조건 (& = AND, | = OR)
bert_high = df[(df["model_name"] == "bert") & (df["accuracy"] > 0.90)]
print(f"bert & accuracy>0.90: {len(bert_high)}건")

# ── 4. 그룹별 집계 ────────────────────────────────────────────
print("\n=== 모델별 평균 정확도 ===")
print(df.groupby("model_name")["accuracy"].mean().round(4).sort_values(ascending=False))

print("\n=== 프레임워크별 통계 ===")
print(df.groupby("framework").agg({
    "accuracy":   ["mean", "max"],
    "train_time": "mean",
    "gpu_memory": "mean"
}).round(3))

# ── 5. 결측값 처리 ────────────────────────────────────────────
print(f"\n처리 전 결측값: {df.isnull().sum().sum()}")

# 전략 1: 중앙값으로 채우기 (수치형에 안전)
df["gpu_memory"].fillna(df["gpu_memory"].median(), inplace=True)
# 전략 2: 평균으로 채우기
df["train_time"].fillna(df["train_time"].mean(), inplace=True)
# 전략 3: 삭제 (결측 비율이 낮을 때)
# df.dropna(inplace=True)

print(f"처리 후 결측값: {df.isnull().sum().sum()}")

# ── 6. 파생 변수 생성 ─────────────────────────────────────────
# 효율 지표: 정확도 / 학습 시간 (높을수록 빠르게 좋은 성능)
df["efficiency"] = (df["accuracy"] / df["train_time"]).round(4)

# 정확도 등급
df["grade"] = pd.cut(
    df["accuracy"],
    bins=[0, 0.80, 0.90, 0.95, 1.0],
    labels=["D", "C", "B", "A"]
)

print("\n=== 등급 분포 ===")
print(df["grade"].value_counts())

# ── 7. 정렬 및 저장 ───────────────────────────────────────────
best_models = df.sort_values("accuracy", ascending=False).head(10)
print("\n=== Top 10 모델 ===")
print(best_models[["model_name", "framework", "accuracy", "loss", "grade"]])

import os
os.makedirs("01_data_analysis/src", exist_ok=True)
df.to_csv("01_data_analysis/src/experiments_clean.csv", index=False)
print("\n데이터 저장: experiments_clean.csv")
