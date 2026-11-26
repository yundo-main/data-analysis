import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 한글 폰트 설정 (WSL/Ubuntu)
plt.rcParams["axes.unicode_minus"] = False

import os
if not os.path.exists("01_data_analysis/src/experiments_clean.csv"):
    print("experiments_clean.csv not found, creating a dummy one or you need to run pandas_basics.py first.")
    
df = pd.read_csv("01_data_analysis/src/experiments_clean.csv")

fig = plt.figure(figsize=(16, 12))
fig.suptitle("MLOps 실험 데이터 EDA", fontsize=16, fontweight="bold")

# ── 1. 정확도 분포 (히스토그램 + KDE) ────────────────────────
ax1 = fig.add_subplot(3, 3, 1)
ax1.hist(df["accuracy"], bins=30, edgecolor="black", alpha=0.7, color="steelblue")
ax1.set_title("정확도 분포")
ax1.set_xlabel("Accuracy")
ax1.set_ylabel("빈도")
ax1.axvline(df["accuracy"].mean(), color="red", linestyle="--", label=f"평균 {df['accuracy'].mean():.3f}")
ax1.legend()

# ── 2. 박스플롯 — 이상치 확인 ────────────────────────────────
ax2 = fig.add_subplot(3, 3, 2)
df.boxplot(column="train_time", ax=ax2)
ax2.set_title("학습 시간 박스플롯 (이상치 확인)")
ax2.set_ylabel("분")

# ── 3. 모델별 정확도 비교 ────────────────────────────────────
ax3 = fig.add_subplot(3, 3, 3)
model_acc = df.groupby("model_name")["accuracy"].mean().sort_values(ascending=False)
ax3.bar(model_acc.index, model_acc.values, color=["#2196F3", "#4CAF50", "#FF9800", "#E91E63"])
ax3.set_title("모델별 평균 정확도")
ax3.set_ylabel("Accuracy")
ax3.set_ylim(0.8, 1.0)
for i, v in enumerate(model_acc.values):
    ax3.text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=9)

# ── 4. 정확도 vs 손실 산점도 ─────────────────────────────────
ax4 = fig.add_subplot(3, 3, 4)
colors = {"pytorch": "#EE4C2C", "tensorflow": "#FF6F00", "jax": "#A142F4"}
for fw, group in df.groupby("framework"):
    ax4.scatter(group["accuracy"], group["loss"],
                label=fw, alpha=0.5, s=20, color=colors[fw])
ax4.set_title("정확도 vs 손실")
ax4.set_xlabel("Accuracy")
ax4.set_ylabel("Loss")
ax4.legend()

# ── 5. 히트맵 — 수치형 변수 상관관계 ─────────────────────────
ax5 = fig.add_subplot(3, 3, 5)
num_cols = ["accuracy", "loss", "train_time", "gpu_memory", "batch_size"]
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, ax=ax5, square=True)
ax5.set_title("상관관계 히트맵")

# ── 6. 바이올린 플롯 — 프레임워크별 정확도 분포 ──────────────
ax6 = fig.add_subplot(3, 3, 6)
sns.violinplot(data=df, x="framework", y="accuracy", ax=ax6,
               palette="Set2", inner="box")
ax6.set_title("프레임워크별 정확도 분포")
ax6.set_ylabel("Accuracy")

# ── 7. 등급 파이차트 ──────────────────────────────────────────
ax7 = fig.add_subplot(3, 3, 7)
grade_counts = df["grade"].value_counts()
ax7.pie(grade_counts, labels=grade_counts.index,
        autopct="%1.1f%%", startangle=90,
        colors=["#4CAF50", "#2196F3", "#FF9800", "#F44336"])
ax7.set_title("정확도 등급 분포")

# ── 8. GPU 메모리 vs 배치 크기 ────────────────────────────────
ax8 = fig.add_subplot(3, 3, 8)
sns.boxplot(data=df, x="batch_size", y="gpu_memory", ax=ax8, palette="Blues")
ax8.set_title("배치 크기별 GPU 메모리 사용량")
ax8.set_xlabel("Batch Size")
ax8.set_ylabel("GPU Memory (GB)")

# ── 9. 학습 시간 분포 (로그 스케일) ──────────────────────────
ax9 = fig.add_subplot(3, 3, 9)
ax9.hist(df["train_time"], bins=30, edgecolor="black", alpha=0.7, color="purple")
ax9.set_title("학습 시간 분포")
ax9.set_xlabel("분")
ax9.set_ylabel("빈도")

plt.tight_layout()
plt.savefig("01_data_analysis/src/eda_dashboard.png", dpi=150, bbox_inches="tight")
print("시각화 저장: 01_data_analysis/src/eda_dashboard.png")
plt.show()
