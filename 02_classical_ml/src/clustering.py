import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import os

# 한글 폰트 설정 (WSL/Ubuntu)
plt.rcParams["axes.unicode_minus"] = False

np.random.seed(42)
n = 300

df = pd.DataFrame({
    "accuracy":    np.random.uniform(0.70, 0.99, n),
    "loss":        np.random.uniform(0.05, 0.40, n),
    "train_time":  np.random.exponential(30, n),
    "gpu_memory":  np.random.randint(4, 32, n).astype(float),
})

X = StandardScaler().fit_transform(df)

# ── 1. 최적 K 결정 (Elbow Method) ────────────────────────────
inertias = []
sil_scores = []
K_range = range(2, 9)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X, km.labels_))

best_k = K_range[np.argmax(sil_scores)]
print(f"최적 K (실루엣 기준): {best_k}")

# ── 2. K-Means 클러스터링 ─────────────────────────────────────
km = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df["cluster_kmeans"] = km.fit_predict(X)

print("\n=== K-Means 클러스터별 평균 ===")
print(df.groupby("cluster_kmeans")[["accuracy", "loss", "train_time"]].mean().round(3))

# ── 3. 실루엣 점수 해석 ───────────────────────────────────────
# 실루엣 점수: -1 ~ 1 (1에 가까울수록 클러스터가 잘 분리됨)
final_sil = silhouette_score(X, df["cluster_kmeans"])
print(f"\n실루엣 점수: {final_sil:.4f}")
print("해석: 0.2↑=약한 구조, 0.5↑=중간, 0.7↑=강한 구조")

# ── 4. PCA로 2D 시각화 ────────────────────────────────────────
# PCA: 고차원 데이터를 주요 분산 방향으로 2D로 압축
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1],
                       c=df["cluster_kmeans"], cmap="tab10", alpha=0.6, s=20)
plt.colorbar(scatter)
plt.title(f"K-Means (K={best_k}) — PCA 2D")
plt.xlabel("PC1")
plt.ylabel("PC2")

# ── 5. DBSCAN (밀도 기반, 이상치 자동 탐지) ──────────────────
# eps: 이웃 반경, min_samples: 최소 이웃 수
# 이상치는 cluster = -1로 표시됨
dbscan = DBSCAN(eps=0.8, min_samples=5)
df["cluster_dbscan"] = dbscan.fit_predict(X)

n_clusters = len(set(df["cluster_dbscan"])) - (1 if -1 in df["cluster_dbscan"].values else 0)
n_outliers = (df["cluster_dbscan"] == -1).sum()
print(f"\nDBSCAN — 클러스터 수: {n_clusters}, 이상치: {n_outliers}건")

plt.subplot(1, 2, 2)
scatter2 = plt.scatter(X_2d[:, 0], X_2d[:, 1],
                        c=df["cluster_dbscan"], cmap="tab10", alpha=0.6, s=20)
plt.colorbar(scatter2)
plt.title(f"DBSCAN — {n_clusters}클러스터 + {n_outliers}이상치")
plt.xlabel("PC1")
plt.ylabel("PC2")

plt.tight_layout()
os.makedirs("02_classical_ml/src", exist_ok=True)
plt.savefig("02_classical_ml/src/clustering.png", dpi=150)
print("시각화 저장: 02_classical_ml/src/clustering.png")
