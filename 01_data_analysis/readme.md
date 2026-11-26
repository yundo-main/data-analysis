# Step 1: 데이터 분석 기초

> **학습 목표**
> 1. NumPy로 행렬 연산과 브로드캐스팅을 이해한다
> 2. Pandas로 실제 데이터를 로드하고, 결측값·이상치를 탐지·처리한다
> 3. Matplotlib/Seaborn으로 분포, 상관관계, 이상치를 시각화한다
> 4. EDA(탐색적 데이터 분석) 전체 워크플로우를 하나의 스크립트로 완성한다

---

## 환경 설정

```bash
source ~/mlops-venv/bin/activate
pip install numpy pandas matplotlib seaborn scikit-learn
```

---

## 1. NumPy — 수치 연산의 기반

### 왜 NumPy인가

Python 리스트로도 숫자를 다룰 수 있지만, ML에서는 수만 개의 숫자를 동시에 연산해야 합니다.

```
Python list 방식:           NumPy 방식:
for x in data:              result = data * 2      ← 한 줄, C 속도
    result.append(x * 2)
```

NumPy는 내부적으로 C로 구현된 배열(ndarray)을 사용해 Python 반복문보다 수십~수백 배 빠릅니다.

### 핵심 개념

`01_data_analysis/src/numpy_basics.py`
```python
import numpy as np

# ── 1. ndarray 생성 ───────────────────────────────────────────
a = np.array([1, 2, 3, 4, 5])          # 1D
b = np.array([[1, 2, 3], [4, 5, 6]])   # 2D (2행 3열)
c = np.zeros((3, 3))                   # 3×3 영행렬
d = np.ones((2, 4))                    # 2×4 1행렬
e = np.arange(0, 10, 2)               # [0, 2, 4, 6, 8]
f = np.linspace(0, 1, 5)              # [0.0, 0.25, 0.5, 0.75, 1.0]
g = np.random.seed(42); np.random.randn(3, 3)  # 정규분포 난수

print(f"shape: {b.shape}")   # (2, 3)
print(f"dtype: {b.dtype}")   # int64
print(f"ndim:  {b.ndim}")    # 2

# ── 2. 인덱싱과 슬라이싱 ──────────────────────────────────────
x = np.array([[10, 20, 30],
              [40, 50, 60],
              [70, 80, 90]])

print(x[1, 2])       # 60  (1행 2열)
print(x[:, 1])       # [20, 50, 80]  (모든 행의 1열)
print(x[0:2, 1:3])   # [[20, 30], [50, 60]]

# 불리언 인덱싱 (조건 필터)
print(x[x > 50])     # [60, 70, 80, 90]

# ── 3. 브로드캐스팅 ───────────────────────────────────────────
# 브로드캐스팅: 크기가 다른 배열 간 연산 시 작은 쪽을 자동 확장
m = np.array([[1, 2, 3],   # (3, 3)
              [4, 5, 6],
              [7, 8, 9]])
v = np.array([10, 20, 30]) # (3,) → (1, 3)로 확장 후 연산

print(m + v)
# [[11, 22, 33],
#  [14, 25, 36],
#  [17, 28, 39]]

# ── 4. 통계 함수 ──────────────────────────────────────────────
data = np.random.randn(1000)   # 정규분포 1000개

print(f"평균:   {data.mean():.4f}")
print(f"표준편차: {data.std():.4f}")
print(f"최솟값: {data.min():.4f}")
print(f"최댓값: {data.max():.4f}")
print(f"중앙값: {np.median(data):.4f}")
print(f"25/75 퍼센타일: {np.percentile(data, [25, 75])}")

# ── 5. 행렬 연산 (ML의 핵심) ──────────────────────────────────
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print(A @ B)          # 행렬 곱 (dot product)
print(A.T)            # 전치 행렬
print(np.linalg.inv(A))  # 역행렬

# 선형회귀의 정규방정식: θ = (X^T X)^{-1} X^T y
# 이 연산이 바로 numpy 행렬 곱으로 구현됨

if __name__ == "__main__":
    print("NumPy 기초 완료")
```

```bash
python 01_data_analysis/src/numpy_basics.py
```

---

## 2. Pandas — 표 형태 데이터 분석

### DataFrame 구조

```
   age  salary  department  resigned
0   28   50000          IT     False
1   35   75000          HR     False
2   45   90000          IT      True
3   29   48000    Finance     False
↑                                  ↑
index                           column
```

Pandas의 DataFrame은 Excel 시트와 비슷하지만, Python 코드로 복잡한 변환을 쉽게 할 수 있습니다.

### 데이터 로드 및 기본 탐색

`01_data_analysis/src/pandas_basics.py`
```python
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

df.to_csv("01_data_analysis/src/experiments_clean.csv", index=False)
print("\n데이터 저장: experiments_clean.csv")
```

---

## 3. Matplotlib / Seaborn — 데이터 시각화

### 언제 어떤 차트를 쓰나

```
데이터 유형                    추천 차트
─────────────────────────────  ──────────────────
수치형 분포 확인               히스토그램, KDE
이상치 확인                    박스플롯
두 수치형 관계                 산점도 (scatter)
범주별 수치 비교               막대차트, 바이올린 플롯
여러 변수 간 상관관계           히트맵
시계열 추이                    라인 차트
```

`01_data_analysis/src/visualization.py`
```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 한글 폰트 설정 (WSL/Ubuntu)
plt.rcParams["axes.unicode_minus"] = False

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
```

---

## 4. EDA 전체 워크플로우

실제 ML 프로젝트에서는 데이터를 받으면 모델 학습 전에 반드시 EDA를 수행합니다.

```
데이터 수신
    │
    ▼
① 크기/타입 확인    df.shape, df.info(), df.dtypes
    │
    ▼
② 기술 통계         df.describe()
    │
    ▼
③ 결측값 확인       df.isnull().sum()
    │
    ▼
④ 이상치 탐지       박스플롯, IQR 방법
    │
    ▼
⑤ 분포 확인         히스토그램, KDE
    │
    ▼
⑥ 상관관계 분석     히트맵, 산점도
    │
    ▼
⑦ 범주별 분석       groupby, 바이올린 플롯
    │
    ▼
⑧ 전처리 결정       결측값 채움/삭제, 이상치 처리, 정규화 방식 결정
    │
    ▼
Step 2 (모델 학습) 진입
```

> 코드를 읽기 전에 [EDA Pipeline 선행 지식 가이드](eda_pipeline_prereq.md)를 먼저 보면 좋습니다.

`01_data_analysis/src/eda_pipeline.py`
```python
import pandas as pd
import numpy as np
import json
from datetime import datetime

def run_eda(df: pd.DataFrame, target_col: str = None) -> dict:
    """
    EDA 전체 파이프라인 — 결과를 dict로 반환하여 JSON 저장 가능
    """
    report = {
        "generated_at": datetime.now().isoformat(),
        "shape": list(df.shape),
        "columns": list(df.columns),
    }

    # ① 결측값
    missing = df.isnull().sum()
    report["missing"] = {
        col: {"count": int(cnt), "ratio": round(cnt / len(df), 4)}
        for col, cnt in missing.items() if cnt > 0
    }

    # ② 수치형 통계
    num_df = df.select_dtypes(include=np.number)
    report["numeric_stats"] = {}
    for col in num_df.columns:
        q1, q3 = num_df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers = ((num_df[col] < q1 - 1.5 * iqr) |
                    (num_df[col] > q3 + 1.5 * iqr)).sum()
        report["numeric_stats"][col] = {
            "mean":     round(float(num_df[col].mean()), 4),
            "std":      round(float(num_df[col].std()),  4),
            "min":      round(float(num_df[col].min()),  4),
            "max":      round(float(num_df[col].max()),  4),
            "median":   round(float(num_df[col].median()), 4),
            "outliers": int(outliers),
        }

    # ③ 범주형 분포
    cat_df = df.select_dtypes(include="object")
    report["categorical_stats"] = {}
    for col in cat_df.columns:
        vc = cat_df[col].value_counts()
        report["categorical_stats"][col] = {
            "unique": int(cat_df[col].nunique()),
            "top3":   {k: int(v) for k, v in vc.head(3).items()},
        }

    # ④ 타깃 변수 분석 (지도학습용)
    if target_col and target_col in df.columns:
        report["target"] = {
            "column": target_col,
            "mean":   round(float(df[target_col].mean()), 4),
            "std":    round(float(df[target_col].std()),  4),
        }

    # 상관관계 (타깃 기준)
    if target_col:
        corr_with_target = num_df.corr()[target_col].drop(target_col)
        report["correlation_with_target"] = {
            col: round(float(val), 4)
            for col, val in corr_with_target.sort_values(key=abs, ascending=False).items()
        }

    return report


if __name__ == "__main__":
    df = pd.read_csv("01_data_analysis/src/experiments_clean.csv")
    report = run_eda(df, target_col="accuracy")

    # JSON 저장
    with open("01_data_analysis/src/eda_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("EDA 완료 — 01_data_analysis/src/eda_report.json 저장")

    # 주요 결과 출력
    print(f"\n데이터 크기: {report['shape']}")
    print(f"결측값 컬럼: {list(report['missing'].keys())}")
    print(f"\n정확도(accuracy) 통계:")
    for k, v in report['numeric_stats']['accuracy'].items():
        print(f"  {k}: {v}")
    print(f"\n정확도와 상관관계 Top3:")
    for col, val in list(report['correlation_with_target'].items())[:3]:
        print(f"  {col}: {val}")
```

---

## 실습 과제

### 기초
- [ ] `python 01_data_analysis/src/numpy_basics.py` 실행 — 브로드캐스팅, 인덱싱 결과 직접 확인
- [ ] `python 01_data_analysis/src/pandas_basics.py` 실행 — 결측값 처리 전후 건수 비교
- [ ] `python 01_data_analysis/src/visualization.py` 실행 — `eda_dashboard.png` 이미지 확인

### 중급
- [ ] `pandas_basics.py`에서 이상치 탐지: IQR 방법으로 `train_time` 이상치 행 제거
- [ ] `visualization.py`에서 chart 추가: 배치 크기(16/32/64/128)별 평균 학습 시간 막대차트
- [ ] `eda_pipeline.py` 실행 — `eda_report.json`을 열어 상관관계 Top 3 확인

### 심화
- [ ] `sklearn.datasets.load_breast_cancer()` 데이터를 DataFrame으로 변환 후 EDA 수행
- [ ] `run_eda()` 함수 확장: 수치형 변수 정규화 추천 (왜도 기준 log vs standard)
- [ ] 인프라 PostgreSQL에 EDA 결과를 저장하는 코드 작성 (Step 4 미리보기)

---

## 참고 자료
- [NumPy 공식 문서](https://numpy.org/doc/)
- [Pandas 공식 문서](https://pandas.pydata.org/docs/)
- [Seaborn 갤러리](https://seaborn.pydata.org/examples/)
- [Matplotlib 튜토리얼](https://matplotlib.org/stable/tutorials/)
