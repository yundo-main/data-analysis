# Step 0: 사전 준비 가이드 (Pre-requisites)

본 문서는 **데이터 분석** 과정의 본격적인 코딩 실습에 들어가기 전에, 반드시 알고 있어야 할 **선수 지식(Pre-requisites), 프로그래밍 환경 세팅, 그리고 핵심 이론 기초**를 다루는 가이드라인입니다.

---

## 전체 로드맵 상의 진입 단계
본 과정은 **통계적 사고와 시각화로 데이터를 읽고 말하는 것**을 목표로 합니다. 따라서 본 실습 이전에 이 사전 가이드를 완료하는 것이 첫 단추입니다.

```text
[사전 가이드: 본 문서] ──→ Step 1 ──→ Step 2 ──→ Step 3 ──→ Step 4 ──→ Step 5
  (수학/SQL/Git/환경셋업)   (EDA 분석)  (통계 정제)  (가설검정)  (회귀 모델)  (대시보드)
```

---

## 1. 필수 기초 수학 및 이론 (진입 장벽 낮추기)
이 과정의 구현 코드를 이해하기 위해 머릿속에 담고 있어야 하는 최소한의 직관적 지식 지도입니다.

### ① 기초 통계학
* **대표값:** 평균(Mean), 분산(Variance), 표준편차(Standard Deviation)의 정의와 데이터 분포의 퍼짐 정도를 나타내는 방식.
* **확률 분포:** 정규 분포(Normal Distribution)의 직관적 개념 및 데이터 전처리 시 왜 필요한지에 대한 기초.
* **회귀와 분류의 개념:** 연속된 수치 예측(회귀)과 범주형 정답 구분(분류)의 문제 정의 차이.


### ② 기초 선형대수
* **벡터와 행렬:** 데이터셋이 왜 행렬(DataFrame)로 표현되는지, 1D/2D 행렬 차원(Shape)의 의미 이해.
* **차원 축소의 직관:** 다차원 데이터를 왜 낮추어야 하는지(시각화 및 효율성 목적)에 대한 간단한 이해.

### ③ 기초 미적분
* **기울기(Gradient):** 함수의 특정 지점에서 변화율을 나타내는 기초 개념.
* **경사하강법(Gradient Descent):** 기울기가 낮은 곳(오차가 최소화되는 지점)으로 가중치를 조금씩 이동하여 모델을 최적화한다는 작동 원리의 직관적 이해.

---

## 2. 개발 환경 구축 및 기본 도구 (실습 필수 도구)
실습을 본격 시작하기 전에 로컬 PC 혹은 WSL 환경에 마련되어야 하는 기본 인프라 도구 세트입니다.

### ① 가상환경 (venv) 및 패키지 관리
Python 프로젝트는 전역 패키지 꼬임을 방지하기 위해 반드시 가상환경 안에서 실행해야 합니다.
```bash
# 1. 가상환경 생성
python -m venv ~/analysis-venv

# 2. 가상환경 활성화 (Windows Command Prompt / WSL Bash)
# - WSL/Linux:
source ~/analysis-venv/bin/activate
# - Windows PowerShell:
# . ~/analysis-venv/Scripts/Activate.ps1

# 3. 필수 패키지 설치
pip install --upgrade pip
pip install numpy pandas matplotlib seaborn scipy statsmodels scikit-learn
```

### ② Git & Bash 기초
* **Bash 쉘 명령어:** `cd`, `ls`, `mkdir`, `pwd` 등 기본 디렉터리 제어 명령어 숙지.
* **Git:** 소스코드 형상 관리를 위한 `git init`, `git add`, `git commit` 개념 정리.

### ③ 데이터베이스 기초 (SQL)
정형 데이터를 다루는 분석 실습에 필요한 기본 쿼리 문법입니다.
* **기본 쿼리:** `SELECT`, `INSERT`, `UPDATE`, `DELETE` 문의 구조.
* **데이터 타입:** 정형 테이블에서 사용하는 수치형(INT, FLOAT), 문자형(VARCHAR), 날짜형(TIMESTAMP) 개념.

---

## 3. 데이터 과학의 기본 개념적 흐름 (Data Flow)
데이터 과학 프로젝트가 진행되는 일련의 추상적 단계를 이해하고 Step 1에 임합니다.

```text
Raw Data (원본 데이터 수집)
   │
   ▼
ETL & Cleaning (결측치 채우기, 이상치 제거) ──→ Step 1·2의 주요 내용
   │
   ▼
Hypothesis Testing (통계적 근거로 주장 검증) ──→ Step 3의 주요 내용
   │
   ▼
Model Fitting (회귀 등 통계 모형 적합 및 해석) ──→ Step 4의 주요 내용
   │
   ▼
Evaluation & Diagnostics (모형 진단 및 성능 지표 분석) ──→ Step 3·4의 주요 내용
   │
   ▼
Visualization & Dashboard (분석 결과의 시각적 전달) ──→ Step 5의 주요 내용
```

---

## 4. 진입을 위한 첫 번째 실습 액션플랜
사전 준비를 마치셨다면 바로 **[Step 1: 데이터 분석 기초](../01_data_analysis/readme.md)**를 열고 아래 항목부터 시작하세요!

1. 가상환경을 활성화하고 `01_data_analysis/readme.md` 상단에 명시된 환경 설정 명령어 실행.
2. `01_data_analysis/src` 디렉터리에 `numpy_basics.py`를 작성하며 다차원 행렬 구조를 로컬에서 직접 테스트.
3. 시각화 대시보드를 생성하여 로컬 데이터가 성공적으로 정제(Cleaning)되는 과정 관찰.

