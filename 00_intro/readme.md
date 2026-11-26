# Step 0: 사전 준비 가이드 (Pre-requisites)

본 문서는 **Data Science & Machine Learning** 과정의 본격적인 코딩 실습에 들어가기 전에, 반드시 알고 있어야 할 **선수 지식(Pre-requisites), 프로그래밍 환경 세팅, 그리고 핵심 이론 기초**를 다루는 가이드라인입니다.

---

## 전체 로드맵 상의 진입 단계
본 프로젝트는 **ML의 기본을 이해해야 MLOps 인프라를 구축하고 운영할 수 있다**는 철학을 따릅니다. 따라서 본 실습 이전에 이 사전 가이드를 완료하는 것이 첫 단추입니다.

```text
[사전 가이드: 본 문서] ──→ Step 1 ──→ Step 2 ──→ Step 3 ──→ Step 4 (인프라 브릿지)
  (수학/SQL/Git/환경셋업)    (EDA 분석)    (ML 기초)     (DL 입문)     (MLflow 실험관리)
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
# 1. 가상환경 생성 (인프라 환경과 동일하게 분리)
python -m venv ~/mlops-venv

# 2. 가상환경 활성화 (Windows Command Prompt / WSL Bash)
# - WSL/Linux:
source ~/mlops-venv/bin/activate
# - Windows PowerShell:
# . ~/mlops-venv/Scripts/Activate.ps1

# 3. 필수 패키지 설치
pip install --upgrade pip
pip install numpy pandas matplotlib seaborn scikit-learn torch mlflow
```

### ② Git & Bash 기초
* **Bash 쉘 명령어:** `cd`, `ls`, `mkdir`, `pwd` 등 기본 디렉터리 제어 명령어 숙지.
* **Git:** 소스코드 형상 관리를 위한 `git init`, `git add`, `git commit` 개념 정리.

### ③ 데이터베이스 기초 (SQL)
Step 4의 PostgreSQL 연동을 위해 필요한 기본 쿼리 문법입니다.
* **기본 쿼리:** `SELECT`, `INSERT`, `UPDATE`, `DELETE` 문의 구조.
* **데이터 타입:** 정형 테이블에서 사용하는 수치형(INT, FLOAT), 문자형(VARCHAR), 날짜형(TIMESTAMP) 개념.

---

## 3. 데이터 과학의 기본 개념적 흐름 (Data Flow)
데이터 과학 프로젝트가 진행되는 일련의 추상적 단계를 이해하고 Step 1에 임합니다.

```text
Raw Data (원본 데이터 수집)
   │
   ▼
ETL & Cleaning (결측치 채우기, 이상치 제거) ──→ Step 1의 주요 내용
   │
   ▼
Feature Engineering (모델 학습에 적합한 데이터 변환 및 파생변수 생성)
   │
   ▼
Model Training (머신러닝 및 딥러닝 알고리즘에 대입) ──→ Step 2, 3의 주요 내용
   │
   ▼
Evaluation (모델의 성능 지표 분석 및 검증)
   │
   ▼
Deployment & Ops (실시간 서빙 및 실험 결과 DB 연동) ──→ Step 4의 주요 내용
```

---

## 4. 진입을 위한 첫 번째 실습 액션플랜
사전 준비를 마치셨다면 바로 **[Step 1: 데이터 분석 기초](../01_data_analysis/readme.md)**를 열고 아래 항목부터 시작하세요!

1. 가상환경을 활성화하고 `01_data_analysis/readme.md` 상단에 명시된 환경 설정 명령어 실행.
2. `01_data_analysis/src` 디렉터리에 `numpy_basics.py`를 작성하며 다차원 행렬 구조를 로컬에서 직접 테스트.
3. 시각화 대시보드를 생성하여 로컬 데이터가 성공적으로 정제(Cleaning)되는 과정 관찰.
�� 동적으로 바인딩하여 생성하는 기술.
5. **GraphRAG:** 단순 텍스트 조각 검색을 넘어 Neo4j 등의 Graph DB로 개체-관계(Entity-Relation) 지식 그래프를 구성하여 깊이 있는 추론을 수행하는 차세대 RAG 아키텍처.
6. **AI Agent (Multi-Agent Orchestration):** LLM이 스스로 판단하여 도구(Tool)를 사용하고, 여러 에이전트가 역할을 나누어 협업하여 복잡한 태스크를 자율 수행하는 최종 애플리케이션 형태.

---

## 4. 클라우드 Native MLOps & LLMOps 인프라
구현된 모델을 실제 24시간 중단 없이 대규모 사용자에게 안정적으로 서빙하기 위한 플랫폼 엔지니어링 영역입니다.

```text
Docker (컨테이너화)
      ↓
Kubernetes (오케스트레이션 / K8s 클러스터 운영)
      ↓
CI/CD & GitOps (GitHub Actions + ArgoCD 자동 배포)
      ↓
MLflow Model Registry & Model Serving (FastAPI 비동기 API 서빙)
      ↓
AI Observability & Monitoring (Grafana + Prometheus 로그 모니터링)
```

* **GPU Orchestration:** 여러 컨테이너가 물리 GPU 장비를 효율적으로 공유하고 스케줄링(K8s GPU 셰어링 등)하는 기술.
* **LLMOps Observability:** LLM 호출 비용(Token 수), 지연 시간(Latency), 사용자 프롬프트 이상 탐지(AI Guardrail) 및 출력 검증.

---

## 5. 과정 완수 후 도전하는 실전 심화 프로젝트

Step 1~4를 완료한 지식을 무기로 삼아 진행하는 엔터프라이즈급 아키텍처 기반 실전 프로젝트 제안입니다.

* **RAG 기반 엔터프라이즈 지식 검색 플랫폼**
  - PDF, 노션 등 다양한 문서를 임베딩하여 Vector DB에 저장하고, Neo4j Graph DB와 하이브리드로 엮어 복잡한 내부 문서를 지능적으로 답변하는 고도화 엔진.
* **Kubernetes 모니터링 및 자율 조치 AI 에이전트**
  - Kubernetes 클러스터의 메트릭과 로그를 수집하여 이상 상태를 실시간 탐지하고, CrewAI/LangGraph 멀티 에이전트가 스스로 원인을 파악한 뒤 인프라 복구 명령어를 자동으로 제안하는 AIOps 플랫폼.
* **실시간 로그 이상 탐지 파이프라인 (MLOps 인프라 연계)**
  - 대량의 서버 로그를 Apache Kafka로 수집하고 Spark 분산 처리 엔진으로 ETL 한 뒤, 실시간으로 이상치를 탐지해 Slack/이메일 알람을 송출하는 MLOps 인프라 프로젝트.

---

## 6. 사용자에게 추천되는 커리어 지향점

```text
Data Engineering (데이터 수집/처리 파이프라인)
         +
MLOps (모델 학습/실험/배포 플랫폼)
         +
LLMOps (LLM 서빙, RAG, Agent 모니터링 인프라)
```

이 과정의 ML/DL 지식을 바탕으로 단순 모델러가 아닌, **AI 시스템 전반의 인프라와 데이터 파이프라인을 자동화하고 관리하는 '플랫폼 엔지니어'** 혹은 **'MLOps/LLMOps 엔지니어'**로서의 성장은 매우 강력한 희소성과 기술적 우위를 가져다 줍니다.

* **최우선 실무 역량:** 최신 모델의 미세조정(Fine-Tuning)보다도, **"데이터의 수집-전처리-학습-평가-배포"** 전 과정을 유기적으로 엮고 모니터링하는 **파이프라인 자동화 설계 및 재현성 확보**에 집중하십시오.

