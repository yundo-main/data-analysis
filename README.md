# Data Science & Machine Learning

> **ML을 이해해야 MLOps를 운영할 수 있다**

---

## 개요

MLOps 인프라를 제대로 운영하려면 **무엇을 운영하는지** 알아야 합니다.  
이 과정은 데이터 분석부터 모델 학습, 실험 관리까지 ML 전 과정을 직접 실습하는 기초 과정입니다.  
이 과정을 마치면 MLOps 인프라의 저장소·파이프라인이 왜 그 구조로 설계되었는지 자연스럽게 이해됩니다.

---

## 전체 흐름

```
Step 1          Step 2          Step 3          Step 4          Step 5
데이터 분석  ──→   머신러닝 기초  ──→  딥러닝 입문  ──→  실험 관리   ──→  종합 실전 프로젝트
(EDA)              (sklearn)           (PyTorch)          (MLflow)           (시계열 예측)
   │                   │                   │                   │                   │
   ▼                   ▼                   ▼                   ▼                   ▼
pandas/numpy       모델 학습/평가      신경망 학습         실험 자동 추적      End-to-End ML
matplotlib         교차검증/튜닝       학습 루프           DB 연동             FastAPI 서빙
seaborn            Pipeline          모델 저장           인프라 브릿지           HF Hub 배포
```

---

## 단계별 구성

| 단계 | 주제 | 핵심 기술 | 결과물 |
|------|------|-----------|--------|
| [Step 0](./00_intro/readme.md) | 사전 준비 | 통계·선형대수 직관, venv, Git, SQL | 환경 구성 |
| [Step 1](./01_data_analysis/readme.md) | 데이터 분석 기초 | NumPy, Pandas, Matplotlib, Seaborn | EDA 리포트 |
| [Step 2](./02_stats_cleaning/readme.md) | 통계 기반의 데이터 정제 | Pandas, 기술통계, 시각화, 샘플링 | 정제된 데이터셋 |
| [Step 3](./03_hypothesis/readme.md) | 가설 역량 | p-value, 카이제곱, t-검정, A/B 테스트 | 검정 리포트 |
| [Step 4](./04_regression/readme.md) | 회귀 모델 구축 | 상관분석, 단순·다중 회귀, 진단·정규화 | 회귀모형 |
| [Step 5](./05_dashboard/readme.md) | 자료 시각화·대시보드 | 대시보드 설계, 차트, 지도 대시보드 | 대시보드 |
| [Step 2~5 (ML)](./100_ML/) | 머신러닝 기초~종합 프로젝트 | sklearn, PyTorch, MLflow, FastAPI | `100_ML/`로 분리 준비 중 |

---

## 기술 스택

```
데이터 분석  : NumPy, Pandas, Matplotlib, Seaborn
머신러닝     : Scikit-learn
딥러닝       : PyTorch
실험 관리    : MLflow
DB 연동      : SQLAlchemy → 인프라 PostgreSQL (Step 4)
API 서빙     : FastAPI, Uvicorn (Step 5)
```

---

## 이 과정 → 인프라 연결 구조

```
이 과정에서 만드는 것                인프라에서 운영하는 것
─────────────────────────────       ──────────────────────────────
모델 객체 (model.pt)           →    모델 파일 저장소 (S3/로컬)
실험 결과 (accuracy, loss)     →    PostgreSQL experiments 테이블
이벤트 로그 (학습 시작/완료)   →    MongoDB raw_events 컬렉션
MLflow run_id                  →    실험 추적 연동
```

---

## 환경 설정

```bash
# 가상환경 활성화 (인프라 환경과 동일)
source ~/mlops-venv/bin/activate

# 이 과정 전용 패키지 설치
pip install numpy pandas matplotlib seaborn \
            scikit-learn torch torchvision \
            mlflow jupyter ipykernel
```

---

## 체크리스트

- [ ] Step 1: pandas로 데이터 로드 → 결측값/이상치 처리 → 시각화 완성
- [ ] Step 2: sklearn Pipeline으로 분류·회귀·클러스터링 모델 학습 및 평가
- [ ] Step 3: PyTorch로 신경망 학습 루프 직접 구현 → 모델 저장/로드
- [ ] Step 4: MLflow로 실험 자동 추적 → 인프라 PostgreSQL에 결과 연동
- [ ] Step 5: 따릉이 데이터를 활용한 ML/DL 수요 예측 모델 파이프라인 완성 및 FastAPI 서빙
