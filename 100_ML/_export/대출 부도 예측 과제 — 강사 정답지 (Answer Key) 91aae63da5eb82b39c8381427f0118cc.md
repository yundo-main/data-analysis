# 대출 부도 예측 과제 — 강사 정답지 (Answer Key)

> **데이터** `loan_default_raw.csv` (학생 배포용, 의도적으로 '더러운' 원자료)
**⚠️ 강사 전용.** 심어둔 함정·정답·기대 결과 포함. 학생에게 주지 마세요.
**비고** 모든 수치 Python 검증. (churn 과제와 **같은 유형의 함정**을 심어, 같은 가이드라인이 그대로 적용됩니다.)
> 

---

## 0. 개요

- 4,540행 × 23열 (중복 40 포함) · **부도율 12%** (불균형)
- 정제 후: 다수결 기준선 0.88 < 로지스틱 AUC 0.915 < 앙상블(GB) 0.930 → 베이스라인>다수결, 앙상블>로지 성립.

## 1. 정제(2교시)에서 잡을 문제

| 변수 | 문제 | 탐지 | 처리 |
| --- | --- | --- | --- |
| `annual_income` | **문자열**(콤마·공백·빈칸) | dtype=object | 콤마·공백 제거 → to_numeric |
| `annual_income` | 이상치 소득 **0** | describe min=0 | 0→NaN→대치 |
| `age` | 이상치 999·-1·180 | 범위밖 8건 | NaN→중앙값 |
| `dti` | 이상치 **999%** | max=999 | >100→NaN |
| 결측 | income 8%·emp_len 10%·dti 5%·home 3% | isna() | 수치=중앙값, 범주=최빈값 |
| 중복행 | 40건 | duplicated()=40 | drop_duplicates() |
| `apply_date` | 문자열 날짜 | — | (선택)파생 후 제거 |

## 2. 제거 변수 — 데이터 증명 (3교시)

| 변수 | 판단 | 근거(검증값) |
| --- | --- | --- |
| `loan_id` | 제거 | 고유율 **0.991**(ID성) |
| `application_id` | 제거 | 고유·무의미 코드 |
| `currency` | 제거 | 고유값 **1개**(상수) |
| `paperless` | 제거 | 최빈 **96.7%**(저분산) |
| `last_contact_score` | 제거 | 결측 **60%**(고결측) |
| `loan_amount_usd` | 제거 | loan_amount와 상관 **1.0**(단위환산 복제) |
| **`collection_status`** | **제거(누수)** | 결측 3,995 = 정상 3,995. **'기록 여부'만으로 정확도 1.0** |
| `apply_date` | 변환→제거 | 날짜 |

> 🔴 **누수 핵심 — `collection_status`:** 추심은 **부도가 난 뒤** 발생 → 심사 시점엔 없음. 넣으면 정확도 100%. "정확도 100%면 누수 의심"의 사례.
> 

## 3. 변환·유지 (3교시)

- **변환:** annual_income·loan_amount(우편향→로그), interest_rate·dti(스케일), 범주형(원-핫)
- **강한 신호(유지):** grade(★★★), dti, interest_rate, loan_term, employment_length, delinq_2yr
- **주의:** loan_amount ~ total_due(상관 높음), income 관련 변수들 간 관계 → 다중공선성 인지
- **약한 신호(재확인):** age·region·purpose·num_credit_lines 등

## 4. EDA 핵심 발견 (검증됨)

| 항목 | 값 |
| --- | --- |
| grade별 부도율 | A 0.009 / B 0.027 / C 0.055 / D **0.324** / E **0.407** (★최강 신호) |
| DTI 4분위 | 0.023 → 0.035 → 0.169 → **0.256** |
| loan_term별 | 12개월 0.107 / 36 0.109 / 60 **0.146** |
| **상호작용** | 저신용(D·E) & 고DTI = **0.630**! (단독보다 폭발 → 앙상블 유리) |

## 5. 정제 후 기대 모델 성능 (검증됨, test 20%)

| 모델 | 정확도 | AUC | 재현율 | CV AUC |
| --- | --- | --- | --- | --- |
| 다수결 기준선 | 0.88 | — | — | — |
| 로지스틱(balanced) | 0.833 | 0.915 | 0.898 | 0.897 |
| 랜덤포레스트 | 0.920 | 0.907 | 0.491 | 0.895 |
| 그래디언트부스팅 | 0.924 | **0.930** | 0.583 | **0.899** |
- 베이스라인이 기준선(0.88) 초과, 앙상블 AUC(0.930)가 로지스틱(0.915) 상회 → 정상.
- balanced 로지스틱은 재현율 0.898로 높지만 앙상블은 기본 임계값 재현율 낮음 → 임계값 조정 필요(정상).

## 6. 변수 사전 정답본 (요약)

| 변수 | 처리 | 변수 | 처리 |
| --- | --- | --- | --- |
| loan_id | 제거(ID) | interest_rate | 유지 |
| application_id | 제거(ID) | dti | 유지(이상치처리) |
| currency | 제거(상수) | num_credit_lines | 유지 |
| apply_date | 변환→제거 | delinq_2yr | 유지 |
| region | 유지+인코딩 | total_due | 유지(주의: loan_amount 상관) |
| age | 유지(이상치처리) | paperless | 제거(저분산) |
| home_ownership | 유지+인코딩 | last_contact_score | 제거(고결측) |
| purpose | 유지+인코딩 | collection_status | **제거(누수)** |
| grade | 유지+인코딩(★강신호) | loan_amount_usd | 제거(중복 상관1.0) |
| annual_income | 형변환+로그 | annual_income(재) | 형변환 필수 |
| employment_length | 유지 | **default** | 타깃 |
| loan_amount | 유지+로그 |  |  |
| loan_term | 유지 |  |  |

---

*※ 검증 요약 — 4,540행·부도율 0.12. 누수 collection_status(결측 3,995=정상, '기록여부'만으로 정확도 1.0). 제거근거: loan_id 고유율 0.991·currency 1·paperless 96.7%·last_contact 60%·loan_amount_usd 상관 1.0. 정제후: 다수결 0.88 < 로지 AUC 0.915 < GB 0.930. grade A0.009→E0.407, 저신용&고DTI 0.630. 모두 Python 검증.*