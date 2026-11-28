# Stage 7 · [같이 실습] 데이터셋 정제하기

> **과정** 데이터 사이언티스트 핵심 역량 — 실무 합성데이터로 배우는 통계·머신러닝 분석 실전
**단계 / Stage** Step 2 · Stage 7  ·  **소요** 60분  ·  **형태** 가이드 실습(강사 시연  학습자 따라하기·빈칸)
**준비물** Stage 1~6 노트북  ·  **입력** `ecommerce_customers.csv`  ·  **산출물** `ecommerce_customers_clean.csv`**비고** v2 실습 Stage — Stage 1~6에서 배운 정제 기법을 **모두 반영**해, 지저분한 원본을 **분석 가능한 깨끗한 데이터셋으로** 만드는 것이 오늘의 목표. **Stage 8 자율 실습**의 리허설.
> 

---

###  학습목표

이 Stage를 마치면 학습자는 다음을 할 수 있습니다.

1. 데이터의 **품질 문제를 진단**해 “수정 목록”을 만들 수 있다.
2. **이상치·결측·타입·파생**을 순서대로 처리해 데이터를 정제할 수 있다.
3. 처리 전후를 **검증**하고, 분석 가능한 **깨끗한 데이터셋 파일**을 산출할 수 있다.

**핵심 키워드** `품질 진단` · `이상치 정리` · `결측 처리` · `파생변수` · `정제 검증·저장`

---

###  Stage 흐름

| # | 단계 | 시간 | 산출 |
| --- | --- | --- | --- |
| 0 | 도입 — 오늘의 산출물 | 3분 | 목표: 깨끗한 CSV |
| 1 | **STEP 1. 진단** — 품질 리포트 만들기 | 10분 | 수정 목록 |
| 2 | **STEP 2. 이상치 정리** | 10분 | 오류 제거 |
| 3 | **STEP 3. 결측 처리** | 12분 | 결측 0(또는 지표화) |
| 4 | **STEP 4. 파생변수 + 타입 정리** | 10분 | 분석용 컬럼 |
| 5 | **STEP 5. 검증 + 저장** | 10분 | `..._clean.csv` |
| 6 | 정리 + Stage 8 예고 | 5분 | — |

>  **여는 말(멘트 예시):** “오늘의 목표는 딱 하나 — 지저분한 원본을 **바로 분석에 쓸 수 있는 깨끗한 데이터셋**으로 만드는 겁니다. Stage 1~6에서 배운 결측·이상치 처리를 **전부 동원**해서요. 끝나면 여러분 손으로 만든 `ecommerce_customers_clean.csv`가 남습니다. 다음 시간엔 이걸 **혼자서** 더 지저분한 데이터로 해봅니다.”
> 

>  **실습 규칙:** ‍ **함께** ·  **직접**(빈칸) ·  **체크포인트**.
> 

---

### 0. 도입 — 오늘의 산출물

**입력** `ecommerce_customers.csv` (문제 있는 원본)  **출력** `ecommerce_customers_clean.csv` (분석 가능)

정제 순서(중요):

```
진단  ① 이상치(오류) 정리  ② 결측 처리  ③ 파생·타입  검증  저장
```

```python
# ‍ 함께: 시작
import pandas as pd, numpy as np
from scipy.stats import skew
from sklearn.impute import KNNImputer
df = pd.read_csv("ecommerce_customers.csv")
```

---

### STEP 1. 진단 — 품질 리포트 만들기

 **미션:** 고칠 것이 무엇인지 **목록**을 만든다. 진단 없이는 정제도 없다.

```python
# ‍ 함께: 규모·중복·결측·이상 신호
print("규모:", df.shape)
print("중복 행:", df.duplicated().sum())
print("결측 행:", df.isna().any(axis=1).sum())
df.isna().sum()[df.isna().sum() > 0]                 # 컬럼별 결측
print("age min/max:", df["age"].min(), df["age"].max())
print("age 왜도:", round(skew(df["age"].dropna()), 2))
```

 **체크포인트 (검증됨)**

```
규모: (2000, 14) | 중복 행: 0 | 결측 행: 313
결측: age 60 · region 30 · avg_session_min 100 · satisfaction 147
age min/max: 3.0 / 199.0      불가능값(오류)
age 왜도: +1.86               오류가 통계를 왜곡
```

```python
#  직접: '수정 목록'을 주석으로 정리하세요
# TODO 1) age 이상치(3세·199세)  ______
# TODO 2) 결측 4개 컬럼  ______
# TODO 3) satisfaction 결측은 MNAR  ______
```

>  “진단 결과 = **수정 목록**입니다: ① 나이 오류, ② 결측 4개 컬럼(중 satisfaction은 MNAR), ③ 중복은 없음. 이제 하나씩 처리합니다.”
> 

---

### STEP 2. 이상치 정리

 **미션:** **오류는 제거**하되, **진짜 극단값(VIP)은 보존**한다.

```python
# ‍ 함께: 나이 오류만 도메인 규칙(15~100세)으로 NaN 처리
before = ((df["age"] < 15) | (df["age"] > 100)).sum()
df.loc[(df["age"] < 15) | (df["age"] > 100), "age"] = np.nan
print(f"제거한 나이 오류: {before}건")
print("정리 후 age 왜도:", round(skew(df["age"].dropna()), 2))
```

 **체크포인트 (검증됨)**

```
제거한 나이 오류: 3건
정리 후 age 왜도: +0.27      +1.86 에서 정규 회복! (오류 3개가 범인)
```

```python
#  직접: 매출(total_purchase)의 최댓값을 확인하고, '지울지 말지' 판단하세요
print(df["total_purchase"].max())   # 4,978,900  VIP일까 오류일까?
# 답: 물리적으로 가능한 금액  진짜 극단값(VIP)  보존!
```

>  **판단 훈련:** “나이 199세는 **불가능 = 오류  제거(NaN)**. 매출 498만 원은 **가능 = 진짜 VIP  보존**. 이 구분이 핵심입니다. 오류 3개만 정리했는데 왜도가 정규로 돌아왔죠?”
> 

>  **주의:** 나이 오류를 **NaN으로** 바꾼 이유 — 다음 STEP에서 다른 결측과 **함께 대치**하기 위해. (이상치  결측  대치 순서)
> 

---

### STEP 3. 결측 처리

 **미션:** 결측을 채우되, **MNAR은 함부로 채우지 않는다**. 이상치 정리 후 대치해야 정확하다.

```python
# ‍ 함께 ①: MNAR(만족도)은 '지표'로 보존 — Stage 5의 교훈
df["sat_missing"] = df["satisfaction"].isna()

# ‍ 함께 ②: 수치형은 KNN 대치 (이상치 정리 후라 이웃이 정확)
num_cols = ["age", "visit_count", "order_count", "avg_session_min", "total_purchase"]
df[num_cols] = KNNImputer(n_neighbors=5).fit_transform(df[num_cols])
```

```python
#  직접: 범주형 region의 결측을 최빈값으로 채우세요
df["region"] = df["region"].fillna(______)     # 힌트: df["region"].mode()[0]
```

 **체크포인트 (검증됨)**

```
수치형 결측: 0 | region 결측: 0
satisfaction 결측 147개  지표(sat_missing)로 보존 (평균 대치 , MNAR)
```

>  **왜 이렇게:** “만족도는 불만족자가 응답을 건너뛴 **MNAR**이라, 평균으로 채우면 편향을 키웁니다. 그래서 **채우지 않고 지표로** 남깁니다. 나머지 수치형은 이상치 정리 후 **KNN**으로 맥락에 맞게 채웁니다.”
> 

---

### STEP 4. 파생변수 + 타입 정리

 **미션:** 분석에 바로 쓸 **파생 컬럼**을 만들고 **타입**을 바로잡는다.

```python
# ‍ 함께: 타입 정리 + 파생변수
df["age"] = df["age"].round().astype(int)                      # 실수정수
df["log_purchase"] = np.log(df["total_purchase"])             # 치우친 매출 로그변환
df["age_group"] = pd.cut(df["age"], bins=[0,29,39,49,120],
                         labels=["20대이하","30대","40대","50대이상"])  # 연령대
```

```python
#  직접: 재구매 여부를 읽기 쉬운 라벨로 만들어 보세요
df["repurchase_label"] = df["repurchase"].map(______)   # 힌트: {1:"재구매", 0:"미재구매"}
```

 **체크포인트 (검증됨)**

```
age dtype: int64 | 추가 컬럼: sat_missing, log_purchase, age_group
```

>  **파생변수의 가치:** “`log_purchase`(Step 4 회귀용), `age_group`(그룹 분석용), `sat_missing`(결측 정보 활용) — 원본에 없던 **분석 무기**를 만들어 둡니다. 정제는 ‘고치기’를 넘어 ‘쓸모 있게 만들기’입니다.”
> 

---

### STEP 5. 검증 + 저장

 **미션:** 정제가 잘 됐는지 **전후 비교로 검증**하고 파일로 **저장**한다.

```python
# ‍ 함께: 최종 검증
print("최종 규모:", df.shape)                          # 컬럼 늘어남(파생)
print("수치형 결측:", df[num_cols].isna().sum().sum())   # 0 이어야
print("age 왜도:", round(skew(df["age"]), 2))           # 정규 회복
print("매출 보존(최댓값):", f"{df['total_purchase'].max():,.0f}")  # VIP 그대로

# 저장 (한글 안 깨짐)
df.to_csv("ecommerce_customers_clean.csv", index=False, encoding="utf-8-sig")
print("저장 완료: ecommerce_customers_clean.csv")
```

 **체크포인트 (검증됨)**

```
최종 규모: (2000, 17)           14 + 파생 3개
수치형 결측: 0
age 왜도: +0.27                 회복
매출 보존(최댓값): 4,978,900     VIP 보존됨
저장 완료: ecommerce_customers_clean.csv
```

```python
#  직접: 저장한 파일을 다시 불러와 결측이 없는지 확인하세요
clean = pd.read_csv("ecommerce_customers_clean.csv")
print(clean.isna().sum().sum())   # satisfaction 결측 147만 남아야(지표 보존)
```

>  **마무리:** “원본의 문제(오류·결측)를 **모두 반영**해 깨끗한 데이터셋을 만들었습니다. 규모는 2,000행 그대로, 컬럼은 파생으로 늘었고, 나이 왜도는 회복, VIP는 보존. **이 파일 하나가 오늘의 결과물**이고, 앞으로 모든 분석의 출발점입니다.”
> 

---

### 6. 정리 + Stage 8 예고

#### 오늘의 정제 체크리스트 (재사용 가능)

1.  **진단** — 규모·중복·결측·이상 신호
2.  **이상치** — 오류는 제거(NaN), 진짜 극단값은 보존
3.  **결측** — 이상치 정리 후 대치, MNAR은 지표로
4.  **파생·타입** — 로그변환·그룹·라벨, 타입 정리
5.  **검증·저장** — 전후 비교 후 `..._clean.csv`

>  “이 5단계는 **어떤 데이터에도** 통하는 정제 표준입니다. 데이터만 바뀔 뿐 순서는 같아요.”
> 

#### ▶ 다음 Stage — Stage 8 [자율 실습] 「지저분한 데이터를 분석 가능한 데이터로」

- 오늘 데이터는 **결측·이상치** 정도였지만, 다음 데이터(`messy_customer_orders_raw.csv`)는 **훨씬 지저분**합니다 — 날짜 형식 6종, 통화기호 섞인 금액, 성별·지역 표기 제각각, 중복 행까지.
- 오늘의 **5단계 체크리스트**를 무기로, **여러분 힘으로** 정제합니다. **자율 실습 지시서**와 **정답 노트북**이 제공됩니다.

####  예습 과제(선택)

오늘 만든 정제 과정을 **함수**(`def clean_dataset(df): ... return df`)로 묶어 보세요. Stage 8에서 새 데이터에 바로 적용할 수 있습니다.

---

###  부록 — 전체 정제 파이프라인 (복습용, 한 셀)

```python
import pandas as pd, numpy as np
from sklearn.impute import KNNImputer

df = pd.read_csv("ecommerce_customers.csv")

df = df.drop_duplicates().reset_index(drop=True)                 # 중복
df.loc[(df["age"]<15)|(df["age"]>100), "age"] = np.nan           # 이상치(오류)
df["sat_missing"] = df["satisfaction"].isna()                    # MNAR 지표
num = ["age","visit_count","order_count","avg_session_min","total_purchase"]
df[num] = KNNImputer(n_neighbors=5).fit_transform(df[num])       # 수치 대치
df["region"] = df["region"].fillna(df["region"].mode()[0])       # 범주 대치
df["age"] = df["age"].round().astype(int)                        # 타입
df["log_purchase"] = np.log(df["total_purchase"])                # 파생
df["age_group"] = pd.cut(df["age"], [0,29,39,49,120],
                         labels=["20대이하","30대","40대","50대이상"])

df.to_csv("ecommerce_customers_clean.csv", index=False, encoding="utf-8-sig")
```

*이 실습의 모든 체크포인트는 `ecommerce_customers.csv`에서 실행·검증했으며, 산출물 `ecommerce_customers_clean.csv`(2,000행 × 17열)를 생성합니다.*
