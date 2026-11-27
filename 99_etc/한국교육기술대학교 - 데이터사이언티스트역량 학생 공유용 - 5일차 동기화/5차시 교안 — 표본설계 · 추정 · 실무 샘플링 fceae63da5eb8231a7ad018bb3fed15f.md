# 5차시 교안 — 표본설계 · 추정 · 실무 샘플링

### — "일부로 전체를 말하는 법", 그리고 현업에서 매일 쓰는 도구들

> **과정** 데이터 사이언티스트 핵심 역량 — 실무 합성데이터로 배우는 통계·머신러닝 분석 실전
**위치** Day 1 · 5차시 (기초 강화 + 실무 확장) · **실습 데이터** `ecommerce_customers.csv` (2,000명 = 모집단)
**핵심 메시지** "전수조사는 거의 불가능하다. 우리는 늘 **표본**으로 전체를 추정한다. 그래서 ①어떻게 뽑고(설계) ②얼마나 믿고(신뢰구간) ③몇 개나 뽑을지(표본크기) 를 아는 것이 데이터 사이언티스트의 기본기이자, A/B 테스트·여론조사·모델 학습까지 이어지는 **매일 쓰는 실무**다."
> 

이 문서는 기존 5차시(모집단/표본·편향·SE·CLT·층화)에 **통계 기초를 더 다지고**, 현업에서 자주 쓰는 **신뢰구간·표본크기 결정·부트스트랩·train/test split·불균형 데이터 샘플링**을 추가한 확장판입니다.

| 파트 | 내용 | 성격 |
| --- | --- | --- |
| 1 | 모집단·표본·모수·통계량 (용어 기초) | 기초 |
| 2 | 표본 편향 — 실무 3대 함정 | 기초+실무 |
| 3 | 확률 표본추출 4방법 vs 비확률 표본 | 기초 |
| 4 | 표준오차(SE)와 √n 법칙 | 기초 |
| 5 | **신뢰구간** — "평균 ± 오차"의 진짜 의미 | 실무 핵심 |
| 6 | **표본크기 결정** — "몇 명 뽑아야?" | 실무 핵심 |
| 7 | 중심극한정리(CLT) | 기초 |
| 8 | **부트스트랩** — 공식 없이 신뢰구간 | 실무 |
| 9 | 층화추출 + **train/test split** | 실무 |
| 10 | **불균형 데이터 샘플링** (언더/오버) | 실무 |
| 11 | 실수 & 체크리스트 · 치트시트 | — |

---

## 1. 모집단 · 표본 · 모수 · 통계량 — 용어부터 정확히

통계적 추론의 모든 문장은 이 네 단어로 이루어집니다. 헷갈리면 이후가 다 흔들리니 먼저 못 박습니다.

| 용어 | 뜻 | 기호 | 예 |
| --- | --- | --- | --- |
| **모집단**(population) | 알고 싶은 전체 집단 | — | 우리 쇼핑몰 **전체 고객** |
| **모수**(parameter) | 모집단의 참값(보통 모름) | 모평균 μ, 모비율 p | 전체 고객의 진짜 평균 매출 |
| **표본**(sample) | 실제로 관측한 일부 | — | 무작위로 뽑은 200명 |
| **통계량/추정량**(statistic) | 표본으로 계산한 값 | 표본평균 x̄, 표본비율 p̂ | 그 200명의 평균 매출 |

핵심 구도는 이렇습니다. **모수 μ는 고정돼 있지만 우리는 모른다. 표본에서 x̄를 계산해 μ를 추정한다.** 그런데 표본은 뽑을 때마다 달라지므로 x̄도 매번 조금씩 다릅니다 — 이 "추정의 흔들림"을 다루는 것이 5차시 전체의 주제입니다.

- **점추정(point estimate):** μ ≈ x̄ 처럼 값 하나로 찍는 것. 간단하지만 "얼마나 정확한지"를 말하지 못한다.
- **구간추정(interval estimate):** "μ는 대략 [30만, 35만] 사이" 처럼 **범위와 확신 정도**를 함께 말하는 것 → **신뢰구간**(파트 5). 실무 보고는 거의 항상 구간추정입니다.

```python
import pandas as pd, numpy as np
df = pd.read_csv("ecommerce_customers.csv")           # 2,000명 = 모집단
mu = df["total_purchase"].mean()                      # 모평균(오늘은 전수라 알 수 있음)
sample = df.sample(200, random_state=42)              # 표본 200명
x_bar = sample["total_purchase"].mean()               # 표본평균(추정량)
print(f"모평균 μ = {mu:,.0f}   |   표본평균 x̄ = {x_bar:,.0f}")
```

> 💡 **실무 감각:** 현실에선 μ를 절대 못 봅니다(전수조사 불가). 오늘은 2,000명을 "모집단"이라 부르며 μ를 알 수 있는 특수 상황이라, 추정이 얼마나 잘 맞는지 **정답과 대조**하며 배울 수 있습니다.
> 

---

## 2. 표본 편향 — 현업 3대 함정

표본이 모집단을 대표하지 못하면, 아무리 잘 계산해도 결론이 **체계적으로 틀립니다.** 이것이 **편향(bias)** 이고, 실무에서 가장 자주·가장 크게 사고가 나는 지점입니다.

```python
# 편의추출: 방문 많은 상위 200명만 뽑아 매출 추정
biased = df.nlargest(200, "visit_count")["total_purchase"].mean()
print(f"진짜 평균 {mu:,.0f}  →  편의추출 {biased:,.0f}  ({biased/mu:.1f}배 과대추정)")
```

**실무에서 반복되는 3대 편향:**

1. **자기선택 편향(self-selection):** 설문·리뷰는 "의견이 강한 사람"만 참여 → 별점이 양극단으로 쏠림. 앱 만족도 조사를 앱을 자주 켜는 헤비유저에게만 돌리면 만족도가 부풀려집니다.
2. **생존자 편향(survivorship):** 실패한 케이스가 데이터에서 빠짐. "성공한 스타트업의 공통점"만 보면, 같은 행동을 하고 망한 회사는 안 보여 잘못된 교훈을 얻습니다. 이탈 고객을 빼고 "현재 고객"만 분석하면 이탈 원인을 놓칩니다.
3. **무응답 편향(non-response):** 응답을 거부한 사람이 특정 성향 → 소득 문항을 고소득자가 건너뛰면 평균 소득이 낮게 추정됩니다.

> ⚠️ **가장 중요한 원칙:** **편향은 표본을 키워도 사라지지 않습니다.** 편향된 방식으로 100만 명을 뽑아도 여전히 틀립니다. **무작위성은 정확도(편향 제거)를, 표본크기는 정밀도(흔들림 감소)를 담당**합니다 — 둘은 다른 문제입니다.
> 

---

## 3. 확률 표본추출 4방법 vs 비확률 표본

"무작위성"을 확보하는 대표적 방법 네 가지입니다. 공통점은 **모든 대상이 뽑힐 확률을 알 수 있다(확률 표본)** 는 것입니다.

| 방법 | 방식 | 언제 | Pandas |
| --- | --- | --- | --- |
| **단순무작위**(SRS) | 모두 같은 확률로 | 기본 | `df.sample(n)` |
| **층화추출**(stratified) | 집단(층)별 비율 맞춰 | 집단 간 차이 클 때 | 층별 `sample` 후 결합 |
| **계통추출**(systematic) | 일정 간격 k번째마다 | 정렬된 목록, 주기성 없을 때 | `df.iloc[::k]` |
| **군집추출**(cluster) | 몇 개 군집을 통째로 | 지점·지역 단위 조사 | 군집 선택 후 전체 |

```python
srs   = df.sample(200, random_state=7)                                    # 단순무작위
strat = df.groupby("membership", group_keys=False).apply(                # 층화(등급별 10%)
            lambda g: g.sample(frac=0.1, random_state=7))
k = len(df) // 200
systematic = df.iloc[::k]                                                 # 계통
```

> **비확률 표본의 위험:** 편의추출(구하기 쉬운 것), 눈덩이추출(지인 소개) 등은 확률을 알 수 없어 **대표성을 보장하지 못합니다.** 빠르고 싸지만 결론을 일반화할 수 없습니다. "우리 앱 리뷰 1,000개 분석"은 편리하지만 자기선택 편향 덩어리라는 걸 늘 기억하세요.
> 

---

## 4. 표준오차(SE)와 √n 법칙

같은 모집단에서 표본을 뽑을 때마다 표본평균 x̄는 조금씩 다릅니다. 그 **흔들림의 크기**가 표준오차(Standard Error)입니다.

$$\text{SE} = \frac{\sigma}{\sqrt{n}} \quad(\sigma:\ \text{모표준편차},\ n:\ \text{표본크기})$$

```python
pop = df["total_purchase"]; SIG = pop.std()
rng = np.random.default_rng(7)
for n in [10, 30, 100, 400]:
    means = [rng.choice(pop, n, replace=False).mean() for _ in range(2000)]
    print(f"n={n:4d}: 이론 SE {SIG/np.sqrt(n):>9,.0f}  |  실측 {np.std(means):>9,.0f}")
```

**핵심은 `√n`입니다.** 표본을 **4배** 키우면 SE는 **절반**으로 줄어듭니다. 바꿔 말하면, 정밀도를 2배 높이려면 표본은 4배가 필요합니다 — **수확체감**. 이 사실이 파트 6(표본크기 결정)의 근거가 됩니다.

> 💡 **정확도 ≠ 정밀도.** SE(정밀도)는 n으로 줄지만, 편향(정확도)은 무작위 설계로만 잡힙니다. 표본을 아무리 키워도 편향은 그대로 — 둘 다 필요합니다.
> 

---

## 5. 신뢰구간 — "평균 ± 오차"의 진짜 의미 ⭐ (실무 핵심)

점추정(x̄ = 33만원)만 보고하면 "얼마나 믿을 수 있는지"를 말하지 못합니다. 실무 보고는 거의 항상 **신뢰구간(confidence interval)** 으로 합니다.

$$\text{95% CI} = \bar{x} \pm 1.96 \times \text{SE}, \qquad \text{SE} = \frac{s}{\sqrt{n}}$$

(s는 표본표준편차. 1.96은 정규분포에서 가운데 95%를 담는 값. 90%면 1.645, 99%면 2.576.)

```python
from scipy import stats
s = df.sample(200, random_state=1)["total_purchase"]
m, se = s.mean(), s.std(ddof=1) / np.sqrt(len(s))
lo, hi = m - 1.96*se, m + 1.96*se
print(f"표본평균 {m:,.0f}  →  95% CI = [{lo:,.0f},  {hi:,.0f}]")
# scipy 한 줄로도:
print(stats.t.interval(0.95, len(s)-1, loc=m, scale=se))
```

**신뢰구간을 어떻게 해석하나?** 아래 그림은 같은 모집단에서 표본 25개를 뽑아 각각 95% CI를 그린 것입니다.

- 초록 구간은 **진짜 평균(점선)을 포함**, 빨강은 빗나갔습니다. 25개 중 약 1~2개(≈5%)가 빗나갑니다.
- **올바른 해석:** "같은 방식으로 표본을 여러 번 뽑아 CI를 만들면, 그중 **95%가 진짜 평균을 포함**한다."
- **흔한 오해(❌):** "이 구간 안에 진짜 평균이 있을 확률이 95%다." 진짜 평균은 고정값이라 확률의 대상이 아닙니다. 확률은 **구간을 만드는 절차**에 붙습니다.

> 💡 **실무 감각:** "이번 캠페인 전환율은 12.3%였다"보다 "**12.3% (95% CI 10.8~13.8%)**"가 훨씬 신뢰받는 보고입니다. 표본이 작을수록 구간이 넓어져 "아직 확실치 않다"를 정직하게 전달합니다.
> 

**비율(전환율·클릭률)의 신뢰구간** 도 실무에서 매우 자주 씁니다.

$$\hat{p} \pm 1.96\sqrt{\frac{\hat{p}(1-\hat{p})}{n}}$$

```python
p_hat = df["repurchase"].mean()          # 재구매율(비율)
n = len(df)
se_p = np.sqrt(p_hat*(1-p_hat)/n)
print(f"재구매율 {p_hat:.1%}  95% CI = [{p_hat-1.96*se_p:.1%}, {p_hat+1.96*se_p:.1%}]")
```

---

## 6. 표본크기 결정 — "몇 명 뽑아야 하나?" ⭐ (실무 핵심)

"설문 몇 명 돌려요?", "A/B 테스트 며칠 돌려야 해요?"는 실무에서 가장 자주 받는 질문입니다. 답은 **원하는 오차범위(margin of error)에서 거꾸로 계산**합니다.

$$n = \left(\frac{1.96 \times \sigma}{E}\right)^2 \quad(E:\ \text{원하는 오차범위})$$

비율(여론조사)이면 최악의 경우 p=0.5를 넣어:

$$n = \frac{1.96^2 \times 0.25}{E^2} \quad\Rightarrow\quad E{=}\pm3%\text{p면 } n \approx 1{,}067$$

이것이 여론조사가 늘 "약 1,000명 조사, 오차 ±3%p"인 이유입니다.

```python
def n_for_margin(sigma, E, z=1.96):
    return int(np.ceil((z*sigma/E)**2))
sigma = df["total_purchase"].std()
for E in [50000, 30000, 20000, 10000]:
    print(f"오차범위 ±{E:,}원 이내 → 최소 표본 n = {n_for_margin(sigma, E):,}명")

# 비율(전환율) 오차 ±p%p 에 필요한 표본
def n_for_proportion(E, z=1.96, p=0.5):
    return int(np.ceil(z**2 * p*(1-p) / E**2))
print("전환율 오차 ±3%p →", n_for_proportion(0.03), "명")
```

곡선이 처음엔 급하게 떨어지다 완만해집니다. **작은 표본에선 조금만 더 뽑아도 오차가 확 줄지만, 이미 큰 표본에선 두 배로 늘려도 오차가 조금밖에 안 줄어듭니다**(√n 수확체감). 그래서 "무한정 많이"가 아니라 **목표 정밀도에 맞는 최소 표본**을 정하는 게 비용 대비 효율적입니다.

> 💡 A/B 테스트의 표본크기는 여기에 **검출하려는 효과크기·검정력(power)** 이 더해집니다(2일차 주제). 하지만 뼈대는 똑같습니다 — "작은 차이를 확신하려면 큰 표본이 필요하다."
> 

---

## 7. 중심극한정리(CLT) — 모든 추론의 토대

> **CLT:** 모집단 분포가 어떻든, **표본평균들의 분포는 표본크기가 커질수록 정규분포에 가까워진다.** 평균은 모평균, 표준편차는 SE(=σ/√n).
> 

우리 매출 데이터는 왜도 +3.93으로 심하게 치우쳤습니다. 그런데도 표본평균은 정규가 됩니다.

왼쪽(모집단)은 오른쪽으로 심하게 꼬리를 끄는데, 오른쪽(표본평균 2,000개의 분포)은 **종 모양(정규)** 입니다. 왜도가 3.93 → 0.5 근처로 줄었습니다.

> **왜 이게 결정적인가:** CLT 덕분에 우리는 데이터가 정규가 아니어도 **표본평균에 정규 기반 도구(신뢰구간·t검정·z검정)를 쓸 수 있습니다.** 파트 5의 신뢰구간, 내일 배울 가설검정·A/B 테스트가 **전부 CLT 위에** 서 있습니다.
> 
> 
> ⚠️ CLT는 **표본평균**에 대한 이야기지 개별 데이터가 정규가 된다는 게 아닙니다. 또 표본이 너무 작거나(n<30 안팎) 모집단이 극단적으로 치우치면 수렴이 느립니다.
> 

---

## 8. 부트스트랩 — 공식 없이 신뢰구간 만들기 ⭐ (실무)

파트 5의 CI 공식은 "평균"처럼 공식이 있는 경우에만 씁니다. 그런데 **중앙값·비율의 차이·상위 10% 경계·복잡한 지표**는 공식이 없거나 어렵습니다. 이때 실무에서 압도적으로 많이 쓰는 것이 **부트스트랩**입니다.

아이디어는 단순합니다. **가진 표본에서 복원추출로 재표본을 수천 번 만들고, 매번 지표를 계산해 그 분포를 본다.**

```python
rng = np.random.default_rng(0)
s = df.sample(200, random_state=1)["total_purchase"].values
boot = np.array([rng.choice(s, len(s), replace=True).mean() for _ in range(5000)])
lo, hi = np.percentile(boot, [2.5, 97.5])          # 백분위수로 95% CI
print(f"부트스트랩 95% CI = [{lo:,.0f}, {hi:,.0f}]")
```

재표본 평균 5,000개의 분포를 그리고, 아래·위 2.5%를 잘라 **95% 신뢰구간**을 얻습니다. **공식을 전혀 안 쓰고** 컴퓨터의 힘으로 불확실성을 추정하는 것 — 중앙값이든 무슨 지표든 `mean`을 바꾸기만 하면 됩니다.

```python
# 중앙값의 신뢰구간도 똑같이! (공식은 복잡하지만 부트스트랩은 한 줄)
boot_med = np.array([rng.choice(s, len(s), replace=True).mean() for _ in range(5000)])
# .mean() → np.median 으로 바꾸면 중앙값 CI
```

> 💡 부트스트랩은 "표본이 모집단을 닮았다"는 가정 위에서 동작합니다. 표본이 편향됐으면 부트스트랩도 편향을 그대로 물려받습니다 — **좋은 표본이 먼저**입니다.
> 

---

## 9. 층화추출 + train/test split — 대표성 있게 나누기 (실무)

**층화추출**은 집단 간 차이가 클 때 각 집단을 비율대로 대표시켜 **더 정밀한** 추정을 줍니다.

```python
sizes = df["membership"].value_counts()
alloc = {m: int(round(200 * sizes[m] / len(df))) for m in sizes.index}   # 비례 배분
rng = np.random.default_rng(1)
srs   = [rng.choice(pop, 200, replace=False).mean() for _ in range(2000)]
strat = []
for _ in range(2000):
    parts = [df[df.membership==m]["total_purchase"].sample(alloc[m]).values for m in alloc]
    strat.append(np.concatenate(parts).mean())
print(f"단순무작위 추정 표준편차 {np.std(srs):,.0f}")
print(f"층화추출   추정 표준편차 {np.std(strat):,.0f}  ← 더 정밀")
```

이 원리가 머신러닝의 **train/test split** 에 그대로 쓰입니다. 데이터를 학습용·평가용으로 나눌 때, **타깃 비율을 양쪽에 똑같이** 맞추는 **층화 분할**이 표준입니다.

```python
from sklearn.model_selection import train_test_split
train, test = train_test_split(
    df, test_size=0.2, random_state=42,
    stratify=df["repurchase"])          # ★ 재구매 비율을 train/test에 동일하게
print("전체 재구매율:", df["repurchase"].mean().round(3))
print("train:", train["repurchase"].mean().round(3), "| test:", test["repurchase"].mean().round(3))
```

> 💡 `stratify`를 안 쓰면 우연히 test에 재구매 고객이 몰리거나 빠져서 **평가가 왜곡**됩니다. 분류 문제에선 거의 항상 `stratify=y`를 씁니다. 여론조사가 성별·연령으로 층화하는 것과 정확히 같은 원리입니다.
> 

---

## 10. 불균형 데이터 샘플링 — 언더/오버샘플링 (실무)

현업 데이터는 타깃이 심하게 치우친 경우가 많습니다(사기 거래 0.1%, 이탈 5%, 불량 2%). 이런 **불균형 데이터**를 그대로 학습하면 모델이 "전부 정상"이라고만 해도 정확도가 높게 나와, 정작 중요한 소수 클래스를 못 잡습니다.

**샘플링으로 균형을 맞추는** 두 방향이 있습니다.

```python
# 예: 재구매(1)를 소수 클래스라고 가정
major = df[df.repurchase == 0]
minor = df[df.repurchase == 1]

# (A) 언더샘플링 — 다수 클래스를 소수에 맞춰 줄임 (데이터 큼, 버려도 될 때)
under = pd.concat([major.sample(len(minor), random_state=0), minor])

# (B) 오버샘플링 — 소수 클래스를 복원추출로 늘림 (데이터 적을 때)
over = pd.concat([major, minor.sample(len(major), replace=True, random_state=0)])

print("원본:", df.repurchase.value_counts().to_dict())
print("언더:", under.repurchase.value_counts().to_dict())
print("오버:", over.repurchase.value_counts().to_dict())
```

- **언더샘플링:** 다수 클래스를 버려 균형을 맞춤. 데이터가 충분할 때. 정보 손실 주의.
- **오버샘플링:** 소수 클래스를 복제/합성해 늘림. 단순 복제는 과적합 위험 → **SMOTE**(합성) 같은 기법을 실무에서 많이 씀(`imbalanced-learn` 라이브러리).

> ⚠️ **철칙:** 리샘플링은 **train 세트에만** 적용합니다. test 세트는 **현실 비율 그대로** 둬야 진짜 성능을 잽니다. split → (train만) 리샘플링 순서를 지키세요. 안 그러면 같은 샘플이 train·test에 겹쳐 성능이 부풀려집니다(누수).
> 

---

## 11. 자주 하는 실수 & 실무 체크리스트

**실수 모음**

- 편향된 표본을 키워서 해결하려 함 → 크기로는 편향이 안 줄어든다.
- 점추정만 보고 → 항상 신뢰구간(범위)과 함께 보고.
- 신뢰구간을 "진짜 값이 여기 있을 확률 95%"로 오해 → 확률은 절차에 붙는다.
- 리샘플링을 split 전에 적용 → 데이터 누수. train에만.
- `random_state`(seed) 미지정 → 결과 재현 불가. 항상 고정.
- 분류 데이터를 `stratify` 없이 split → 평가 왜곡.

**표본 설계 체크리스트**

- [ ]  모집단을 명확히 정의했는가? (누구에 대해 말하려는가)
- [ ]  표본이 무작위인가? 자기선택·생존자·무응답 편향은 없는가?
- [ ]  원하는 오차범위에서 표본크기를 계산했는가?
- [ ]  추정값을 신뢰구간과 함께 보고했는가?
- [ ]  재현을 위해 `random_state`를 고정했는가?
- [ ]  (ML) split에 `stratify`를 썼고, 리샘플링은 train에만 했는가?

---

## 12. 치트시트 (배포용)

```python
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

# ── 표본추출 ──
df.sample(n, random_state=42)                              # 단순무작위
df.groupby("g", group_keys=False).apply(lambda x: x.sample(frac=0.1))  # 층화
df.iloc[::k]                                               # 계통

# ── 표준오차 · 신뢰구간(평균) ──
se = s.std(ddof=1)/np.sqrt(len(s))
ci = stats.t.interval(0.95, len(s)-1, loc=s.mean(), scale=se)

# ── 신뢰구간(비율) ──
se_p = np.sqrt(p*(1-p)/n);  ci_p = (p-1.96*se_p, p+1.96*se_p)

# ── 표본크기 결정 ──
n = (1.96*sigma/E)**2                # 평균, 오차 E
n = 1.96**2 * 0.25 / E**2            # 비율, 오차 E (최악 p=0.5)

# ── 부트스트랩 CI ──
boot = [np.random.choice(s, len(s), replace=True).mean() for _ in range(5000)]
lo, hi = np.percentile(boot, [2.5, 97.5])

# ── train/test 층화 분할 ──
train, test = train_test_split(df, test_size=0.2, stratify=df["y"], random_state=42)

# ── 불균형: 언더/오버 (train에만!) ──
under = pd.concat([major.sample(len(minor)), minor])
over  = pd.concat([major, minor.sample(len(major), replace=True)])
```

---

## 🏁 마무리 — 5줄 요약

1. 우리는 늘 **표본으로 모수를 추정**한다. 모수는 고정, 표본평균은 흔들린다.
2. **편향은 크기로 못 고친다** — 무작위성=정확도, 표본크기=정밀도.
3. **신뢰구간**으로 "평균 ± 오차"를 보고하라. 확률은 값이 아니라 절차에 붙는다.
4. **표본크기**는 원하는 오차범위에서 거꾸로 계산한다(√n 수확체감).
5. **CLT**가 이 모든 추론의 토대이고, **부트스트랩·층화 split·불균형 샘플링**은 매일 쓰는 실무 도구다. → 2일차 가설검정·A/B 테스트로 직결.

> 함께 제공되는 실습 노트북에서 신뢰구간·표본크기·부트스트랩·split을 직접 계산하며 익히세요.
>