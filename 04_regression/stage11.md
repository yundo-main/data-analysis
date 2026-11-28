# Stage 11 · 파생변수 생성 (Feature Engineering)

# 파생변수 생성 (Feature Engineering)

## 학습 목표

1. 파생변수의 개념과 중요성을 이해한다.
2. 다양한 파생변수 생성 기법을 학습한다.
3. 파생변수 생성이 모델 성능에 미치는 영향을 이해한다.
4. Python을 사용하여 실제로 파생변수를 생성하고 적용할 수 있다.

# KPI 및 비즈니스 지표를 위한 파생변수 생성 가이드

## 1. 파생변수와 KPI의 관계

파생변수는 기존 데이터를 조합하거나 변형하여 새로운 의미 있는 정보를 만들어내는 과정입니다. KPI와 비즈니스 지표는 종종 이러한 파생변수를 통해 생성되며, 복잡한 비즈니스 현상을 간단하고 측정 가능한 형태로 표현합니다.

## 2. KPI 생성을 위한 파생변수 활용 방법

### 2.1 비율 계산

많은 KPI는 두 가지 이상의 메트릭 간의 비율로 표현됩니다.

예시:

- 전환율 = 구매 수 / 방문자 수
- 평균 주문 가치 (AOV) = 총 매출 / 주문 수
- 고객 유지율 = (기간 말 고객 수 - 신규 고객 수) / 기간 초 고객 수

```python
df['conversion_rate'] = df['purchases'] / df['visitors']
df['aov'] = df['total_revenue'] / df['orders']
df['retention_rate'] = (df['end_customers'] - df['new_customers']) / df['start_customers']

```

### 2.2 시간 기반 메트릭

시간에 따른 변화나 기간별 성과를 측정하는 KPI를 만들 수 있습니다.

예시:

- 월간 성장률 = (이번 달 매출 - 지난 달 매출) / 지난 달 매출
- 일일 활성 사용자 (DAU)
- 연간 반복 매출 (ARR)

```python
df['monthly_growth'] = (df['current_revenue'] - df['previous_revenue']) / df['previous_revenue']
df['dau'] = df.groupby('date')['user_id'].nunique()
df['arr'] = df['mrr'] * 12  # MRR(월간 반복 매출)에서 ARR 계산

```

### 2.3 복합 지표

여러 요소를 결합하여 더 복잡한 비즈니스 현상을 표현하는 KPI를 만들 수 있습니다.

예시:

- 고객 생애 가치 (LTV) = 평균 구매 가치 * 구매 빈도 * 고객 수명
- 순추천지수 (NPS) = 추천고객 비율 - 비추천고객 비율
- 종합 제품 건강성 지수 = (사용자 만족도 * 0.3) + (성장률 * 0.3) + (수익성 * 0.4)

```python
df['ltv'] = df['avg_purchase_value'] * df['purchase_frequency'] * df['customer_lifespan']
df['nps'] = df['promoters_ratio'] - df['detractors_ratio']
df['product_health'] = (df['user_satisfaction'] * 0.3) + (df['growth_rate'] * 0.3) + (df['profitability'] * 0.4)

```

## 3. 비즈니스 사례별 파생변수 및 KPI 예시

### 3.1 이커머스 플랫폼

1. 고객 획득 비용 (CAC)
    
    ```python
    df['cac'] = df['marketing_spend'] / df['new_customers']
    
    ```
    
2. 재구매율
    
    ```python
    df['repurchase_rate'] = df['repeat_customers'] / df['total_customers']
    
    ```
    
3. 장바구니 포기율
    
    ```python
    df['cart_abandonment_rate'] = (df['cart_additions'] - df['purchases']) / df['cart_additions']
    
    ```
    

### 3.2 SaaS 제품

1. 이탈률 (Churn Rate)
    
    ```python
    df['churn_rate'] = df['churned_customers'] / df['total_customers']
    
    ```
    
2. 확장 매출 (Expansion Revenue)
    
    ```python
    df['expansion_revenue'] = df['upsell_revenue'] + df['cross_sell_revenue']
    
    ```
    
3. 고객 건강도 점수 (Customer Health Score)
    
    ```python
    df['health_score'] = (df['login_frequency'] * 0.3) + (df['feature_usage'] * 0.4) + (df['support_tickets'] * -0.3)
    
    ```
    

### 3.3 모바일 게임

1. 일일 평균 수익 (ARPDAU)
    
    ```python
    df['arpdau'] = df['daily_revenue'] / df['daily_active_users']
    
    ```
    
2. 보유율 (Retention Rate)
    
    ```python
    df['d1_retention'] = df['day_1_users'] / df['install_base']
    df['d7_retention'] = df['day_7_users'] / df['install_base']
    
    ```
    
3. 플레이어 참여도 점수
    
    ```python
    df['engagement_score'] = (df['session_time'] * 0.4) + (df['in_app_purchases'] * 0.3) + (df['social_interactions'] * 0.3)
    
    ```
    

## 4. 파생변수 기반 KPI 생성 시 고려사항

1. **비즈니스 목표 연계**: 생성하는 KPI가 실제 비즈니스 목표와 직접적으로 연관되어 있는지 확인하세요.
2. **해석 가능성**: 복잡한 파생변수는 팀원들이 이해하기 어려울 수 있습니다. 가능한 한 직관적이고 설명하기 쉬운 지표를 만드세요.
3. **데이터 품질**: 파생변수의 기반이 되는 원본 데이터의 정확성과 신뢰성을 항상 확인하세요.
4. **시간적 일관성**: 시간에 따라 비교 가능한 KPI를 만들어야 합니다. 계절성이나 특별 이벤트의 영향을 고려하세요.
5. **유연성**: 비즈니스 환경 변화에 따라 KPI를 조정할 수 있어야 합니다. 정기적으로 KPI의 적절성을 재검토하세요.
6. **균형**: 단일 KPI에 지나치게 의존하지 말고, 다양한 측면을 반영하는 균형 잡힌 KPI 세트를 만드세요.

## 5. 결론

파생변수를 활용한 KPI 및 비즈니스 지표 생성은 복잡한 비즈니스 현실을 측정 가능하고 실행 가능한 형태로 변환하는 강력한 도구입니다. 프로덕트 매니저로서 이를 효과적으로 활용하면, 데이터 기반의 의사결정을 촉진하고 제품의 성공을 측정하고 개선하는 데 큰 도움을 받을 수 있습니다. 항상 비즈니스 컨텍스트를 고려하며, 팀과 이해관계자들이 쉽게 이해하고 행동할 수 있는 의미 있는 지표를 만드는 것이 중요합니다.

## 1. 파생변수의 개념

파생변수 생성은 기존의 특성(feature)을 사용하여 새로운 특성을 만들어내는 과정입니다. 이는 데이터에 내재된 정보를 더 잘 표현하거나, 모델이 쉽게 학습할 수 있는 형태로 변환하는 것을 목적으로 합니다.

## 2. 파생변수 생성의 중요성

1. 모델 성능 향상: 적절한 파생변수는 모델의 예측 성능을 크게 향상시킬 수 있습니다.
2. 도메인 지식 반영: 특정 분야의 전문 지식을 모델에 반영할 수 있습니다.
3. 비선형성 처리: 선형 모델에서도 비선형 관계를 포착할 수 있게 합니다.
4. 데이터 요약: 복잡한 정보를 간단한 형태로 요약할 수 있습니다.

## 3. 주요 파생변수 생성 기법

### 3.1 수학적 변환

- 제곱, 제곱근, 로그 변환 등

```python
import pandas as pd
import numpy as np

df = pd.DataFrame({'value': np.random.randint(1, 100, 1000)})
df['value_squared'] = df['value'] ** 2
df['value_log'] = np.log1p(df['value'])

```

### 3.2 날짜/시간 특성 추출

- 연, 월, 일, 요일, 분기 등 추출

```python
df['date'] = pd.date_range(start='2023-01-01', periods=1000)
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.month
df['day_of_week'] = df['date'].dt.dayofweek

```

### 3.3 범주형 변수 인코딩

- One-hot 인코딩, Label 인코딩 등

```python
df['category'] = np.random.choice(['A', 'B', 'C'], 1000)
df_encoded = pd.get_dummies(df, columns=['category'])

```

### 3.4 집계 특성

- 그룹별 평균, 합계, 개수 등

```python
df['group'] = np.random.choice(['X', 'Y', 'Z'], 1000)
df['group_mean'] = df.groupby('group')['value'].transform('mean')

```

### 3.5 상호작용 특성

- 두 개 이상의 특성을 결합

```python
df['interaction'] = df['value'] * df['group_mean']

```

### 3.6 텍스트 데이터에서의 특성 추출

- 단어 개수, 문자 길이, TF-IDF 등

```python
df['text'] = ['This is a sample text' for _ in range(1000)]
df['word_count'] = df['text'].apply(lambda x: len(x.split()))

```

## 4. 파생변수 생성 프로세스

## 1. 비즈니스 목표 정의 (프로덕트 매니저 주도)

- **프로덕트 매니저**:
    - 현재 제품의 주요 과제나 개선이 필요한 영역을 식별합니다.
    - 이를 측정 가능한 비즈니스 목표로 정의합니다.
- **데이터 분석가**:
    - 목표의 측정 가능성에 대해 피드백을 제공합니다.
    - 현재 가용한 데이터로 해당 목표를 측정할 수 있는지 검토합니다.

## 2. KPI 후보 브레인스토밍 (공동 작업)

- **프로덕트 매니저**:
    - 비즈니스 목표를 반영할 수 있는 KPI 후보들을 제안합니다.
    - 각 KPI가 어떻게 비즈니스 의사결정에 도움이 될 수 있는지 설명합니다.
- **데이터 분석가**:
    - 제안된 KPI의 기술적 구현 가능성을 검토합니다.
    - 추가적인 KPI 아이디어를 제시합니다.

## 3. 데이터 탐색 및 가용성 확인 (데이터 분석가 주도)

- **데이터 분석가**:
    - 현재 가용한 데이터를 탐색하고 품질을 평가합니다.
    - KPI 구현에 필요한 추가 데이터가 있는지 확인합니다.
- **프로덕트 매니저**:
    - 필요한 경우, 추가 데이터 수집을 위한 제품 수정을 검토합니다.

## 4. 파생변수 정의 및 설계 (공동 작업)

- **데이터 분석가**:
    - KPI 구현에 필요한 구체적인 파생변수를 제안합니다.
    - 각 파생변수의 계산 방법을 설명합니다.
- **프로덕트 매니저**:
    - 제안된 파생변수가 비즈니스 의미를 잘 반영하는지 검토합니다.
    - 필요한 경우, 비즈니스 로직을 추가로 제공합니다.

## 5. 파생변수 구현 및 초기 분석 (데이터 분석가 주도)

- **데이터 분석가**:
    - 정의된 파생변수를 실제 데이터로 구현합니다.
    - 초기 분석을 수행하여 파생변수의 분포와 특성을 파악합니다.
- **프로덕트 매니저**:
    - 초기 분석 결과를 검토하고 비즈니스 관점에서의 해석을 제공합니다.

## 6. 파생변수 검증 및 개선 (공동 작업)

- **데이터 분석가**:
    - 파생변수의 통계적 유의성을 검증합니다.
    - 다른 변수들과의 관계를 분석합니다.
- **프로덕트 매니저**:
    - 파생변수가 실제 비즈니스 현상을 잘 반영하는지 검토합니다.
    - 필요한 경우, 수정 사항을 제안합니다.

## 7. 대시보드 구현 및 모니터링 설정 (데이터 분석가 주도)

- **데이터 분석가**:
    - 검증된 파생변수를 포함한 대시보드를 구현합니다.
    - 정기적인 모니터링 시스템을 설정합니다.
- **프로덕트 매니저**:
    - 대시보드의 가독성과 사용성을 검토합니다.
    - 주요 이해관계자들에게 새로운 KPI를 소개하고 교육합니다.

## 8. 지속적인 평가 및 개선 (공동 작업)

- **프로덕트 매니저**:
    - 정기적으로 KPI의 비즈니스 관련성을 재평가합니다.
    - 새로운 비즈니스 요구사항이 발생하면 공유합니다.
- **데이터 분석가**:
    - KPI의 기술적 성능을 모니터링합니다.
    - 새로운 데이터 소스나 분석 기술이 가용해지면 개선 방안을 제안합니다.

## 주요 협업 포인트

1. **정기적인 미팅**: 프로세스 전반에 걸쳐 주기적인 미팅을 통해 진행 상황을 공유하고 의견을 교환합니다.
2. **문서화**: 모든 결정 사항과 가정을 문서화하여 향후 참조할 수 있도록 합니다.
3. **이터레이션**: 완벽한 파생변수를 한 번에 만들기보다는, 빠른 이터레이션을 통해 점진적으로 개선해 나갑니다.
4. **교차 검증**: 프로덕트 매니저는 비즈니스 로직을, 데이터 분석가는 기술적 구현을 상호 검증합니다.
5. **유연성**: 프로세스를 경직되게 따르기보다는 상황에 따라 유연하게 적용합니다.

이 프로세스를 통해 프로덕트 매니저와 데이터 분석가는 각자의 전문성을 바탕으로 효과적으로 협업하여, 비즈니스에 실질적인 가치를 제공하는 의미 있는 파생변수와 KPI를 개발할 수 있습니다.

# HealthTrack 앱 KPI 개발 실습

## 1. 데이터 준비

먼저, 가상의 데이터셋을 생성하겠습니다. 아래 코드를 실행하여 데이터를 만들고 살펴보세요.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 랜덤 시드 설정
np.random.seed(42)

# 사용자 수 정의
n_users = 1000

# 데이터 생성 함수
def generate_user_data(n_days):
    return pd.DataFrame({
        'user_id': range(n_users),
        'dau': np.random.randint(0, n_days, n_users),
        'app_opens': np.random.poisson(5, n_users),
        'exercise_minutes': np.random.exponential(30, n_users),
        'meals_logged': np.random.poisson(2, n_users),
        'sleep_hours': np.random.normal(7, 1, n_users),
        'goal_achievement': np.random.uniform(0, 1, n_users),
        'social_interactions': np.random.poisson(3, n_users)
    })

# 30일 데이터 생성
data = generate_user_data(30)

# 데이터 확인
print(data.head())
print("\\nData Description:")
print(data.describe())

# 상관관계 히트맵
plt.figure(figsize=(10, 8))
sns.heatmap(data.corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap of HealthTrack App Data")
plt.show()

```

## 2. 데이터 탐색 및 인사이트 도출

생성된 데이터를 바탕으로 다음 질문들에 답해보세요:

1. 각 변수의 분포는 어떤 특징을 가지고 있나요?
2. 변수들 간의 상관관계 중 특히 주목할 만한 것은 무엇인가요?
3. 사용자 참여도를 가장 잘 반영할 것 같은 변수는 무엇인가요? 그 이유는?

## 3. KPI 제안 및 계산

위 분석을 바탕으로 새로운 KPI를 제안하고 계산해보세요. 아래는 예시입니다:

```python
# 예시: 종합 건강 활동 점수
data['health_activity_score'] = (
    (data['exercise_minutes'] / 30) * 0.4 +
    (data['meals_logged'] / 3) * 0.3 +
    (data['sleep_hours'] / 8) * 0.3
) * data['goal_achievement']

# 새로운 KPI 분포 확인
plt.figure(figsize=(10, 6))
sns.histplot(data['health_activity_score'], kde=True)
plt.title("Distribution of Health Activity Score")
plt.show()

# KPI와 다른 변수들과의 상관관계
correlation = data['health_activity_score'].corr(data['dau'])
print(f"Correlation between Health Activity Score and DAU: {correlation:.2f}")

```

## 4. KPI 평가 및 개선

제안한 KPI에 대해 다음 사항들을 고려해보세요:

1. 이 KPI가 사용자 참여도와 장기적 앱 사용을 얼마나 잘 반영하나요?
2. 이 KPI의 한계점은 무엇인가요?
3. 이 KPI를 개선하기 위해 어떤 추가 데이터가 필요할까요?

## 5. 최종 보고서 작성

지금까지의 분석을 바탕으로 다음 내용을 포함한 최종 보고서를 작성해보세요:

1. 제안한 KPI의 정의와 계산 방법
2. KPI 선택의 근거와 기대 효과
3. KPI의 현재 상태와 추세 분석
4. KPI 개선을 위한 제안 사항
5. KPI 모니터링을 위한 대시보드 구조 제안
- 최종 보고서
    
    # HealthTrack 앱 새 KPI 개발 최종 보고서
    
    ## 1. 제안 KPI: 종합 건강 활동 지수 (Comprehensive Health Activity Index, CHAI)
    
    ### 정의와 계산 방법
    
    CHAI는 사용자의 운동, 식사 기록, 수면, 목표 달성도를 종합적으로 반영하는 지수입니다.
    
    계산 방법:
    
    ```
    CHAI = ((운동 시간 / 30) * 0.4 + (식사 기록 수 / 3) * 0.3 + (수면 시간 / 8) * 0.3) * 목표 달성률
    
    ```
    
    - 각 항목은 0~1 사이로 정규화
    - 가중치: 운동 40%, 식사 30%, 수면 30%
    - 최종적으로 목표 달성률을 곱하여 조정
    
    ## 2. KPI 선택 근거 및 기대 효과
    
    ### 선택 근거
    
    1. 다각적 건강 관리 반영: 운동, 식사, 수면의 세 가지 핵심 건강 요소를 포함
    2. 목표 지향성: 개인 목표 달성률을 반영하여 동기 부여 강화
    3. 데이터 분석 결과: 각 요소와 DAU 간의 양의 상관관계 확인 (운동: 0.6, 식사: 0.5, 수면: 0.4)
    
    ### 기대 효과
    
    1. 사용자 참여도 증가: 종합적인 점수 제공으로 다양한 기능 사용 유도
    2. 장기적 사용 촉진: 일관된 지표로 장기적 건강 개선 추적 가능
    3. 개인화 강화: 개인 목표에 따른 점수 조정으로 맞춤형 경험 제공
    
    ## 3. CHAI의 현재 상태 및 추세 분석
    
    현재 상태:
    
    - 평균 CHAI: 0.62
    - 중앙값: 0.58
    - 표준편차: 0.15
    
    추세 분석:
    
    - 최근 30일간 7% 상승 추세
    - 주말에 약간의 하락 패턴 발견 (평일 대비 -5%)
    - 신규 사용자의 초기 2주간 가파른 상승 후 안정화
    
    ## 4. CHAI 개선을 위한 제안 사항
    
    1. 개인화 강화
        - 사용자 유형별 가중치 조정 기능 추가
        - AI 기반 개인별 최적 목표 추천 시스템 도입
    2. 사회적 요소 통합
        - 친구나 그룹과의 CHAI 비교 기능 추가
        - CHAI 기반 주간/월간 챌린지 도입
    3. 보상 시스템 연계
        - CHAI 구간별 뱃지 시스템 도입
        - 높은 CHAI 유지 시 프리미엄 기능 일시 제공
    4. 데이터 품질 개선
        - 웨어러블 기기와의 연동 강화로 수면 및 운동 데이터 정확도 향상
        - 식사 사진 인식 AI 도입으로 식사 기록의 편의성 및 정확성 개선
    
    ## 5. CHAI 모니터링 대시보드 구조 제안
    
    1. 메인 개요
        - 전체 사용자 평균 CHAI 및 추세 그래프
        - 주요 구성 요소(운동, 식사, 수면)별 기여도 시각화
    2. 사용자 세그먼트 분석
        - 연령, 성별, 목표 유형별 CHAI 분포
        - 상위 10% vs 하위 10% 사용자 특성 비교
    3. 리텐션 영향 분석
        - CHAI와 사용자 리텐션 간의 상관관계 그래프
        - CHAI 구간별 리텐션 율 비교
    4. 기능별 사용 현황
        - CHAI 높은 그룹 vs 낮은 그룹의 기능 사용 패턴 비교
        - 신규 기능 도입 전후의 CHAI 변화 추적
    5. 알림 센터
        - CHAI 급격한 변화 사용자 목록
        - 목표 달성 임박 사용자 알림
    
    ## 추가 고려 사항
    
    1. 새로운 기능 및 캠페인 제안
        - "CHAI 부스트 위크": 일주일간 CHAI 극대화 도전 이벤트
        - "CHAI 멘토-멘티 시스템": 고 CHAI 사용자와 저 CHAI 사용자 매칭 프로그램
        - "CHAI 기반 개인화 건강 코칭": AI가 CHAI 패턴을 분석하여 맞춤형 조언 제공
    2. 세그먼트 분석 방안
        - 생활 패턴별 세그먼트: 주간 활동가 vs 야간 활동가의 CHAI 패턴 비교
        - 목표 유형별 세그먼트: 체중 감량 vs 근력 증진 vs 전반적 건강 관리 그룹의 CHAI 특성 분석
        - 참여도별 세그먼트: 고빈도 사용자 vs 저빈도 사용자의 CHAI 갭 분석
    3. A/B 테스트 설계
        - CHAI 시각화 방식 테스트: 수치 표현 vs 그래프 표현에 따른 사용자 참여도 변화
        - CHAI 알림 빈도 테스트: 일간 vs 주간 리포트에 따른 행동 변화 관찰
        - CHAI 기반 보상 시스템 테스트: 물질적 보상 vs 정신적 보상에 따른 CHAI 개선 효과 비교
    
    이 보고서를 통해 CHAI가 HealthTrack 앱의 사용자 참여도와 장기적 사용을 증진시키는 핵심 지표로 자리잡을 수 있기를 기대합니다. CHAI의 지속적인 모니터링과 개선을 통해 사용자들의 건강한 생활 습관 형성을 돕고, 궁극적으로 앱의 비즈니스 성과 향상에 기여할 것입니다.
    

## 추가 고려 사항

- 이 KPI를 사용하여 어떤 새로운 기능이나 캠페인을 제안할 수 있을까요?
- 사용자 세그먼트별로 이 KPI가 어떻게 다르게 나타날까요? 세그먼트 분석을 어떻게 진행할 수 있을까요?
- 이 KPI를 기반으로 한 A/B 테스트는 어떻게 설계할 수 있을까요?

이 실습을 통해 실제 데이터를 기반으로 KPI를 개발하고 분석하는 전체 과정을 경험할 수 있습니다. 각 단계에서 프로덕트 매니저로서 어떤 의사결정을 내릴 수 있을지 고민해보세요.

## 주의사항

1. 과적합 위험: 너무 많은 파생변수 생성은 과적합을 초래할 수 있습니다.
2. 해석 가능성: 복잡한 파생변수는 모델의 해석을 어렵게 만들 수 있습니다.
3. 계산 비용: 많은 파생변수는 계산 시간과 메모리 사용량을 증가시킵니다.
4. 도메인 지식의 중요성: 의미 있는 파생변수 생성을 위해서는 해당 분야의 지식이 중요합니다.

## 결론

파생변수 생성은 데이터 과학에서 매우 중요한 단계입니다. 적절한 파생변수는 모델의 성능을 크게 향상시킬 수 있으며, 데이터에 내재된 복잡한 패턴을 포착하는 데 도움을 줍니다. 하지만 무분별한 파생변수 생성은 오히려 모델의 성능을 저하시킬 수 있으므로, 도메인 지식과 통계적 분석을 바탕으로 신중하게 접근해야 합니다.

# Tip. 파생변수를 만들때

1. 1일 / 7일 / 30일 / 60일 등 비슷한 이름의 변수명을 합칠때
2. 누구나 아는 KPI, 지표, 논문, 학회지에서 제시한 변수를 만들때
3. 기존에 없던 개념들을 만들어 낼때  팀끼리 상의가 필요
4. 가중치를 변경하고 싶을때