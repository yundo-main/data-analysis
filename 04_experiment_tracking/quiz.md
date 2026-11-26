> 핵심: 보기를 고르면 정답과 해설이 바로 표시됩니다.

> 자격증 표시는 해당 시험의 출제 영역과 관련된 주제라는 뜻입니다. 실제 출제 범위와 기출 여부는 시행처 공고를 확인하세요.

:::quiz
MLflow에서 학습률·에포크처럼 실행에 사용한 설정값을 기록하는 항목은?
- Parameter [정답]
- Metric
- Artifact
- Tag만 가능
> 설정값은 파라미터, 결과 수치는 메트릭, 파일은 아티팩트로 기록합니다.
:::

:::quiz
MLflow에서 정확도, 손실처럼 결과 수치를 에포크마다 여러 번 기록하려면?
- set_tag
- log_metric(step 지정) [정답]
- log_param
- log_artifact
> 메트릭은 step을 지정해 시간에 따른 변화를 기록할 수 있습니다.
:::

:::quiz
실험 관리 도구가 필요한 가장 큰 이유는?
- 모델을 암호화하려고
- 학습을 빠르게 하려고
- 어떤 설정으로 어떤 결과가 나왔는지 기록해 비교·재현하려고 [정답]
- 코드 길이를 줄이려고
> 기록하지 않으면 이전 결과를 비교하거나 재현할 수 없습니다.
:::

:::quiz 정처기
ORM(예: SQLAlchemy)의 역할로 알맞은 것은?
- 그래프를 그린다
- 서버를 배포한다
- 모델을 학습한다
- 객체와 DB 테이블을 매핑해 객체 방식으로 DB를 다루게 한다 [정답]
> ORM은 SQL을 직접 쓰는 대신 객체로 DB 데이터를 조작하게 해 줍니다.
:::

:::quiz 빅분기
PostgreSQL과 MongoDB를 비교한 설명으로 옳은 것은?
- PostgreSQL은 표 기반 관계형 DB, MongoDB는 문서형 NoSQL이다 [정답]
- 둘 다 문서형 DB이다
- MongoDB가 SQL 표준을 따른다
- PostgreSQL은 NoSQL이다
> PostgreSQL은 관계형(RDBMS), MongoDB는 문서형 NoSQL입니다.
:::

:::quiz
MLflow 실험 결과를 웹 화면으로 확인하는 명령은?
- mlflow stop
- mlflow ui [정답]
- mlflow clear
- mlflow run-all
> `mlflow ui`로 로컬 추적 화면을 띄워 실행들을 비교할 수 있습니다.
:::
