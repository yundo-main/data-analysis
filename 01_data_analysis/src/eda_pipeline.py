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
