from pathlib import Path
import json
import pandas as pd


def compute_eda_summary(df: pd.DataFrame, target_col: str = "churn") -> tuple[pd.DataFrame, dict]:
    summary = {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_customers": int(df["customer_id"].duplicated().sum()) if "customer_id" in df.columns else 0,
        "churn_rate": round(float(df[target_col].mean()), 4) if target_col in df.columns else None,
    }

    rows = []
    for col in df.columns:
        s = df[col]
        row = {
            "column": col,
            "dtype": str(s.dtype),
            "missing_count": int(s.isna().sum()),
            "missing_pct": round(float(s.isna().mean() * 100), 2),
            "n_unique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s):
            row["mean"] = round(float(s.mean()), 3)
            row["std"] = round(float(s.std()), 3)
            row["min"] = round(float(s.min()), 3)
            row["max"] = round(float(s.max()), 3)
        else:
            row["mean"] = None
            row["std"] = None
            row["min"] = None
            row["max"] = None
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    return summary_df, summary


if __name__ == "__main__":
    from gen_data import generate_churn_data

    df = generate_churn_data()
    summary_df, summary = compute_eda_summary(df)

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_dir / "eda_columns.csv", index=False)
    (out_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(summary_df[["column", "dtype", "missing_count", "n_unique", "mean"]].to_string(index=False))
