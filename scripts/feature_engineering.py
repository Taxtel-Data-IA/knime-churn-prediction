from pathlib import Path
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    tenure_safe = out["tenure_months"].clip(lower=1)
    out["estimated_total_spend"] = (tenure_safe * out["monthly_charges"]).round(2)
    out["tickets_per_year"] = (out["support_tickets"] / (tenure_safe / 12.0)).round(3)
    out["is_month_to_month"] = (out["contract_type"] == "Month-to-month").astype(int)
    out["high_ticket_flag"] = (out["support_tickets"] >= 3).astype(int)
    out["tenure_segment"] = pd.cut(
        out["tenure_months"],
        bins=[0, 12, 36, 120],
        labels=["0-12m", "13-36m", "37m+"],
    ).astype(str)

    return out


if __name__ == "__main__":
    from gen_data import generate_churn_data

    raw = generate_churn_data()
    fe = build_features(raw)
    out_path = Path("outputs/fe_preview.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fe.to_csv(out_path, index=False)

    print(f"OK: {fe.shape[0]} lignes, {fe.shape[1]} colonnes -> {out_path}")
    print("Nouvelles colonnes:", [c for c in fe.columns if c not in raw.columns])
