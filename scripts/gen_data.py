from pathlib import Path
import numpy as np
import pandas as pd


def generate_churn_data(n_rows: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure_months = rng.integers(1, 73, size=n_rows)
    monthly_charges = np.round(rng.uniform(20.0, 120.0, size=n_rows), 2)
    support_tickets = rng.poisson(lam=1.2, size=n_rows)
    contract_type = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_rows,
        p=[0.55, 0.25, 0.20],
    )

    logit = (
        -1.4
        - 0.03 * tenure_months
        + 0.015 * monthly_charges
        + 0.35 * support_tickets
        + np.where(contract_type == "Month-to-month", 1.1, -0.6)
    )
    prob_churn = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, prob_churn)

    return pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(n_rows)],
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "support_tickets": support_tickets,
            "contract_type": contract_type,
            "churn": churn,
        }
    )


if __name__ == "__main__":
    out_path = Path("outputs/raw_preview.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_churn_data()
    df.to_csv(out_path, index=False)
    print(f"OK: {len(df)} lignes, taux churn={df['churn'].mean():.2%} -> {out_path}")
