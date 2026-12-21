from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


def split_churn_dataset(
    df: pd.DataFrame,
    target_col: str = "churn",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[target_col].astype(int),
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


if __name__ == "__main__":
    from feature_engineering import build_features
    from gen_data import generate_churn_data

    df = build_features(generate_churn_data())
    train_df, test_df = split_churn_dataset(df)

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_dir / "train_preview.csv", index=False)
    test_df.to_csv(out_dir / "test_preview.csv", index=False)

    print(
        f"OK: train={len(train_df)} (churn={train_df['churn'].mean():.2%}), "
        f"test={len(test_df)} (churn={test_df['churn'].mean():.2%})"
    )
