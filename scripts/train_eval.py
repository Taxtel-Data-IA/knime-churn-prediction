import json
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def fit_churn_pipeline(
    train_df: pd.DataFrame,
    target_col: str = "churn",
    id_col: str = "customer_id",
) -> GridSearchCV:
    feature_cols = [c for c in train_df.columns if c not in {target_col, id_col}]
    X_train = train_df[feature_cols]
    y_train = train_df[target_col].astype(int)

    cat_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in feature_cols if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", RandomForestClassifier(random_state=42, class_weight="balanced")),
        ]
    )

    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth": [6, 12, None],
    }

    search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="roc_auc",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search


def evaluate_churn_pipeline(
    search: GridSearchCV,
    test_df: pd.DataFrame,
    target_col: str = "churn",
    id_col: str = "customer_id",
) -> tuple[pd.DataFrame, dict]:
    feature_cols = [c for c in test_df.columns if c not in {target_col, id_col}]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col].astype(int)

    preds = search.best_estimator_.predict(X_test)
    proba = search.best_estimator_.predict_proba(X_test)[:, 1]

    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "f1_score": round(float(f1_score(y_test, preds)), 4),
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "best_params": search.best_params_,
    }

    scored = pd.DataFrame(
        {
            id_col: test_df[id_col].values if id_col in test_df.columns else range(len(test_df)),
            "churn_actual": y_test.values,
            "churn_proba": proba.round(4),
            "churn_pred": preds,
        }
    )
    return scored, metrics


if __name__ == "__main__":
    from feature_engineering import build_features
    from gen_data import generate_churn_data
    from split_dataset import split_churn_dataset

    df = build_features(generate_churn_data())
    train_df, test_df = split_churn_dataset(df)
    search = fit_churn_pipeline(train_df)
    scored, metrics = evaluate_churn_pipeline(search, test_df)

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out_dir / "predictions_test.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))
    print(f"OK: {len(scored)} prédictions -> {out_dir / 'predictions_test.csv'}")
