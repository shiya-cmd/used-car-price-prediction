"""Clean the CarDekho data, compare regression models, and save the winner."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "car_details.csv"
MODEL_DIR, REPORT_DIR = ROOT / "models", ROOT / "reports"
FEATURES = ["brand", "model", "year", "km_driven", "mileage", "engine_cc", "max_power_bhp", "seats",
            "fuel", "seller_type", "transmission", "owner"]
NUMERIC = ["year", "km_driven", "mileage", "engine_cc", "max_power_bhp", "seats"]
CATEGORICAL = ["brand", "model", "fuel", "seller_type", "transmission", "owner"]


def clean_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load and apply simple, explainable cleaning to CarDekho listings."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    # The additional specification columns already exist in this dataset.
    needed = ["name", "year", "selling_price", "km_driven", "fuel", "seller_type", "transmission", "owner",
              "mileage", "engine", "max_power", "seats"]
    df = df[needed].copy()
    df["name"] = df["name"].fillna("Unknown").astype(str).str.strip()
    tokens = df["name"].str.split()
    df["brand"] = tokens.str[0].fillna("Unknown").str.title()
    # The first two words give a useful model-family category without a huge trim vocabulary.
    df["model"] = tokens.str[:2].str.join(" ").str.title().replace("", "Unknown")
    for col in ["year", "selling_price", "km_driven", "seats"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Convert text values such as "1248 CC" and "74 bhp" to numeric features.
    for source, target in [("mileage", "mileage"), ("engine", "engine_cc"), ("max_power", "max_power_bhp")]:
        df[target] = pd.to_numeric(df[source].astype(str).str.extract(r"([-+]?\d*\.?\d+)")[0], errors="coerce")
    for col in ["fuel", "seller_type", "transmission", "owner"]:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip().str.title()
    # Missing specification values stay in the data; the pipeline imputes them.
    df = df.dropna(subset=["selling_price"])
    df = df[(df.year.between(1990, 2025)) & (df.km_driven.between(0, 1_000_000))]
    df = df[df.selling_price.between(10_000, 10_000_000)]
    return df.drop_duplicates().reset_index(drop=True)


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5))])
    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)
    df = clean_data()
    if len(df) < 50:
        raise ValueError("Not enough usable rows to train. Check data/car_details.csv.")
    X, y = df[FEATURES], df["selling_price"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    candidates = {
        "Linear Regression": (LinearRegression(), True),
        "Random Forest": (RandomForestRegressor(n_estimators=120, min_samples_leaf=2, random_state=42, n_jobs=-1), False),
        "Extra Trees": (ExtraTreesRegressor(n_estimators=120, min_samples_leaf=2, random_state=42, n_jobs=-1), False),
        "Gradient Boosting": (GradientBoostingRegressor(n_estimators=120, max_depth=3, learning_rate=0.06, random_state=42), False),
    }
    rows, fitted = [], {}
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    for name, (estimator, scale_numeric) in candidates.items():
        pipe = Pipeline([("preprocess", build_preprocessor(scale_numeric)), ("model", estimator)])
        # Select algorithms using average validation error on training data only.
        scores = cross_validate(pipe, X_train, y_train, cv=cv,
                                scoring={"mae": "neg_mean_absolute_error", "r2": "r2"},
                                n_jobs=1, return_train_score=False)
        cv_mae = float(-scores["test_mae"].mean())
        cv_r2 = float(scores["test_r2"].mean())
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({"model": name, "cv_mae": cv_mae, "cv_r2": cv_r2,
                     "mae": float(mean_absolute_error(y_test, pred)),
                     "rmse": float(np.sqrt(mean_squared_error(y_test, pred))), "r2": float(r2_score(y_test, pred))})
        fitted[name] = pipe

    results = pd.DataFrame(rows).sort_values("cv_mae").reset_index(drop=True)
    best_name = results.loc[0, "model"]
    best_model = fitted[best_name]
    prediction = best_model.predict(X_test)
    results.to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    joblib.dump(best_model, MODEL_DIR / "car_price_model.joblib")
    metadata = {"best_model": best_name, "rows_used": int(len(df)), "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)), "features": FEATURES, "cv_folds": 5,
                "selection_metric": "mean cross-validation MAE", "target_unit": "INR",
                "metrics": {"mae": float(mean_absolute_error(y_test, prediction)),
                            "rmse": float(np.sqrt(mean_squared_error(y_test, prediction))),
                            "r2": float(r2_score(y_test, prediction))}}
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metadata, indent=2))

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(df.selling_price / 100_000, bins=35, ax=axes[0], color="#78a85a")
    axes[0].set(title="Used car price distribution", xlabel="Selling price (₹ lakh)", ylabel="Listings")
    axes[1].scatter(y_test / 100_000, prediction / 100_000, alpha=.55, s=18, color="#2f7975")
    max_value = max(y_test.max(), prediction.max()) / 100_000
    axes[1].plot([0, max_value], [0, max_value], "--", color="#d3814c")
    axes[1].set(title=f"Actual vs predicted · {best_name}", xlabel="Actual (₹ lakh)", ylabel="Predicted (₹ lakh)")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "training_results.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Usable rows: {len(df):,}\n")
    print("Model comparison (selection uses mean 5-fold CV MAE; lower is better):")
    print(results.to_string(index=False, formatters={"cv_mae": "₹{:,.0f}".format, "cv_r2": "{:.3f}".format,
                                                       "mae": "₹{:,.0f}".format, "rmse": "₹{:,.0f}".format,
                                                       "r2": "{:.3f}".format}))
    print(f"\nSaved winning model: {best_name} → models/car_price_model.joblib")
    print("Saved metrics and charts under models/ and reports/.")


if __name__ == "__main__":
    main()
