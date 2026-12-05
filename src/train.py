"""Train, compare and save house price models.

Usage:
    python -m src.train
    python -m src.train --synthetic      # offline smoke test with fake data
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import TARGET, add_features, load_data

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def get_models(seed: int = 42) -> dict:
    models = {
        "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, n_jobs=-1, random_state=seed),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.08, random_state=seed),
    }
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=-1)
    except ImportError:
        print("xgboost not installed - skipping XGBoost (pip install xgboost)")
    return models


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "MAE": float(mean_absolute_error(y, pred)),
        "R2": float(r2_score(y, pred)),
    }


def main(synthetic: bool = False) -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    print("Loading data...")
    df = load_data(synthetic=synthetic)
    print(f"  {df.shape[0]} rows, {df.shape[1]} columns")

    X = add_features(df.drop(columns=[TARGET]))
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    results, fitted = {}, {}
    for name, model in get_models().items():
        print(f"Training {name}...")
        cv_r2 = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
        model.fit(X_train, y_train)
        metrics = evaluate(model, X_test, y_test)
        metrics["CV_R2_mean"] = float(cv_r2.mean())
        results[name] = metrics
        fitted[name] = model
        print("  " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))

    results_df = pd.DataFrame(results).T.sort_values("RMSE")
    print("\nModel comparison (test set; target unit = $100k):")
    print(results_df.round(3))
    results_df.to_csv(REPORTS_DIR / "model_comparison.csv")

    best_name = results_df.index[0]
    best = fitted[best_name]
    print(f"\nBest model: {best_name}")

    joblib.dump({"model": best, "features": list(X.columns), "name": best_name,
                 "metrics": results[best_name]}, MODELS_DIR / "best_model.joblib")
    with open(REPORTS_DIR / "metrics.json", "w") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2)

    # --- Plots ---
    # 1. Model comparison
    fig, ax = plt.subplots(figsize=(7, 4))
    results_df["RMSE"].plot.barh(ax=ax, color="steelblue")
    ax.set_xlabel("RMSE (lower is better, $100k)")
    ax.set_title("Model comparison")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "model_comparison.png", dpi=130)
    plt.close(fig)

    # 2. Predicted vs actual
    pred = best.predict(X_test)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y_test, pred, s=6, alpha=0.4)
    lim = [0, max(y_test.max(), pred.max())]
    ax.plot(lim, lim, "r--")
    ax.set_xlabel("Actual ($100k)")
    ax.set_ylabel("Predicted ($100k)")
    ax.set_title(f"{best_name}: predicted vs actual")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "predicted_vs_actual.png", dpi=130)
    plt.close(fig)

    # 3. Permutation feature importance (works for any model)
    sample = X_test.sample(min(1000, len(X_test)), random_state=0)
    imp = permutation_importance(best, sample, y_test.loc[sample.index],
                                 n_repeats=5, random_state=0, n_jobs=-1)
    imp_s = pd.Series(imp.importances_mean, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    imp_s.plot.barh(ax=ax, color="darkorange")
    ax.set_title("Permutation feature importance")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "feature_importance.png", dpi=130)
    plt.close(fig)

    print(f"\nSaved model to {MODELS_DIR / 'best_model.joblib'}")
    print(f"Saved reports to {REPORTS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic", action="store_true",
                        help="use fake data (offline smoke test)")
    args = parser.parse_args()
    main(synthetic=args.synthetic)
