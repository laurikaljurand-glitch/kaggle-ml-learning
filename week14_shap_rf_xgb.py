"""Week 14 SHAP: Random Forest and XGBoost churn explanations.
Run: python week14_shap_rf_xgb.py [--csv path/to/churn.csv] [--out output_dir]
If --csv is omitted, use reproducible synthetic ride-hailing data.
RF SHAP units: probability. XGBoost SHAP units: raw log-odds.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
import shap

SEED = 42

def demo_data(n=2000):
    rng = np.random.default_rng(SEED)
    df = pd.DataFrame({
        "city": rng.choice(["Tallinn", "Riga", "Vilnius", "Warsaw"], n),
        "tenure_months": rng.integers(1, 49, n),
        "trips_last_30d": rng.poisson(7, n),
        "days_since_last_trip": rng.integers(0, 61, n),
        "avg_fare_eur": rng.normal(12, 3, n).clip(3).round(2),
        "cancel_rate_90d": rng.beta(1.5, 8, n).round(3),
        "support_contacts_90d": rng.poisson(.7, n),
        "avg_pickup_eta_min": rng.normal(6.5, 2, n).clip(1).round(1),
        "payment_type": rng.choice(["card", "cash", "wallet"], n),
    })
    logit = (-2.5 + .075 * df.days_since_last_trip - .18 * df.trips_last_30d
             + 1.8 * df.cancel_rate_90d + .14 * df.support_contacts_90d
             + .08 * (df.avg_pickup_eta_min - 6)
             + .45 * (df.payment_type == "cash") - .01 * df.tenure_months)
    df["churned"] = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return df

def prepare(csv_path):
    df = pd.read_csv(csv_path) if csv_path else demo_data()
    aliases = {str(c).lower(): c for c in df.columns}
    target = next((aliases[t] for t in ("churned", "churn", "is_churned", "target")
                   if t in aliases), None)
    if target is None:
        raise ValueError("Expected a binary churned/churn/is_churned/target column")
    y = df[target]
    if not pd.api.types.is_numeric_dtype(y):
        mapping = {"yes": 1, "y": 1, "true": 1, "churned": 1, "churn": 1,
                   "no": 0, "n": 0, "false": 0, "active": 0, "retained": 0,
                   "0": 0, "1": 1}
        y = y.astype(str).str.strip().str.lower().map(mapping)
    if y.isna().any() or not set(y.unique()) <= {0, 1}:
        raise ValueError("Target must contain only non-null 0/1 values")
    drop = [c for c in df if c == target or c.lower() == "id"
            or c.lower().endswith("_id")
            or c.lower() in {"churn_date", "account_closed", "deactivated_at",
                             "days_after_churn"}]
    X = df.drop(columns=drop).replace([np.inf, -np.inf], np.nan)
    return train_test_split(X, y.astype(int), test_size=.2, stratify=y, random_state=SEED)

def encode(train, test):
    train, test = train.copy(), test.copy()
    numeric = train.select_dtypes(include="number").columns
    for col in numeric:
        median = train[col].median()
        median = 0 if pd.isna(median) else median
        train[col] = train[col].fillna(median)
        test[col] = test[col].fillna(median)
    for col in train.columns.difference(numeric):
        mode = train[col].mode(dropna=True)
        fill = mode.iloc[0] if len(mode) else "Unknown"
        train[col] = train[col].fillna(fill).astype(str)
        test[col] = test[col].fillna(fill).astype(str)
    a = pd.get_dummies(train, dtype=float)
    b = pd.get_dummies(test, dtype=float).reindex(columns=a.columns, fill_value=0)
    return a.astype(float), b.astype(float)

def explain(name, model, X_test, output_dir):
    # Tree-path-dependent reference: RF outputs class probabilities,
    # XGBoost outputs raw margins/log-odds. Do not compare scales directly.
    exp = shap.TreeExplainer(model)(X_test.iloc[:min(120, len(X_test))])
    if exp.values.ndim == 3:
        exp = exp[..., 1]  # Positive class = churn.
    reconstructed = np.asarray(exp.base_values) + np.asarray(exp.values).sum(axis=1)
    if name == "random_forest":
        predictions = model.predict_proba(X_test.iloc[:len(exp.values)])[:, 1]
        scale = "probability"
    else:
        predictions = model.predict(X_test.iloc[:len(exp.values)], output_margin=True)
        scale = "log_odds"
    err = float(np.max(np.abs(reconstructed - predictions)))
    assert err < 1e-4, f"{name}: SHAP additivity error {err:.8f}"
    for kind in ("waterfall", "beeswarm", "bar"):
        plt.close("all")
        if kind == "waterfall":
            shap.plots.waterfall(exp[0], max_display=12, show=False)
        elif kind == "beeswarm":
            shap.plots.beeswarm(exp, max_display=12, show=False)
        else:
            shap.plots.bar(exp, max_display=12, show=False)
        plt.gcf().savefig(output_dir / f"{name}_{kind}.png",
                          bbox_inches="tight", dpi=130)
        plt.close("all")
    importance = pd.Series(np.abs(exp.values).mean(axis=0),
                           index=X_test.columns,
                           name=f"mean_absolute_shap_{scale}").sort_values(ascending=False)
    importance.to_csv(output_dir / f"{name}_global_importance.csv")
    return {"output_scale": scale, "explained_rows": len(exp.values),
            "max_additivity_error": err,
            "top_features": importance.head(5).to_dict()}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=None)
    parser.add_argument("--out", default="week14_shap_outputs")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train, test, ytrain, ytest = prepare(args.csv)
    a, b = encode(train, test)
    models = {
        "random_forest": RandomForestClassifier(n_estimators=80, max_depth=6,
                         min_samples_leaf=5, random_state=SEED, n_jobs=-1),
        "xgboost": XGBClassifier(n_estimators=90, max_depth=3,
                         learning_rate=.08, subsample=.9,
                         random_state=SEED, eval_metric="logloss", n_jobs=2),
    }
    results = {"source": args.csv or "synthetic_demo",
               "train_rows": len(a), "test_rows": len(b)}
    for name, model in models.items():
        model.fit(a, ytrain)
        report = explain(name, model, b, out)
        report["test_roc_auc"] = float(roc_auc_score(ytest, model.predict_proba(b)[:, 1]))
        results[name] = report
        print(f"{name}: test ROC AUC={report['test_roc_auc']:.3f}; "
              f"max SHAP additivity error={report['max_additivity_error']:.2g}")
    (out / "run_report.json").write_text(json.dumps(results, indent=2))
    print("Saved SHAP outputs to", out.resolve())

if __name__ == "__main__":
    main()
