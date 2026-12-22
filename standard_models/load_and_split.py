r"""
Standard Models Data Loader & Splitter (LogisticRegression, SVM, KNN, MLP / Neural Networks).
Produces the EXACT SAME patient-grouped 70/10/20 split as `tree_models/load_and_split.py`,
and automatically fits SimpleImputer(median) + StandardScaler STRICTLY on X_train only (0 NaNs, 0 leakage).

Quickstart (change ONLY DATA_PATH if needed):
    from load_and_split import load_and_split
    (X_train, y_train, _), (X_val, y_val, _), _ = load_and_split("new data.csv")
"""
import argparse, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

# Single configurable path (edit this line, set $DATA_PATH, or pass --data-path)
DATA_PATH = os.environ.get("DATA_PATH", str(Path(__file__).parent / "new data.csv"))

FORBIDDEN_COLS = {
    "insulin", "basal", "bolus", "id", "date", "date_dt", "timestamp", "is_test",
    "subject_split_across_traintest", "split", "age", "gender", "sex", "height",
    "weight", "ethnicity", "is_pregnant", "age_of_diagnosis", "misc_notes",
    "bolus_class", "target", "y",
}
FORBIDDEN_SUBSTRS = ("insulin", "basal", "is_test", "gender", "ethnicity")


def _stratified_group_take(df, target_col, group_col, frac, seed):
    n_splits = int(np.clip(round(1.0 / frac), 2, df[group_col].nunique()))
    tr_idx, take_idx = next(
        StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        .split(df, df[target_col], groups=df[group_col])
    )
    return df.iloc[tr_idx], df.iloc[take_idx]


def load_and_split(
    data_path=None, target_col="bolus_class", group_col="id",
    ratios=(0.70, 0.10, 0.20), seed=42, verbose=True,
):
    """Return ((X_train, y_train, g_train), (X_val, y_val, g_val), (X_test, y_test, g_test)) imputed & scaled on Train only."""
    path = Path(data_path or os.environ.get("DATA_PATH", DATA_PATH)).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: '{path}'. Pass --data-path or edit DATA_PATH in {Path(__file__).name}.")

    df = pd.read_csv(path, low_memory=False)
    feature_cols = [c for c in df.columns if c not in (FORBIDDEN_COLS | {target_col, group_col})]
    X_all = df[feature_cols]

    # Strict leakage & hygiene assertions
    assert not any(any(s in c.lower() for s in FORBIDDEN_SUBSTRS) for c in X_all.columns), "LEAKAGE: forbidden column in X!"
    assert np.isfinite(X_all.fillna(0.0).to_numpy(dtype=float)).all(), "HYGIENE: inf/-inf found in X!"

    # Lock holdout patients strictly inside Test
    locked_ids = set(df.loc[df["split"].astype(str).str.lower() == "holdout", group_col].unique()) if "split" in df.columns else set()
    test_ids = set(locked_ids)
    free_df = df[~df[group_col].isin(test_ids)]
    need_test = max(0.0, ratios[2] * len(df) - (len(df) - len(free_df)))
    if need_test > 0 and free_df[group_col].nunique() >= 3:
        free_df, extra_test = _stratified_group_take(free_df, target_col, group_col, need_test / len(free_df), seed)
        test_ids |= set(extra_test[group_col].unique())

    train_df, val_df = _stratified_group_take(free_df, target_col, group_col, ratios[1] / (ratios[0] + ratios[1]), seed)
    train_ids, val_ids = set(train_df[group_col].unique()), set(val_df[group_col].unique())

    assert not (train_ids & val_ids) and not (train_ids & test_ids) and not (val_ids & test_ids), "LEAKAGE: patient overlap!"
    assert locked_ids.issubset(test_ids), "LEAKAGE: holdout escaped Test!"

    def _raw_slice(pids):
        m = df[group_col].isin(pids)
        return X_all.loc[m].reset_index(drop=True), df.loc[m, target_col].reset_index(drop=True), df.loc[m, group_col].reset_index(drop=True)

    (X_tr, y_tr, g_tr), (X_va, y_va, g_va), (X_te, y_te, g_te) = _raw_slice(train_ids), _raw_slice(val_ids), _raw_slice(test_ids)

    # Fit imputer + scaler STRICTLY on X_train only (zero leakage into Val/Test)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_tr = pd.DataFrame(scaler.fit_transform(imputer.fit_transform(X_tr)), columns=feature_cols)
    X_va = pd.DataFrame(scaler.transform(imputer.transform(X_va)), columns=feature_cols)
    X_te = pd.DataFrame(scaler.transform(imputer.transform(X_te)), columns=feature_cols)

    assert not X_tr.isna().any().any() and not X_va.isna().any().any() and not X_te.isna().any().any(), "NaNs remain!"

    splits = ((X_tr, y_tr, g_tr), (X_va, y_va, g_va), (X_te, y_te, g_te))
    if verbose:
        print(f"[STANDARD MODELS] Loaded: {path.name} | Imputed+Scaled on Train only | NaNs=0 | Overlap=0 | Locked holdout={sorted(locked_ids)}")
        for name, (Xs, ys, gs) in zip(("Train", "Val", "Test"), splits):
            print(f"  {name:5s}: X={Xs.shape} ({len(Xs)/len(df):.1%}) | patients={gs.nunique():2d} {sorted(gs.unique().tolist())}")
    return splits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Standard-models zero-leakage 70/10/20 splitter (imputed & scaled).")
    p.add_argument("--data-path", default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    load_and_split(data_path=args.data_path, seed=args.seed)
