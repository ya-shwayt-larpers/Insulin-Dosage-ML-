r"""
Tree Models Data Loader & Splitter (DecisionTree, RandomForest, HistGradientBoosting, XGBoost, LightGBM).
Returns unscaled features with native NaNs intact — deterministic 70/10/20 patient-grouped split, zero leakage.

Quickstart (change ONLY DATA_PATH if needed):
    from load_and_split import load_and_split
    (X_train, y_train, _), (X_val, y_val, _), _ = load_and_split("new data.csv")
"""
import argparse, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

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
    """Return ((X_train, y_train, g_train), (X_val, y_val, g_val), (X_test, y_test, g_test)) for TREE models."""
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

    def _slice(pids):
        m = df[group_col].isin(pids)
        return X_all.loc[m].reset_index(drop=True), df.loc[m, target_col].reset_index(drop=True), df.loc[m, group_col].reset_index(drop=True)

    splits = (_slice(train_ids), _slice(val_ids), _slice(test_ids))
    if verbose:
        print(f"[TREE MODELS] Loaded: {path.name} | Overlap=0 | Forbidden=0 | inf=0 | Locked holdout={sorted(locked_ids)}")
        for name, (Xs, ys, gs) in zip(("Train", "Val", "Test"), splits):
            print(f"  {name:5s}: X={Xs.shape} ({len(Xs)/len(df):.1%}) | patients={gs.nunique():2d} {sorted(gs.unique().tolist())}")
    return splits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Tree-models zero-leakage 70/10/20 splitter.")
    p.add_argument("--data-path", default=None)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    load_and_split(data_path=args.data_path, seed=args.seed)
