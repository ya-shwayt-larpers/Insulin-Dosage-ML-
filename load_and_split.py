r"""
Deterministic, zero-leakage 70/10/20 patient-grouped data loader & splitter.

Quickstart (change ONLY DATA_PATH):
    from load_and_split import load_and_split
    DATA_PATH = r"D:\ML FOR ANIGRAVITY\features_final.csv"
    (X_train, y_train, g_train), (X_val, y_val, g_val), (X_test, y_test, g_test) = load_and_split(DATA_PATH)
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# Single configurable path (edit this line, set $DATA_PATH, or pass --data-path)
DATA_PATH = os.environ.get("DATA_PATH", "features_final.csv")

FORBIDDEN_COLS = {
    "insulin", "basal", "bolus", "id", "date", "date_dt", "timestamp", "is_test",
    "subject_split_across_traintest", "split", "age", "gender", "sex", "height",
    "weight", "ethnicity", "is_pregnant", "age_of_diagnosis", "misc_notes",
    "cgm_device", "insulin_delivery_algorithm", "insulin_delivery_device",
    "insulin_delivery_modality", "source_file", "bolus_class", "target", "y",
}
FORBIDDEN_SUBSTRS = ("insulin", "basal", "is_test", "gender", "ethnicity")


def _stratified_group_take(df, target_col, group_col, frac, seed):
    """Deterministically pull ~frac of rows as whole patient groups via StratifiedGroupKFold."""
    n_splits = int(np.clip(round(1.0 / frac), 2, df[group_col].nunique()))
    tr_idx, take_idx = next(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
                            .split(df, df[target_col], groups=df[group_col]))
    return df.iloc[tr_idx], df.iloc[take_idx]


def load_and_split(
    data_path=None, target_col=None, group_col="id", ratios=(0.70, 0.10, 0.20),
    seed=42, respect_locked_holdout=True, save_splits=False, output_dir="splits", verbose=True,
):
    """Return ((X_train, y_train, g_train), (X_val, y_val, g_val), (X_test, y_test, g_test))."""
    path = Path(data_path or os.environ.get("DATA_PATH", DATA_PATH)).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: '{path}' (CWD: {Path.cwd()}). "
            f"Set DATA_PATH, pass --data-path, or edit DATA_PATH in {Path(__file__).name}."
        )
    if not np.isclose(sum(ratios), 1.0) or any(r <= 0 for r in ratios):
        raise ValueError(f"ratios must be positive and sum to 1.0, got {ratios}")

    df = pd.read_parquet(path) if path.suffix.lower() in (".parquet", ".pq") else pd.read_csv(path, low_memory=False)
    meta_path = path.parent / "final_features.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    target_col = target_col or meta.get("target_column", "bolus_class")
    feature_cols = list(meta["feature_columns"]) if "feature_columns" in meta else [
        c for c in df.columns if c not in (FORBIDDEN_COLS | {target_col, group_col})
    ]

    # Strict column & numerical hygiene assertions on X
    X_all = df[feature_cols]
    bad_cols = sorted(set(X_all.columns) & (FORBIDDEN_COLS | {target_col, group_col}))
    bad_subs = [c for c in X_all.columns if any(s in c.lower() for s in FORBIDDEN_SUBSTRS)]
    assert not bad_cols and not bad_subs, f"LEAKAGE: forbidden columns in X: {bad_cols + bad_subs}"
    assert np.isfinite(X_all.fillna(0.0).to_numpy(dtype=float)).all(), "HYGIENE: inf/-inf found in X."

    # Lock holdout patients from final_features.json and/or CSV split=='holdout'
    locked_ids = set(meta.get("holdout_patient_ids", []))
    if "split" in df.columns:
        locked_ids |= set(df.loc[df["split"].astype(str).str.lower() == "holdout", group_col].unique())
    if locked_ids and not respect_locked_holdout:
        raise ValueError(f"LEAKAGE GUARD: Refusing to re-open locked holdout patients {sorted(locked_ids)}.")

    # Patient-grouped 70/10/20 split keeping locked_ids strictly in Test
    test_ids = set(locked_ids) & set(df[group_col].unique())
    free_df = df[~df[group_col].isin(test_ids)]
    need_test_rows = max(0.0, ratios[2] * len(df) - (len(df) - len(free_df)))
    if need_test_rows > 0 and free_df[group_col].nunique() >= 3:
        free_df, extra_test = _stratified_group_take(free_df, target_col, group_col, need_test_rows / len(free_df), seed)
        test_ids |= set(extra_test[group_col].unique())

    train_df, val_df = _stratified_group_take(free_df, target_col, group_col, ratios[1] / (ratios[0] + ratios[1]), seed)
    train_ids, val_ids = set(train_df[group_col].unique()), set(val_df[group_col].unique())

    # Hard zero-overlap & locked-holdout isolation assertions
    assert not (train_ids & val_ids) and not (train_ids & test_ids) and not (val_ids & test_ids), "LEAKAGE: patient overlap!"
    assert locked_ids.issubset(test_ids) and not (locked_ids & (train_ids | val_ids)), "LEAKAGE: holdout escaped Test!"

    def _slice(pids):
        m = df[group_col].isin(pids)
        return X_all.loc[m].reset_index(drop=True), df.loc[m, target_col].reset_index(drop=True), df.loc[m, group_col].reset_index(drop=True)

    splits = (_slice(train_ids), _slice(val_ids), _slice(test_ids))
    if save_splits:
        out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
        for name, (Xs, ys, gs) in zip(("train", "val", "test"), splits):
            tbl = pd.concat([gs.rename(group_col), ys.rename(target_col), Xs], axis=1)
            try: tbl.to_parquet(out / f"{name}.parquet", index=False)
            except ImportError: tbl.to_csv(out / f"{name}.csv", index=False)

    if verbose:
        print(f"Loaded: {path} | Overlap=0 | Forbidden=0 | inf=0 | Locked holdout={sorted(locked_ids)}")
        for name, (Xs, ys, gs) in zip(("Train", "Val", "Test"), splits):
            counts = {k: int(v) for k, v in ys.value_counts().items()}
            print(f"  {name:5s}: X={Xs.shape} ({len(Xs)/len(df):.1%}) | patients={gs.nunique():2d} {sorted(gs.unique().tolist())} | {counts}")
    return splits


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Deterministic zero-leakage 70/10/20 patient-grouped split.")
    p.add_argument("--data-path", default=None, help="Path to features_final.csv")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-splits", action="store_true", help="Export train/val/test to splits/")
    args = p.parse_args()
    load_and_split(data_path=args.data_path, seed=args.seed, save_splits=args.save_splits)
