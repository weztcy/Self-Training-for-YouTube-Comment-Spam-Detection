"""Dataset loading, SHA-256 verification, EDA, duplicate audit, LOVO splits, and U quarantine."""

import csv
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedShuffleSplit

from src.config import (
    DATASET_DIR,
    EXPECTED_SHA256,
    LABEL_BUDGETS,
    NEAR_DUP_COSINE_THRESHOLD,
    PROCESSED_DIR,
    REQUIRED_COLUMNS,
    SEEDS,
    VIDEO_DISPLAY_NAMES,
)
from src.features import (
    clean_raw_text,
    contains_url,
    mask_for_display,
    normalize_exact,
    normalize_for_dedup,
    preprocess_for_model,
)


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_load_datasets(
    dataset_dir: Path = DATASET_DIR,
    expected_sha256: Optional[Dict[str, str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Verify SHA-256 hashes (when provided) and load all CSVs with quote/multiline support."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    csv_files = sorted(dataset_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in: {dataset_dir}")

    sha_map = EXPECTED_SHA256 if expected_sha256 is None else expected_sha256
    manifest_rows = []
    frames = []

    for csv_path in csv_files:
        actual_sha = compute_sha256(csv_path)
        expected_sha = sha_map.get(csv_path.name)
        sha_match = (actual_sha.lower() == expected_sha.lower()) if expected_sha else True
        if expected_sha and not sha_match:
            raise ValueError(
                f"SHA-256 mismatch for {csv_path.name}: expected {expected_sha}, got {actual_sha}"
            )

        try:
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames is None:
                    raise ValueError(f"Empty CSV header in {csv_path.name}")
                missing_cols = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
                if missing_cols:
                    raise ValueError(
                        f"Missing required columns {missing_cols} in {csv_path.name}"
                    )
                rows = list(reader)
        except UnicodeDecodeError as exc:
            raise UnicodeDecodeError(
                exc.encoding, exc.object, exc.start, exc.end,
                f"UTF-8 decode failed for {csv_path.name}: {exc.reason}"
            ) from exc

        df_file = pd.DataFrame(rows)
        if df_file.empty:
            raise ValueError(f"CSV file contains 0 records: {csv_path.name}")

        try:
            df_file["CLASS"] = df_file["CLASS"].astype(int)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid CLASS values in {csv_path.name}") from exc

        invalid_labels = set(df_file["CLASS"].unique()) - {0, 1}
        if invalid_labels:
            raise ValueError(f"Unexpected CLASS labels {invalid_labels} in {csv_path.name}")

        video_id = csv_path.stem
        df_file["video_id"] = video_id
        df_file["source_file"] = csv_path.name
        df_file["row_in_file"] = np.arange(len(df_file))
        df_file["record_id"] = [f"{video_id}__{idx:04d}" for idx in range(len(df_file))]

        manifest_rows.append(
            {
                "file": csv_path.name,
                "video_id": video_id,
                "display_name": VIDEO_DISPLAY_NAMES.get(video_id, video_id),
                "records": int(len(df_file)),
                "spam_count": int((df_file["CLASS"] == 1).sum()),
                "nonspam_count": int((df_file["CLASS"] == 0).sum()),
                "sha256": actual_sha,
                "sha256_verified": bool(sha_match),
            }
        )
        frames.append(df_file)

    combined = pd.concat(frames, ignore_index=True)
    manifest_df = pd.DataFrame(manifest_rows)
    return combined, manifest_df


def assign_duplicate_groups(
    df: pd.DataFrame, cosine_threshold: float = NEAR_DUP_COSINE_THRESHOLD
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Identify normalized exact and near-duplicate groups across the corpus."""
    work = df.copy()
    work["content_clean"] = work["CONTENT"].map(clean_raw_text)
    work["content_model"] = work["CONTENT"].map(preprocess_for_model)
    work["content_masked"] = work["CONTENT"].map(mask_for_display)
    work["norm_exact"] = work["CONTENT"].map(normalize_exact)
    work["norm_dedup"] = work["CONTENT"].map(normalize_for_dedup)
    work["char_len"] = work["content_clean"].str.len()
    work["word_len"] = work["content_clean"].str.split().str.len()
    work["has_url"] = work["CONTENT"].map(contains_url)
    work["is_empty"] = work["content_clean"].str.len() == 0

    uniq = work[["norm_dedup"]].drop_duplicates().reset_index(drop=True)
    if len(uniq) > 1:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
        mat = vec.fit_transform(uniq["norm_dedup"])
        sim = cosine_similarity(mat)
        adj = (sim >= cosine_threshold).astype(int)
        _, comp_labels = connected_components(adj, directed=False)
    else:
        comp_labels = np.zeros(len(uniq), dtype=int)

    uniq["dup_group_id"] = comp_labels
    group_map = dict(zip(uniq["norm_dedup"], uniq["dup_group_id"]))
    work["dup_group_id"] = work["norm_dedup"].map(group_map)

    dup_summary = (
        work.groupby("dup_group_id")
        .agg(
            group_size=("record_id", "count"),
            n_videos=("video_id", "nunique"),
            n_classes=("CLASS", "nunique"),
            videos=("video_id", lambda s: ",".join(sorted(set(s)))),
            classes=("CLASS", lambda s: ",".join(map(str, sorted(set(s))))),
            sample_masked=("content_masked", "first"),
        )
        .reset_index()
    )
    dup_multi = dup_summary[dup_summary["group_size"] > 1].sort_values(
        ["group_size", "n_videos"], ascending=False
    )
    return work, dup_multi


def compute_eda_summary(
    df: pd.DataFrame, manifest_df: pd.DataFrame, dup_multi: pd.DataFrame
) -> Dict:
    """Compute comprehensive EDA summary dictionary."""
    per_video = []
    for vid, grp in df.groupby("video_id"):
        per_video.append(
            {
                "video_id": vid,
                "display_name": VIDEO_DISPLAY_NAMES.get(vid, vid),
                "total": int(len(grp)),
                "spam": int((grp["CLASS"] == 1).sum()),
                "nonspam": int((grp["CLASS"] == 0).sum()),
                "spam_pct": round(float((grp["CLASS"] == 1).mean() * 100), 2),
                "url_pct": round(float(grp["has_url"].mean() * 100), 2),
                "url_spam_pct": round(float(grp.loc[grp["CLASS"] == 1, "has_url"].mean() * 100), 2),
                "url_nonspam_pct": round(float(grp.loc[grp["CLASS"] == 0, "has_url"].mean() * 100), 2),
                "char_len_mean": round(float(grp["char_len"].mean()), 2),
                "char_len_median": float(grp["char_len"].median()),
                "char_len_p95": float(grp["char_len"].quantile(0.95)),
                "empty_count": int(grp["is_empty"].sum()),
            }
        )

    return {
        "total_records": int(len(df)),
        "spam_total": int((df["CLASS"] == 1).sum()),
        "nonspam_total": int((df["CLASS"] == 0).sum()),
        "null_counts": {col: int(df[col].isna().sum() + (df[col].astype(str).str.strip() == "").sum()) for col in REQUIRED_COLUMNS},
        "empty_content_after_clean": int(df["is_empty"].sum()),
        "unique_raw_content": int(df["CONTENT"].nunique()),
        "unique_norm_exact": int(df["norm_exact"].nunique()),
        "unique_dup_groups": int(df["dup_group_id"].nunique()),
        "multi_row_dup_groups": int(len(dup_multi)),
        "multi_row_dup_records": int(dup_multi["group_size"].sum()) if not dup_multi.empty else 0,
        "cross_video_dup_groups": int((dup_multi["n_videos"] > 1).sum()) if not dup_multi.empty else 0,
        "conflicting_label_dup_groups": int((dup_multi["n_classes"] > 1).sum()) if not dup_multi.empty else 0,
        "url_total_count": int(df["has_url"].sum()),
        "url_in_spam": int(df.loc[df["CLASS"] == 1, "has_url"].sum()),
        "url_in_nonspam": int(df.loc[df["CLASS"] == 0, "has_url"].sum()),
        "char_len_overall": {
            "min": int(df["char_len"].min()),
            "median": float(df["char_len"].median()),
            "mean": round(float(df["char_len"].mean()), 2),
            "p95": float(df["char_len"].quantile(0.95)),
            "max": int(df["char_len"].max()),
        },
        "files_manifest": manifest_df.to_dict(orient="records"),
        "per_video": per_video,
    }


def build_lovo_folds_and_budgets(
    df: pd.DataFrame,
    seeds: List[int] = SEEDS,
    budgets: List[float] = LABEL_BUDGETS,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build 5 leave-one-video-out folds with fixed rotation, leakage audit (test > val > train),
    working-set deduplication in train_pool, stratified budgets (10%, 20%), and quarantined U labels.
    """
    videos = sorted(df["video_id"].unique())
    n_videos = len(videos)
    if n_videos < 3:
        raise ValueError(f"Need at least 3 videos for train/val/test rotation, got {n_videos}")

    reconciliation_rows = []
    fold_split_rows = []
    budget_rows = []
    u_pool_text_rows = []
    u_quarantine_rows = []

    for fold_idx, test_vid in enumerate(videos):
        val_vid = videos[(fold_idx + 1) % n_videos]
        train_vids = [v for v in videos if v not in (test_vid, val_vid)]

        raw_test = df[df["video_id"] == test_vid].copy()
        raw_val = df[df["video_id"] == val_vid].copy()
        raw_train = df[df["video_id"].isin(train_vids)].copy()

        test_groups = set(raw_test["dup_group_id"])
        # Priority 1: test (kept intact), Priority 2: validation (drop test-leaking groups)
        val_clean = raw_val[~raw_val["dup_group_id"].isin(test_groups)].copy()
        val_dropped_leak = len(raw_val) - len(val_clean)

        val_groups = set(val_clean["dup_group_id"])
        # Priority 3: train (drop test or val leaking groups, then select 1 representative per dup_group)
        train_no_leak = raw_train[~raw_train["dup_group_id"].isin(test_groups | val_groups)].copy()
        train_dropped_leak = len(raw_train) - len(train_no_leak)

        train_clean = (
            train_no_leak.sort_values("record_id")
            .drop_duplicates(subset=["dup_group_id"], keep="first")
            .copy()
        )
        train_dropped_intra_dup = len(train_no_leak) - len(train_clean)

        reconciliation_rows.append(
            {
                "fold": fold_idx,
                "test_video": test_vid,
                "val_video": val_vid,
                "train_videos": ",".join(train_vids),
                "test_raw": int(len(raw_test)),
                "test_final": int(len(raw_test)),
                "test_spam": int((raw_test["CLASS"] == 1).sum()),
                "test_nonspam": int((raw_test["CLASS"] == 0).sum()),
                "val_raw": int(len(raw_val)),
                "val_dropped_leak": int(val_dropped_leak),
                "val_final": int(len(val_clean)),
                "val_spam": int((val_clean["CLASS"] == 1).sum()),
                "val_nonspam": int((val_clean["CLASS"] == 0).sum()),
                "train_raw": int(len(raw_train)),
                "train_dropped_leak": int(train_dropped_leak),
                "train_no_leak": int(len(train_no_leak)),
                "train_dropped_intra_dup": int(train_dropped_intra_dup),
                "train_final": int(len(train_clean)),
                "train_spam": int((train_clean["CLASS"] == 1).sum()),
                "train_nonspam": int((train_clean["CLASS"] == 0).sum()),
            }
        )

        for split_name, part_df in [
            ("test", raw_test),
            ("val", val_clean),
            ("train_pool", train_clean),
        ]:
            for rid, vid, cls in zip(part_df["record_id"], part_df["video_id"], part_df["CLASS"]):
                fold_split_rows.append(
                    {
                        "fold": fold_idx,
                        "split": split_name,
                        "record_id": rid,
                        "video_id": vid,
                        "CLASS": int(cls),
                    }
                )

        # Stratified label budgets (10%, 20%) across seeds + quarantined U labels
        train_ids = train_clean["record_id"].to_numpy()
        train_y = train_clean["CLASS"].to_numpy()
        train_texts = train_clean["content_model"].to_numpy()

        for seed in seeds:
            for budget in budgets:
                splitter = StratifiedShuffleSplit(
                    n_splits=1, train_size=budget, random_state=seed
                )
                l_idx, u_idx = next(splitter.split(train_ids, train_y))

                for pos in l_idx:
                    budget_rows.append(
                        {
                            "fold": fold_idx,
                            "seed": seed,
                            "budget": budget,
                            "record_id": train_ids[pos],
                            "role": "L",
                        }
                    )
                for pos in u_idx:
                    budget_rows.append(
                        {
                            "fold": fold_idx,
                            "seed": seed,
                            "budget": budget,
                            "record_id": train_ids[pos],
                            "role": "U",
                        }
                    )
                    # Unlabeled export: ONLY ID and model-preprocessed text (no label!)
                    u_pool_text_rows.append(
                        {
                            "fold": fold_idx,
                            "seed": seed,
                            "budget": budget,
                            "record_id": train_ids[pos],
                            "content_model": train_texts[pos],
                        }
                    )
                    # Quarantined ground truth labels for post-experiment audit ONLY
                    u_quarantine_rows.append(
                        {
                            "fold": fold_idx,
                            "seed": seed,
                            "budget": budget,
                            "record_id": train_ids[pos],
                            "true_class": int(train_y[pos]),
                        }
                    )

    return (
        pd.DataFrame(reconciliation_rows),
        pd.DataFrame(fold_split_rows),
        pd.DataFrame(budget_rows),
        pd.DataFrame(u_pool_text_rows),
        pd.DataFrame(u_quarantine_rows),
    )


def run_data_preparation(
    dataset_dir: Path = DATASET_DIR,
    output_dir: Path = PROCESSED_DIR,
    expected_sha256: Optional[Dict[str, str]] = None,
    seeds: List[int] = SEEDS,
    budgets: List[float] = LABEL_BUDGETS,
) -> Dict:
    """Execute full data loading, verification, EDA, split audit, and artifact export."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_df, manifest_df = verify_and_load_datasets(dataset_dir, expected_sha256=expected_sha256)
    enriched_df, dup_multi = assign_duplicate_groups(raw_df)
    eda_summary = compute_eda_summary(enriched_df, manifest_df, dup_multi)

    reconcil_df, fold_splits_df, budgets_df, u_texts_df, u_quarantine_df = build_lovo_folds_and_budgets(
        enriched_df, seeds=seeds, budgets=budgets
    )

    # Save processed artifacts
    enriched_df.to_csv(output_dir / "working_comments.csv", index=False, encoding="utf-8")
    manifest_df.to_csv(output_dir / "dataset_manifest.csv", index=False, encoding="utf-8")
    dup_multi.to_csv(output_dir / "duplicate_groups_audit.csv", index=False, encoding="utf-8")
    reconcil_df.to_csv(output_dir / "fold_reconciliation.csv", index=False, encoding="utf-8")
    fold_splits_df.to_csv(output_dir / "fold_splits.csv", index=False, encoding="utf-8")
    budgets_df.to_csv(output_dir / "label_budgets.csv", index=False, encoding="utf-8")
    u_texts_df.to_csv(output_dir / "unlabeled_pool_texts.csv", index=False, encoding="utf-8")
    u_quarantine_df.to_csv(output_dir / "quarantined_u_labels.csv", index=False, encoding="utf-8")

    label_mapping = {"0": "Non-Spam", "1": "Spam"}
    with (output_dir / "label_mapping.json").open("w", encoding="utf-8") as f:
        json.dump(label_mapping, f, indent=2)

    with (output_dir / "eda_summary.json").open("w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2, ensure_ascii=False)

    return {
        "eda_summary": eda_summary,
        "reconciliation": reconcil_df.to_dict(orient="records"),
    }


if __name__ == "__main__":
    result = run_data_preparation()
    print(f"Prepared {result['eda_summary']['total_records']} comments across {len(result['reconciliation'])} folds.")
    for row in result["reconciliation"]:
        print(
            f"  Fold {row['fold']} (test={row['test_video']}, val={row['val_video']}): "
            f"test={row['test_final']}, val={row['val_raw']}->{row['val_final']}, "
            f"train={row['train_raw']}->{row['train_no_leak']}->{row['train_final']}"
        )
