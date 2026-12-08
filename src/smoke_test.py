"""Isolated smoke test for data loading, split stability, training, error handling, and inference."""

import csv
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import MAX_INFERENCE_CHARS
from src.data_prep import run_data_preparation
from src.inference import (
    load_inference_artifacts,
    predict_comment,
    validate_comment_input,
)
from src.train_eval import run_experiments


def _write_synthetic_dataset(dataset_dir: Path) -> None:
    """Create 3 small synthetic YouTube comment CSV files (with quotes & multiline) for smoke testing."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    spam_templates = [
        "Check out my new channel and subscribe please!!",
        "Free gift cards at http://example-promo.com/claim\nClick now!",
        "Subscribe to me and I subscribe back!!!",
        "Earn money online fast visit www.fastcash-demo.net",
        "Please watch my video watch?v=dQw4w9WgXcQ and sub!",
        "Check my beats page for free downloads!!",
    ]
    nonspam_templates = [
        "Love this song so much, brings back memories!",
        "Best music video ever made in 2013 :)",
        "Who is still listening in 2026? Amazing track!",
        "That chorus at 2:15 is incredible!",
        "I used to dance to this song every weekend.",
        "Great rhythm and energy in this performance.",
    ]

    for vid_idx, vid_name in enumerate(["Vid01-Alpha", "Vid02-Beta", "Vid03-Gamma"]):
        rows = []
        for i in range(12):
            txt = f"{spam_templates[i % len(spam_templates)]} [v{vid_idx}_{i}]"
            rows.append(
                {
                    "COMMENT_ID": f"c_{vid_idx}_s_{i}",
                    "AUTHOR": f"AuthorS{i}",
                    "DATE": "2015-01-01T00:00:00",
                    "CONTENT": txt,
                    "CLASS": 1,
                }
            )
        for i in range(12):
            txt = f"{nonspam_templates[i % len(nonspam_templates)]} [v{vid_idx}_{i}]"
            rows.append(
                {
                    "COMMENT_ID": f"c_{vid_idx}_n_{i}",
                    "AUTHOR": f"AuthorN{i}",
                    "DATE": "2015-01-02T00:00:00",
                    "CONTENT": txt,
                    "CLASS": 0,
                }
            )
        # Add 1 cross-video duplicate to test leakage removal
        rows.append(
            {
                "COMMENT_ID": f"c_{vid_idx}_dup",
                "AUTHOR": "DupAuthor",
                "DATE": "",
                "CONTENT": "Shared duplicate comment across videos!",
                "CLASS": 1,
            }
        )
        csv_path = dataset_dir / f"{vid_name}.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["COMMENT_ID", "AUTHOR", "DATE", "CONTENT", "CLASS"]
            )
            writer.writeheader()
            writer.writerows(rows)


def run_smoke_test() -> None:
    """Execute end-to-end smoke checks in an isolated temporary directory."""
    with tempfile.TemporaryDirectory(prefix="yt_spam_smoke_") as tmp:
        root = Path(tmp)
        ds_dir = root / "dataset"
        proc_dir_a = root / "processed_a"
        proc_dir_b = root / "processed_b"
        metrics_dir = root / "metrics"
        models_dir = root / "models"

        _write_synthetic_dataset(ds_dir)

        # 1. Preparation + split determinism check
        run_data_preparation(
            dataset_dir=ds_dir,
            output_dir=proc_dir_a,
            expected_sha256={},
            seeds=[42],
            budgets=[0.20, 0.40],
        )
        run_data_preparation(
            dataset_dir=ds_dir,
            output_dir=proc_dir_b,
            expected_sha256={},
            seeds=[42],
            budgets=[0.20, 0.40],
        )
        splits_a = pd.read_csv(proc_dir_a / "fold_splits.csv")
        splits_b = pd.read_csv(proc_dir_b / "fold_splits.csv")
        assert splits_a.equals(splits_b), "Split determinism failed!"

        budgets_a = pd.read_csv(proc_dir_a / "label_budgets.csv")
        budgets_b = pd.read_csv(proc_dir_b / "label_budgets.csv")
        assert budgets_a.equals(budgets_b), "Budget stratification determinism failed!"

        # Verify U pool file has NO label column
        u_df = pd.read_csv(proc_dir_a / "unlabeled_pool_texts.csv")
        assert "CLASS" not in u_df.columns and "true_class" not in u_df.columns, "Label leaked into U pool!"

        # 2. Training + evaluation + demo checkpoint export on tiny synthetic dataset
        res = run_experiments(
            processed_dir=proc_dir_a,
            metrics_dir=metrics_dir,
            models_dir=models_dir,
            seeds=[42],
            budgets=[0.20, 0.40],
            conf_thresholds=[0.70, 0.85],
        )
        assert not res["summary"].empty, "Smoke experiment summary is empty!"

        # 3. Inference validation & prediction check
        art = load_inference_artifacts(models_dir=models_dir)
        pred_spam = predict_comment("Subscribe to my channel http://demo.test!", artifacts=art)
        pred_ok = predict_comment("I really enjoy listening to this song.", artifacts=art)
        assert 0.0 <= pred_spam["spam_probability"] <= 1.0
        assert pred_ok["predicted_label"] in ("Spam", "Non-Spam")
        assert "[URL]" in pred_spam["masked_text"]

        # 4. Input validation checks (empty, too long, non-string)
        ok_empty, _, _ = validate_comment_input("   \n  ")
        ok_long, _, _ = validate_comment_input("a" * (MAX_INFERENCE_CHARS + 1))
        ok_type, _, _ = validate_comment_input(12345)
        assert not ok_empty and not ok_long and not ok_type

        # 5. Error handling for invalid CSV format
        bad_ds = root / "bad_dataset"
        bad_ds.mkdir()
        (bad_ds / "bad.csv").write_text("COL1,COL2\n1,2\n", encoding="utf-8")
        failed_as_expected = False
        try:
            run_data_preparation(dataset_dir=bad_ds, output_dir=root / "bad_out", expected_sha256={})
        except ValueError:
            failed_as_expected = True
        assert failed_as_expected, "Invalid CSV schema did not raise ValueError!"

    print("SMOKE TEST PASSED: data prep, split determinism, U quarantine, training, inference, and error handling verified.")


if __name__ == "__main__":
    run_smoke_test()
