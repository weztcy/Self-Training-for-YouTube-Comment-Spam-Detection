"""Training, validation selection, test evaluation, pseudo-label audit, and demo checkpoint export."""

import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import (
    CONFIDENCE_THRESHOLDS,
    DECISION_THRESHOLDS,
    GOLD_LABEL_WEIGHT,
    LABEL_BUDGETS,
    MAX_ST_ROUNDS,
    METRICS_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    PSEUDO_LABEL_WEIGHT,
    SEEDS,
    VIDEO_DISPLAY_NAMES,
)
from src.features import build_tfidf_union
from src.models import MajorityClassifier, fit_logistic_regression, run_self_training


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> Dict:
    """Compute binary classification metrics for Spam (positive class = 1)."""
    y_pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "spam_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "average_precision": float(average_precision_score(y_true, probs)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "support_spam": int((y_true == 1).sum()),
        "support_nonspam": int((y_true == 0).sum()),
        "support_total": int(len(y_true)),
    }


def select_best_decision_threshold(
    y_val_list: List[np.ndarray], probs_val_list: List[np.ndarray]
) -> Tuple[float, float]:
    """Select decision threshold maximizing mean validation Spam F1 across runs."""
    best_t = 0.50
    best_f1 = -1.0
    for t in DECISION_THRESHOLDS:
        f1s = [
            f1_score(yv, (pv >= t).astype(int), pos_label=1, zero_division=0)
            for yv, pv in zip(y_val_list, probs_val_list)
        ]
        mean_f1 = float(np.mean(f1s))
        # Tie-break toward threshold closest to 0.50
        if mean_f1 > best_f1 + 1e-9 or (
            abs(mean_f1 - best_f1) <= 1e-9 and abs(t - 0.50) < abs(best_t - 0.50)
        ):
            best_f1 = mean_f1
            best_t = t
    return best_t, best_f1


def run_experiments(
    processed_dir: Path = PROCESSED_DIR,
    metrics_dir: Path = METRICS_DIR,
    models_dir: Path = MODELS_DIR,
    seeds: List[int] = SEEDS,
    budgets: List[float] = LABEL_BUDGETS,
    conf_thresholds: List[float] = CONFIDENCE_THRESHOLDS,
    C: float = 2.0,
) -> Dict:
    """Run full 5-fold LOVO experiments and save metrics, logs, predictions, and demo model."""
    t_start = time.perf_counter()
    metrics_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    comments_df = pd.read_csv(processed_dir / "working_comments.csv", encoding="utf-8")
    fold_splits_df = pd.read_csv(processed_dir / "fold_splits.csv", encoding="utf-8")
    budgets_df = pd.read_csv(processed_dir / "label_budgets.csv", encoding="utf-8")
    u_pool_df = pd.read_csv(processed_dir / "unlabeled_pool_texts.csv", encoding="utf-8")
    reconcil_df = pd.read_csv(processed_dir / "fold_reconciliation.csv", encoding="utf-8")

    # Index comments by record_id for safe lookup (quarantined_u_labels.csv is NOT loaded here)
    comments_by_id = comments_df.set_index("record_id")

    val_sweep_rows = []
    cv_results_rows = []
    st_round_rows = []
    st_audit_candidates = []
    oof_pred_rows = []
    candidate_checkpoints = []

    folds = sorted(reconcil_df["fold"].unique())

    for fold_idx in folds:
        fold_meta = reconcil_df[reconcil_df["fold"] == fold_idx].iloc[0]
        test_vid = str(fold_meta["test_video"])
        val_vid = str(fold_meta["val_video"])

        fs = fold_splits_df[fold_splits_df["fold"] == fold_idx]
        train_ids_all = fs[fs["split"] == "train_pool"]["record_id"].tolist()
        val_ids = fs[fs["split"] == "val"]["record_id"].tolist()
        test_ids = fs[fs["split"] == "test"]["record_id"].tolist()

        train_df = comments_by_id.loc[train_ids_all].reset_index()
        val_df = comments_by_id.loc[val_ids].reset_index()
        test_df = comments_by_id.loc[test_ids].reset_index()

        # Fit TF-IDF on allowed train_pool texts ONLY (no labels, no val/test texts)
        vectorizer = build_tfidf_union()
        X_train_all = vectorizer.fit_transform(train_df["content_model"].tolist())
        X_val = vectorizer.transform(val_df["content_model"].tolist())
        X_test = vectorizer.transform(test_df["content_model"].tolist())

        y_train_all = train_df["CLASS"].to_numpy(dtype=int)
        y_val = val_df["CLASS"].to_numpy(dtype=int)
        y_test = test_df["CLASS"].to_numpy(dtype=int)

        train_pos_map = {rid: pos for pos, rid in enumerate(train_df["record_id"].tolist())}

        # 1. Upper-bound comparator: supervised_all (100% of train_pool labels)
        all_clf = fit_logistic_regression(X_train_all, y_train_all, seed=42, C=C)
        all_val_probs = all_clf.predict_proba(X_val)[:, 1]
        all_test_probs = all_clf.predict_proba(X_test)[:, 1]
        all_t, all_val_f1 = select_best_decision_threshold([y_val], [all_val_probs])
        all_val_metrics = compute_binary_metrics(y_val, all_val_probs, all_t)
        all_test_metrics = compute_binary_metrics(y_test, all_test_probs, all_t)
        cv_results_rows.append(
            {
                "fold": fold_idx,
                "test_video": test_vid,
                "val_video": val_vid,
                "budget": 1.0,
                "seed": 42,
                "approach": "supervised_all",
                "conf_threshold": np.nan,
                "decision_threshold": all_t,
                "val_spam_f1": all_val_metrics["spam_f1"],
                "val_ap": all_val_metrics["average_precision"],
                "n_gold": len(y_train_all),
                "n_pseudo": 0,
                **all_test_metrics,
            }
        )
        for idx_t in range(len(test_df)):
            oof_pred_rows.append(
                {
                    "fold": fold_idx,
                    "test_video": test_vid,
                    "budget": 1.0,
                    "seed": 42,
                    "approach": "supervised_all",
                    "conf_threshold": np.nan,
                    "decision_threshold": all_t,
                    "record_id": test_df.loc[idx_t, "record_id"],
                    "true_class": int(y_test[idx_t]),
                    "spam_prob": float(all_test_probs[idx_t]),
                    "pred_class": int(all_test_probs[idx_t] >= all_t),
                    "has_url": bool(test_df.loc[idx_t, "has_url"]),
                    "char_len": int(test_df.loc[idx_t, "char_len"]),
                    "content_masked": test_df.loc[idx_t, "content_masked"],
                }
            )

        # 2. Budgeted experiments: 10% and 20%
        for budget in budgets:
            # Store per-seed artifacts to select fold configuration via validation F1
            sup_runs = []
            maj_runs = []
            st_runs_by_conf: Dict[float, List[Dict]] = {ct: [] for ct in conf_thresholds}

            for seed in seeds:
                b_slice = budgets_df[
                    (budgets_df["fold"] == fold_idx)
                    & (budgets_df["seed"] == seed)
                    & (budgets_df["budget"] == budget)
                ]
                l_ids = b_slice[b_slice["role"] == "L"]["record_id"].tolist()
                u_slice = u_pool_df[
                    (u_pool_df["fold"] == fold_idx)
                    & (u_pool_df["seed"] == seed)
                    & (u_pool_df["budget"] == budget)
                ]
                u_ids = u_slice["record_id"].to_numpy()
                u_texts = u_slice["content_model"].tolist()

                l_positions = [train_pos_map[rid] for rid in l_ids]
                X_l = X_train_all[l_positions]
                y_l = y_train_all[l_positions]
                X_u = vectorizer.transform(u_texts)

                # Majority baseline
                maj_clf = MajorityClassifier().fit(X_l, y_l)
                maj_val_probs = maj_clf.predict_proba(X_val)[:, 1]
                maj_test_probs = maj_clf.predict_proba(X_test)[:, 1]
                maj_runs.append(
                    {
                        "seed": seed,
                        "n_gold": len(y_l),
                        "val_probs": maj_val_probs,
                        "test_probs": maj_test_probs,
                    }
                )

                # Supervised LR baseline (same TF-IDF, gold only)
                sup_clf = fit_logistic_regression(
                    X_l, y_l, sample_weight=np.full(len(y_l), GOLD_LABEL_WEIGHT), seed=seed, C=C
                )
                sup_val_probs = sup_clf.predict_proba(X_val)[:, 1]
                sup_test_probs = sup_clf.predict_proba(X_test)[:, 1]
                sup_runs.append(
                    {
                        "seed": seed,
                        "n_gold": len(y_l),
                        "clf": sup_clf,
                        "val_probs": sup_val_probs,
                        "test_probs": sup_test_probs,
                    }
                )

                # Self-training across confidence thresholds (0.80, 0.90, 0.95)
                for ct in conf_thresholds:
                    st_clf, round_logs = run_self_training(
                        X_l=X_l,
                        y_l=y_l,
                        X_u=X_u,
                        u_record_ids=u_ids,
                        X_val=X_val,
                        y_val=y_val,
                        conf_threshold=ct,
                        seed=seed,
                        max_rounds=MAX_ST_ROUNDS,
                        pseudo_weight=PSEUDO_LABEL_WEIGHT,
                        gold_weight=GOLD_LABEL_WEIGHT,
                        C=C,
                    )
                    st_val_probs = st_clf.predict_proba(X_val)[:, 1]
                    st_test_probs = st_clf.predict_proba(X_test)[:, 1]
                    accepted_pseudo = sum(
                        lg.selected_total for lg in round_logs if lg.accepted and lg.round_idx > 0
                    )
                    st_runs_by_conf[ct].append(
                        {
                            "seed": seed,
                            "n_gold": len(y_l),
                            "n_pseudo": accepted_pseudo,
                            "clf": st_clf,
                            "val_probs": st_val_probs,
                            "test_probs": st_test_probs,
                            "round_logs": round_logs,
                        }
                    )

                    # Record round logs & audit candidates (for post-freeze audit)
                    for lg in round_logs:
                        st_round_rows.append(
                            {
                                "fold": fold_idx,
                                "test_video": test_vid,
                                "budget": budget,
                                "seed": seed,
                                "conf_threshold": ct,
                                "round_idx": lg.round_idx,
                                "selected_total": lg.selected_total,
                                "selected_spam": lg.selected_spam,
                                "selected_nonspam": lg.selected_nonspam,
                                "cumulative_pseudo": lg.cumulative_pseudo,
                                "remaining_u": lg.remaining_u,
                                "val_spam_f1": lg.val_spam_f1,
                                "val_ap": lg.val_ap,
                                "accepted": lg.accepted,
                                "stop_reason": lg.stop_reason,
                            }
                        )
                        if lg.accepted and lg.round_idx > 0 and lg.selected_record_ids:
                            for rid, plab, pconf in zip(
                                lg.selected_record_ids,
                                lg.selected_pseudo_labels,
                                lg.selected_confidences,
                            ):
                                st_audit_candidates.append(
                                    {
                                        "fold": fold_idx,
                                        "test_video": test_vid,
                                        "budget": budget,
                                        "seed": seed,
                                        "conf_threshold": ct,
                                        "round_idx": lg.round_idx,
                                        "record_id": rid,
                                        "pseudo_label": int(plab),
                                        "pseudo_confidence": float(pconf),
                                    }
                                )

            # Fold-level validation selection for Majority
            for r in maj_runs:
                val_m = compute_binary_metrics(y_val, r["val_probs"], 0.50)
                test_m = compute_binary_metrics(y_test, r["test_probs"], 0.50)
                cv_results_rows.append(
                    {
                        "fold": fold_idx,
                        "test_video": test_vid,
                        "val_video": val_vid,
                        "budget": budget,
                        "seed": r["seed"],
                        "approach": "majority",
                        "conf_threshold": np.nan,
                        "decision_threshold": 0.50,
                        "val_spam_f1": val_m["spam_f1"],
                        "val_ap": val_m["average_precision"],
                        "n_gold": r["n_gold"],
                        "n_pseudo": 0,
                        **test_m,
                    }
                )

            # Fold-level validation selection for Supervised
            sup_t, sup_mean_val_f1 = select_best_decision_threshold(
                [y_val] * len(sup_runs), [r["val_probs"] for r in sup_runs]
            )
            val_sweep_rows.append(
                {
                    "fold": fold_idx,
                    "test_video": test_vid,
                    "budget": budget,
                    "approach": "supervised",
                    "conf_threshold": np.nan,
                    "selected_decision_threshold": sup_t,
                    "mean_val_spam_f1_at_050": float(
                        np.mean([f1_score(y_val, (r["val_probs"] >= 0.50).astype(int), pos_label=1, zero_division=0) for r in sup_runs])
                    ),
                    "mean_val_spam_f1_selected": sup_mean_val_f1,
                    "mean_val_ap": float(
                        np.mean([average_precision_score(y_val, r["val_probs"]) for r in sup_runs])
                    ),
                }
            )
            for r in sup_runs:
                val_m = compute_binary_metrics(y_val, r["val_probs"], sup_t)
                test_m = compute_binary_metrics(y_test, r["test_probs"], sup_t)
                cv_results_rows.append(
                    {
                        "fold": fold_idx,
                        "test_video": test_vid,
                        "val_video": val_vid,
                        "budget": budget,
                        "seed": r["seed"],
                        "approach": "supervised",
                        "conf_threshold": np.nan,
                        "decision_threshold": sup_t,
                        "val_spam_f1": val_m["spam_f1"],
                        "val_ap": val_m["average_precision"],
                        "n_gold": r["n_gold"],
                        "n_pseudo": 0,
                        **test_m,
                    }
                )
                candidate_checkpoints.append(
                    {
                        "approach": "supervised",
                        "fold": fold_idx,
                        "test_video": test_vid,
                        "val_video": val_vid,
                        "budget": budget,
                        "seed": r["seed"],
                        "conf_threshold": None,
                        "decision_threshold": sup_t,
                        "val_spam_f1": val_m["spam_f1"],
                        "val_ap": val_m["average_precision"],
                        "vectorizer": vectorizer,
                        "clf": r["clf"],
                    }
                )
                for idx_t in range(len(test_df)):
                    oof_pred_rows.append(
                        {
                            "fold": fold_idx,
                            "test_video": test_vid,
                            "budget": budget,
                            "seed": r["seed"],
                            "approach": "supervised",
                            "conf_threshold": np.nan,
                            "decision_threshold": sup_t,
                            "record_id": test_df.loc[idx_t, "record_id"],
                            "true_class": int(y_test[idx_t]),
                            "spam_prob": float(r["test_probs"][idx_t]),
                            "pred_class": int(r["test_probs"][idx_t] >= sup_t),
                            "has_url": bool(test_df.loc[idx_t, "has_url"]),
                            "char_len": int(test_df.loc[idx_t, "char_len"]),
                            "content_masked": test_df.loc[idx_t, "content_masked"],
                        }
                    )

            # Fold-level validation selection for Self-Training across conf_thresholds (0.80, 0.90, 0.95)
            best_ct = None
            best_ct_t = 0.50
            best_ct_val_f1 = -1.0
            best_ct_val_ap = -1.0

            for ct in conf_thresholds:
                runs_ct = st_runs_by_conf[ct]
                ct_t, ct_val_f1 = select_best_decision_threshold(
                    [y_val] * len(runs_ct), [r["val_probs"] for r in runs_ct]
                )
                ct_val_f1_050 = float(
                    np.mean([f1_score(y_val, (r["val_probs"] >= 0.50).astype(int), pos_label=1, zero_division=0) for r in runs_ct])
                )
                ct_val_ap = float(
                    np.mean([average_precision_score(y_val, r["val_probs"]) for r in runs_ct])
                )
                val_sweep_rows.append(
                    {
                        "fold": fold_idx,
                        "test_video": test_vid,
                        "budget": budget,
                        "approach": "self_training",
                        "conf_threshold": ct,
                        "selected_decision_threshold": ct_t,
                        "mean_val_spam_f1_at_050": ct_val_f1_050,
                        "mean_val_spam_f1_selected": ct_val_f1,
                        "mean_val_ap": ct_val_ap,
                    }
                )
                # Select conf_threshold maximizing mean_val_spam_f1_selected (tie-break by val_ap)
                if ct_val_f1 > best_ct_val_f1 + 1e-9 or (
                    abs(ct_val_f1 - best_ct_val_f1) <= 1e-9 and ct_val_ap > best_ct_val_ap
                ):
                    best_ct_val_f1 = ct_val_f1
                    best_ct_val_ap = ct_val_ap
                    best_ct = ct
                    best_ct_t = ct_t

            # Evaluate the frozen selected self-training config on test
            selected_runs = st_runs_by_conf[best_ct]
            for r in selected_runs:
                val_m = compute_binary_metrics(y_val, r["val_probs"], best_ct_t)
                test_m = compute_binary_metrics(y_test, r["test_probs"], best_ct_t)
                cv_results_rows.append(
                    {
                        "fold": fold_idx,
                        "test_video": test_vid,
                        "val_video": val_vid,
                        "budget": budget,
                        "seed": r["seed"],
                        "approach": "self_training",
                        "conf_threshold": best_ct,
                        "decision_threshold": best_ct_t,
                        "val_spam_f1": val_m["spam_f1"],
                        "val_ap": val_m["average_precision"],
                        "n_gold": r["n_gold"],
                        "n_pseudo": r["n_pseudo"],
                        **test_m,
                    }
                )
                candidate_checkpoints.append(
                    {
                        "approach": "self_training",
                        "fold": fold_idx,
                        "test_video": test_vid,
                        "val_video": val_vid,
                        "budget": budget,
                        "seed": r["seed"],
                        "conf_threshold": best_ct,
                        "decision_threshold": best_ct_t,
                        "val_spam_f1": val_m["spam_f1"],
                        "val_ap": val_m["average_precision"],
                        "vectorizer": vectorizer,
                        "clf": r["clf"],
                    }
                )
                for idx_t in range(len(test_df)):
                    oof_pred_rows.append(
                        {
                            "fold": fold_idx,
                            "test_video": test_vid,
                            "budget": budget,
                            "seed": r["seed"],
                            "approach": "self_training",
                            "conf_threshold": best_ct,
                            "decision_threshold": best_ct_t,
                            "record_id": test_df.loc[idx_t, "record_id"],
                            "true_class": int(y_test[idx_t]),
                            "spam_prob": float(r["test_probs"][idx_t]),
                            "pred_class": int(r["test_probs"][idx_t] >= best_ct_t),
                            "has_url": bool(test_df.loc[idx_t, "has_url"]),
                            "char_len": int(test_df.loc[idx_t, "char_len"]),
                            "content_masked": test_df.loc[idx_t, "content_masked"],
                        }
                    )

    cv_df = pd.DataFrame(cv_results_rows)
    sweep_df = pd.DataFrame(val_sweep_rows)
    rounds_df = pd.DataFrame(st_round_rows)
    oof_df = pd.DataFrame(oof_pred_rows)

    # Paired differences: self_training - supervised per (fold, test_video, budget, seed)
    sup_sub = cv_df[cv_df["approach"] == "supervised"][
        ["fold", "test_video", "budget", "seed", "spam_f1", "precision", "recall", "macro_f1", "average_precision"]
    ]
    st_sub = cv_df[cv_df["approach"] == "self_training"][
        ["fold", "test_video", "budget", "seed", "conf_threshold", "spam_f1", "precision", "recall", "macro_f1", "average_precision"]
    ]
    paired = st_sub.merge(
        sup_sub, on=["fold", "test_video", "budget", "seed"], suffixes=("_st", "_sup")
    )
    for col in ["spam_f1", "precision", "recall", "macro_f1", "average_precision"]:
        paired[f"delta_{col}"] = paired[f"{col}_st"] - paired[f"{col}_sup"]

    paired_video_summary = (
        paired.groupby(["fold", "test_video", "budget"])
        .agg(
            conf_threshold=("conf_threshold", "first"),
            sup_spam_f1_mean=("spam_f1_sup", "mean"),
            st_spam_f1_mean=("spam_f1_st", "mean"),
            delta_spam_f1_mean=("delta_spam_f1", "mean"),
            delta_spam_f1_std=("delta_spam_f1", "std"),
            delta_macro_f1_mean=("delta_macro_f1", "mean"),
            delta_ap_mean=("delta_average_precision", "mean"),
        )
        .reset_index()
    )

    # Summary by approach & budget
    summary_df = (
        cv_df.groupby(["approach", "budget"])
        .agg(
            n_runs=("spam_f1", "count"),
            val_spam_f1_mean=("val_spam_f1", "mean"),
            val_spam_f1_std=("val_spam_f1", "std"),
            spam_f1_mean=("spam_f1", "mean"),
            spam_f1_std=("spam_f1", "std"),
            precision_mean=("precision", "mean"),
            recall_mean=("recall", "mean"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            ap_mean=("average_precision", "mean"),
            ap_std=("average_precision", "std"),
            accuracy_mean=("accuracy", "mean"),
            n_pseudo_mean=("n_pseudo", "mean"),
        )
        .reset_index()
    )

    # Post-freeze audit of pseudo-label precision using quarantined_u_labels.csv
    quarantine_df = pd.read_csv(processed_dir / "quarantined_u_labels.csv", encoding="utf-8")
    audit_raw = pd.DataFrame(st_audit_candidates)
    if not audit_raw.empty:
        audit_joined = audit_raw.merge(
            quarantine_df, on=["fold", "seed", "budget", "record_id"], how="left"
        )
        audit_joined["is_correct"] = (
            audit_joined["pseudo_label"] == audit_joined["true_class"]
        ).astype(int)

        # Mark which rows belong to the selected conf_threshold per (fold, budget)
        selected_cfgs = cv_df[cv_df["approach"] == "self_training"][
            ["fold", "budget", "conf_threshold"]
        ].drop_duplicates().assign(is_selected_config=True)
        audit_joined = audit_joined.merge(
            selected_cfgs, on=["fold", "budget", "conf_threshold"], how="left"
        )
        audit_joined["is_selected_config"] = audit_joined["is_selected_config"].fillna(False)

        pseudo_audit_summary = (
            audit_joined.groupby(["budget", "conf_threshold", "round_idx", "is_selected_config"])
            .agg(
                total_pseudo=("record_id", "count"),
                correct_pseudo=("is_correct", "sum"),
                pseudo_precision=("is_correct", "mean"),
                spam_pseudo=("pseudo_label", lambda s: int((s == 1).sum())),
                nonspam_pseudo=("pseudo_label", lambda s: int((s == 0).sum())),
                mean_confidence=("pseudo_confidence", "mean"),
            )
            .reset_index()
        )
        pseudo_audit_overall = (
            audit_joined[audit_joined["is_selected_config"]]
            .groupby(["budget", "round_idx"])
            .agg(
                total_pseudo=("record_id", "count"),
                correct_pseudo=("is_correct", "sum"),
                pseudo_precision=("is_correct", "mean"),
                spam_pseudo=("pseudo_label", lambda s: int((s == 1).sum())),
                nonspam_pseudo=("pseudo_label", lambda s: int((s == 0).sum())),
            )
            .reset_index()
        )
    else:
        pseudo_audit_summary = pd.DataFrame()
        pseudo_audit_overall = pd.DataFrame()

    # Select Demo Checkpoint via fold validation protocol
    # Compare 20% budget mean validation Spam F1 of self_training vs supervised
    val_20_summary = (
        cv_df[(cv_df["budget"] == 0.20) & (cv_df["approach"].isin(["supervised", "self_training"]))]
        .groupby("approach")["val_spam_f1"]
        .mean()
    )
    if float(val_20_summary.get("self_training", 0.0)) >= float(val_20_summary.get("supervised", 0.0)):
        chosen_family = "self_training"
    else:
        chosen_family = "supervised"

    family_cands = [
        c for c in candidate_checkpoints if c["approach"] == chosen_family and c["budget"] == 0.20
    ]
    best_demo = max(family_cands, key=lambda c: (c["val_spam_f1"], c["val_ap"]))

    # Save demo checkpoint
    joblib.dump(best_demo["vectorizer"], models_dir / "demo_vectorizer.joblib")
    joblib.dump(best_demo["clf"], models_dir / "demo_model.joblib")

    demo_metadata = {
        "project_title": "Self-Training for YouTube Comment Spam Detection",
        "selected_approach": best_demo["approach"],
        "selection_rationale": (
            f"Dipilih berdasarkan rata-rata Spam F1 validasi protokol fold pada anggaran 20% "
            f"(self_training={val_20_summary.get('self_training', 0.0):.4f} vs "
            f"supervised={val_20_summary.get('supervised', 0.0):.4f}), kemudian diambil checkpoint "
            f"fold {best_demo['fold']} (val={best_demo['val_video']}, test={best_demo['test_video']}) "
            f"seed={best_demo['seed']} dengan F1 validasi tertinggi."
        ),
        "fold": int(best_demo["fold"]),
        "test_video_heldout": best_demo["test_video"],
        "val_video": best_demo["val_video"],
        "budget": float(best_demo["budget"]),
        "seed": int(best_demo["seed"]),
        "conf_threshold": best_demo["conf_threshold"],
        "decision_threshold": float(best_demo["decision_threshold"]),
        "val_spam_f1": float(best_demo["val_spam_f1"]),
        "val_ap": float(best_demo["val_ap"]),
        "regularization_C": C,
        "pseudo_label_weight": PSEUDO_LABEL_WEIGHT,
        "gold_label_weight": GOLD_LABEL_WEIGHT,
        "max_st_rounds": MAX_ST_ROUNDS,
        "checkpoint_files": {
            "model": "artifacts/models/demo_model.joblib",
            "vectorizer": "artifacts/models/demo_vectorizer.joblib",
        },
    }
    with (models_dir / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(demo_metadata, f, indent=2, ensure_ascii=False)

    output_schema = {
        "input": {
            "field": "text",
            "type": "string",
            "min_non_whitespace_chars": 1,
            "max_chars": 2000,
        },
        "output": {
            "predicted_class": {"type": "int", "values": {"0": "Non-Spam", "1": "Spam"}},
            "predicted_label": {"type": "string", "values": ["Non-Spam", "Spam"]},
            "spam_probability": {"type": "float", "range": [0.0, 1.0]},
            "decision_threshold": {"type": "float", "value": float(best_demo["decision_threshold"])},
            "preprocessed_text": {"type": "string"},
            "masked_text": {"type": "string"},
        },
    }
    with (models_dir / "output_schema.json").open("w", encoding="utf-8") as f:
        json.dump(output_schema, f, indent=2)

    # Save metrics tables
    cv_df.to_csv(metrics_dir / "cv_results.csv", index=False, encoding="utf-8")
    sweep_df.to_csv(metrics_dir / "val_threshold_sweep.csv", index=False, encoding="utf-8")
    rounds_df.to_csv(metrics_dir / "pseudo_label_rounds.csv", index=False, encoding="utf-8")
    paired.to_csv(metrics_dir / "paired_differences_per_seed.csv", index=False, encoding="utf-8")
    paired_video_summary.to_csv(metrics_dir / "paired_differences_by_video.csv", index=False, encoding="utf-8")
    summary_df.to_csv(metrics_dir / "summary_by_approach.csv", index=False, encoding="utf-8")
    oof_df.to_csv(metrics_dir / "oof_predictions.csv", index=False, encoding="utf-8")
    pseudo_audit_summary.to_csv(metrics_dir / "pseudo_label_audit_detailed.csv", index=False, encoding="utf-8")
    pseudo_audit_overall.to_csv(metrics_dir / "pseudo_label_audit_selected.csv", index=False, encoding="utf-8")

    elapsed_sec = round(time.perf_counter() - t_start, 2)
    run_manifest = {
        "duration_seconds": elapsed_sec,
        "device": "CPU",
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": sys.version.split()[0],
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "seeds": seeds,
        "budgets": budgets,
        "conf_thresholds": conf_thresholds,
        "decision_thresholds": DECISION_THRESHOLDS,
        "regularization_C": C,
        "max_st_rounds": MAX_ST_ROUNDS,
        "pseudo_label_weight": PSEUDO_LABEL_WEIGHT,
        "gold_label_weight": GOLD_LABEL_WEIGHT,
        "demo_selected": {
            "approach": demo_metadata["selected_approach"],
            "fold": demo_metadata["fold"],
            "seed": demo_metadata["seed"],
            "decision_threshold": demo_metadata["decision_threshold"],
            "conf_threshold": demo_metadata["conf_threshold"],
            "val_spam_f1": demo_metadata["val_spam_f1"],
        },
    }
    with (metrics_dir / "run_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(run_manifest, f, indent=2, ensure_ascii=False)

    return {
        "summary": summary_df,
        "paired_video": paired_video_summary,
        "pseudo_audit_overall": pseudo_audit_overall,
        "demo_metadata": demo_metadata,
        "run_manifest": run_manifest,
    }


if __name__ == "__main__":
    res = run_experiments()
    print("=== Summary by Approach & Budget ===")
    print(res["summary"].to_string(index=False))
    print("\n=== Paired Differences (Self-Training - Supervised) ===")
    print(res["paired_video"].to_string(index=False))
    print("\n=== Selected Pseudo-Label Audit ===")
    print(res["pseudo_audit_overall"].to_string(index=False))
    print("\n=== Demo Checkpoint ===")
    print(json.dumps(res["demo_metadata"], indent=2, ensure_ascii=False))
    print(f"\nCompleted in {res['run_manifest']['duration_seconds']}s on {res['run_manifest']['device']}.")
