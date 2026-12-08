"""Models for YouTube Comment Spam Detection: Majority, Supervised LR, and Self-Training LR."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score

from src.config import (
    GOLD_LABEL_WEIGHT,
    MAX_ST_ROUNDS,
    MIN_PER_CLASS_ROUND_CAP,
    PER_CLASS_ROUND_CAP_RATIO,
    PSEUDO_LABEL_WEIGHT,
)


class MajorityClassifier:
    """Majority class baseline using labeled training set frequencies."""

    def __init__(self) -> None:
        self.majority_class_: int = 1
        self.spam_prior_: float = 0.5

    def fit(self, X, y: np.ndarray) -> "MajorityClassifier":
        y_arr = np.asarray(y, dtype=int)
        spam_count = int((y_arr == 1).sum())
        nonspam_count = int((y_arr == 0).sum())
        self.spam_prior_ = float(spam_count / max(1, len(y_arr)))
        self.majority_class_ = 1 if spam_count >= nonspam_count else 0
        return self

    def predict_proba(self, X) -> np.ndarray:
        n = X.shape[0]
        p1 = np.full(n, self.spam_prior_, dtype=float)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        if threshold == 0.5:
            return np.full(X.shape[0], self.majority_class_, dtype=int)
        return (probs >= threshold).astype(int)


@dataclass
class SelfTrainingRoundLog:
    round_idx: int
    selected_total: int
    selected_spam: int
    selected_nonspam: int
    cumulative_pseudo: int
    remaining_u: int
    val_spam_f1: float
    val_ap: float
    accepted: bool
    stop_reason: str
    selected_record_ids: List[str] = field(default_factory=list)
    selected_pseudo_labels: List[int] = field(default_factory=list)
    selected_confidences: List[float] = field(default_factory=list)


def fit_logistic_regression(
    X, y: np.ndarray, sample_weight: Optional[np.ndarray] = None, seed: int = 42, C: float = 2.0
) -> LogisticRegression:
    """Fit L2-regularized Logistic Regression on TF-IDF features."""
    clf = LogisticRegression(
        C=C,
        max_iter=1000,
        solver="lbfgs",
        random_state=seed,
    )
    clf.fit(X, y, sample_weight=sample_weight)
    return clf


def run_self_training(
    X_l,
    y_l: np.ndarray,
    X_u,
    u_record_ids: np.ndarray,
    X_val,
    y_val: np.ndarray,
    conf_threshold: float,
    seed: int = 42,
    max_rounds: int = MAX_ST_ROUNDS,
    pseudo_weight: float = PSEUDO_LABEL_WEIGHT,
    gold_weight: float = GOLD_LABEL_WEIGHT,
    per_class_cap_ratio: float = PER_CLASS_ROUND_CAP_RATIO,
    min_per_class_cap: int = MIN_PER_CLASS_ROUND_CAP,
    C: float = 2.0,
) -> Tuple[LogisticRegression, List[SelfTrainingRoundLog]]:
    """
    Execute iterative self-training on unlabeled pool U (no true U labels used).

    - Max 3 rounds
    - High-confidence selection (>= conf_threshold) with per-class cap
    - Prevents re-selection via active index tracking
    - Pseudo-label weight < gold weight
    - Stops early if 0 samples selected or validation Spam F1 degrades
    """
    from scipy.sparse import vstack

    y_l_arr = np.asarray(y_l, dtype=int)
    w_l_arr = np.full(len(y_l_arr), gold_weight, dtype=float)

    current_model = fit_logistic_regression(X_l, y_l_arr, sample_weight=w_l_arr, seed=seed, C=C)
    val_probs_init = current_model.predict_proba(X_val)[:, 1]
    best_val_f1 = float(f1_score(y_val, (val_probs_init >= 0.5).astype(int), pos_label=1, zero_division=0))
    best_val_ap = float(average_precision_score(y_val, val_probs_init))

    round_logs: List[SelfTrainingRoundLog] = [
        SelfTrainingRoundLog(
            round_idx=0,
            selected_total=0,
            selected_spam=0,
            selected_nonspam=0,
            cumulative_pseudo=0,
            remaining_u=len(u_record_ids),
            val_spam_f1=best_val_f1,
            val_ap=best_val_ap,
            accepted=True,
            stop_reason="init_gold_only",
        )
    ]

    n_u_init = len(u_record_ids)
    per_class_cap = max(min_per_class_cap, int(np.floor(per_class_cap_ratio * n_u_init)))
    available_mask = np.ones(n_u_init, dtype=bool)

    pseudo_indices: List[int] = []
    pseudo_labels: List[int] = []

    for round_idx in range(1, max_rounds + 1):
        avail_positions = np.where(available_mask)[0]
        if len(avail_positions) == 0:
            round_logs.append(
                SelfTrainingRoundLog(
                    round_idx=round_idx,
                    selected_total=0,
                    selected_spam=0,
                    selected_nonspam=0,
                    cumulative_pseudo=len(pseudo_indices),
                    remaining_u=0,
                    val_spam_f1=best_val_f1,
                    val_ap=best_val_ap,
                    accepted=False,
                    stop_reason="pool_exhausted",
                )
            )
            break

        probs_u = current_model.predict_proba(X_u[avail_positions])
        pred_cls = np.argmax(probs_u, axis=1)
        pred_conf = np.max(probs_u, axis=1)

        chosen_positions = []
        chosen_labels = []
        chosen_confs = []

        for cls in (0, 1):
            cls_mask = (pred_cls == cls) & (pred_conf >= conf_threshold)
            cls_local_idx = np.where(cls_mask)[0]
            if len(cls_local_idx) == 0:
                continue
            # Sort descending by confidence, take up to per_class_cap
            order = cls_local_idx[np.argsort(-pred_conf[cls_local_idx])][:per_class_cap]
            for local_pos in order:
                chosen_positions.append(int(avail_positions[local_pos]))
                chosen_labels.append(int(cls))
                chosen_confs.append(float(pred_conf[local_pos]))

        if len(chosen_positions) == 0:
            round_logs.append(
                SelfTrainingRoundLog(
                    round_idx=round_idx,
                    selected_total=0,
                    selected_spam=0,
                    selected_nonspam=0,
                    cumulative_pseudo=len(pseudo_indices),
                    remaining_u=int(available_mask.sum()),
                    val_spam_f1=best_val_f1,
                    val_ap=best_val_ap,
                    accepted=False,
                    stop_reason="no_samples_selected",
                )
            )
            break

        # Mark chosen positions unavailable so they are never re-selected
        for pos in chosen_positions:
            available_mask[pos] = False

        cand_indices = pseudo_indices + chosen_positions
        cand_labels = pseudo_labels + chosen_labels

        X_combined = vstack([X_l, X_u[cand_indices]])
        y_combined = np.concatenate([y_l_arr, np.asarray(cand_labels, dtype=int)])
        w_combined = np.concatenate(
            [w_l_arr, np.full(len(cand_labels), pseudo_weight, dtype=float)]
        )

        candidate_model = fit_logistic_regression(
            X_combined, y_combined, sample_weight=w_combined, seed=seed, C=C
        )
        val_probs = candidate_model.predict_proba(X_val)[:, 1]
        val_f1 = float(f1_score(y_val, (val_probs >= 0.5).astype(int), pos_label=1, zero_division=0))
        val_ap = float(average_precision_score(y_val, val_probs))

        n_spam_sel = sum(1 for c in chosen_labels if c == 1)
        n_nonspam_sel = sum(1 for c in chosen_labels if c == 0)
        sel_ids = [str(u_record_ids[p]) for p in chosen_positions]

        if val_f1 < best_val_f1 - 1e-6:
            round_logs.append(
                SelfTrainingRoundLog(
                    round_idx=round_idx,
                    selected_total=len(chosen_positions),
                    selected_spam=n_spam_sel,
                    selected_nonspam=n_nonspam_sel,
                    cumulative_pseudo=len(pseudo_indices),
                    remaining_u=int(available_mask.sum()),
                    val_spam_f1=val_f1,
                    val_ap=val_ap,
                    accepted=False,
                    stop_reason="val_score_degraded",
                    selected_record_ids=sel_ids,
                    selected_pseudo_labels=chosen_labels,
                    selected_confidences=chosen_confs,
                )
            )
            break

        current_model = candidate_model
        best_val_f1 = val_f1
        best_val_ap = val_ap
        pseudo_indices = cand_indices
        pseudo_labels = cand_labels

        round_logs.append(
            SelfTrainingRoundLog(
                round_idx=round_idx,
                selected_total=len(chosen_positions),
                selected_spam=n_spam_sel,
                selected_nonspam=n_nonspam_sel,
                cumulative_pseudo=len(pseudo_indices),
                remaining_u=int(available_mask.sum()),
                val_spam_f1=val_f1,
                val_ap=val_ap,
                accepted=True,
                stop_reason="accepted_max_rounds" if round_idx == max_rounds else "accepted_continue",
                selected_record_ids=sel_ids,
                selected_pseudo_labels=chosen_labels,
                selected_confidences=chosen_confs,
            )
        )

    return current_model, round_logs
