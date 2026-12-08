"""Shared inference pipeline and input validation for CLI verification and Streamlit demo."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib

from src.config import MAX_INFERENCE_CHARS, MODELS_DIR
from src.features import mask_for_display, preprocess_for_model


@dataclass
class InferenceArtifacts:
    model: object
    vectorizer: object
    metadata: Dict


def load_inference_artifacts(models_dir: Path = MODELS_DIR) -> InferenceArtifacts:
    """Load saved demo model, TF-IDF vectorizer, and metadata with actionable errors."""
    model_path = models_dir / "demo_model.joblib"
    vec_path = models_dir / "demo_vectorizer.joblib"
    meta_path = models_dir / "model_metadata.json"

    missing = [str(p) for p in (model_path, vec_path, meta_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Checkpoint demo tidak ditemukan: "
            + ", ".join(missing)
            + ". Jalankan `python -m src.data_prep` lalu `python -m src.train_eval` terlebih dahulu."
        )

    model = joblib.load(model_path)
    vectorizer = joblib.load(vec_path)
    with meta_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    return InferenceArtifacts(model=model, vectorizer=vectorizer, metadata=metadata)


def validate_comment_input(
    text: object, max_chars: int = MAX_INFERENCE_CHARS
) -> Tuple[bool, str, str]:
    """Validate raw user comment text before running model inference."""
    if not isinstance(text, str):
        return False, "Input harus berupa teks (string).", ""
    stripped = text.strip()
    if not stripped:
        return False, "Komentar tidak boleh kosong atau hanya berisi spasi.", ""
    if len(text) > max_chars:
        return (
            False,
            f"Panjang komentar ({len(text)} karakter) melebihi batas maksimum {max_chars} karakter.",
            "",
        )
    return True, "", stripped


def predict_comment(
    text: str,
    artifacts: Optional[InferenceArtifacts] = None,
    threshold_override: Optional[float] = None,
) -> Dict:
    """Predict Spam vs Non-Spam for a single comment using the exact training preprocessing."""
    ok, err_msg, _ = validate_comment_input(text)
    if not ok:
        raise ValueError(err_msg)

    art = artifacts if artifacts is not None else load_inference_artifacts()
    threshold = (
        float(threshold_override)
        if threshold_override is not None
        else float(art.metadata["decision_threshold"])
    )
    preprocessed = preprocess_for_model(text)
    masked = mask_for_display(text)

    if not preprocessed:
        raise ValueError("Komentar tidak memiliki konten yang dapat diproses setelah pembersihan.")

    X = art.vectorizer.transform([preprocessed])
    spam_prob = float(art.model.predict_proba(X)[0, 1])
    pred_class = int(spam_prob >= threshold)
    pred_label = "Spam" if pred_class == 1 else "Non-Spam"
    confidence = spam_prob if pred_class == 1 else (1.0 - spam_prob)

    return {
        "predicted_class": pred_class,
        "predicted_label": pred_label,
        "spam_probability": spam_prob,
        "confidence": float(confidence),
        "decision_threshold": threshold,
        "preprocessed_text": preprocessed,
        "masked_text": masked,
        "checkpoint_source": (
            f"{art.metadata['selected_approach']} | fold={art.metadata['fold']} "
            f"(val={art.metadata['val_video']}, held-out={art.metadata['test_video_heldout']}) | "
            f"budget={int(art.metadata['budget'] * 100)}% | seed={art.metadata['seed']}"
        ),
    }
