"""Streamlit multipage application: Self-Training for YouTube Comment Spam Detection."""

import sys
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    MAX_INFERENCE_CHARS,
    METRICS_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    PROJECT_TITLE,
    VIDEO_DISPLAY_NAMES,
    VISUALIZATIONS_DIR,
)
from src.inference import (
    load_inference_artifacts,
    predict_comment,
    validate_comment_input,
)

st.set_page_config(
    page_title=PROJECT_TITLE,
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .stMetric {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 10px;
        padding: 0.85rem 1rem;
    }
    .kpi-card {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 10px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.75rem;
    }
    .kpi-label {
        color: #9CA3AF;
        font-size: 0.85rem;
        margin-bottom: 0.2rem;
    }
    .kpi-value {
        color: #F0F6FC;
        font-size: 1.55rem;
        font-weight: 700;
    }
    .kpi-sub {
        color: #22C55E;
        font-size: 0.82rem;
        margin-top: 0.15rem;
    }
    .badge-spam {
        display: inline-block;
        background-color: rgba(249, 115, 22, 0.18);
        color: #FB923C;
        border: 1px solid #F97316;
        border-radius: 6px;
        padding: 0.25rem 0.75rem;
        font-weight: 700;
        font-size: 1.05rem;
    }
    .badge-nonspam {
        display: inline-block;
        background-color: rgba(56, 189, 248, 0.16);
        color: #38BDF8;
        border: 1px solid #38BDF8;
        border-radius: 6px;
        padding: 0.25rem 0.75rem;
        font-weight: 700;
        font-size: 1.05rem;
    }
    .wrap-table {
        width: 100%;
        border-collapse: collapse;
        background-color: #161B22;
        border: 1px solid #30363D;
        font-size: 0.9rem;
    }
    .wrap-table th {
        background-color: #1F2937;
        color: #F0F6FC;
        text-align: left;
        padding: 0.6rem 0.75rem;
        border-bottom: 1px solid #30363D;
        white-space: nowrap;
    }
    .wrap-table td {
        padding: 0.55rem 0.75rem;
        border-bottom: 1px solid #21262D;
        color: #E5E7EB;
        vertical-align: top;
        word-break: break-word;
    }
    .wrap-table td.nowrap {
        white-space: nowrap;
        word-break: normal;
    }
    html, body, [data-testid="stAppViewContainer"] {
        overflow-x: hidden;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def check_required_artifacts() -> list:
    required = [
        PROCESSED_DIR / "eda_summary.json",
        PROCESSED_DIR / "fold_reconciliation.csv",
        PROCESSED_DIR / "dataset_manifest.csv",
        METRICS_DIR / "cv_results.csv",
        METRICS_DIR / "summary_by_approach.csv",
        METRICS_DIR / "paired_differences_by_video.csv",
        METRICS_DIR / "pseudo_label_audit_selected.csv",
        METRICS_DIR / "oof_predictions.csv",
        METRICS_DIR / "run_manifest.json",
        MODELS_DIR / "demo_model.joblib",
        MODELS_DIR / "demo_vectorizer.joblib",
        MODELS_DIR / "model_metadata.json",
    ]
    return [str(p.relative_to(Path.cwd())) if p.is_relative_to(Path.cwd()) else str(p) for p in required if not p.exists()]


@st.cache_data(show_spinner=False)
def load_eda_and_splits() -> Dict:
    with (PROCESSED_DIR / "eda_summary.json").open("r", encoding="utf-8") as f:
        eda = json.load(f)
    manifest = pd.read_csv(PROCESSED_DIR / "dataset_manifest.csv")
    reconcil = pd.read_csv(PROCESSED_DIR / "fold_reconciliation.csv")
    return {"eda": eda, "manifest": manifest, "reconcil": reconcil}


@st.cache_data(show_spinner=False)
def load_evaluation_data() -> Dict:
    cv_df = pd.read_csv(METRICS_DIR / "cv_results.csv")
    summary_df = pd.read_csv(METRICS_DIR / "summary_by_approach.csv")
    paired_df = pd.read_csv(METRICS_DIR / "paired_differences_by_video.csv")
    audit_df = pd.read_csv(METRICS_DIR / "pseudo_label_audit_selected.csv")
    sweep_df = pd.read_csv(METRICS_DIR / "val_threshold_sweep.csv")
    with (METRICS_DIR / "run_manifest.json").open("r", encoding="utf-8") as f:
        run_manifest = json.load(f)
    return {
        "cv": cv_df,
        "summary": summary_df,
        "paired": paired_df,
        "audit": audit_df,
        "sweep": sweep_df,
        "run_manifest": run_manifest,
    }


@st.cache_data(show_spinner=False)
def load_oof_predictions() -> pd.DataFrame:
    return pd.read_csv(METRICS_DIR / "oof_predictions.csv")


@st.cache_resource(show_spinner=False)
def get_demo_artifacts():
    return load_inference_artifacts(MODELS_DIR)


def show_missing_artifacts_error(missing: list) -> None:
    st.title(PROJECT_TITLE)
    st.error(
        "Artefak proyek belum lengkap atau belum dibuat. File yang hilang:\n\n"
        + "\n".join(f"- `{m}`" for m in missing)
    )
    st.info(
        "Jalankan perintah berikut dari root proyek untuk menyiapkan data, melatih model, dan mengekspor grafik:\n"
        "```bash\n"
        "python -m src.data_prep\n"
        "python -m src.train_eval\n"
        "python -m scripts.export_charts\n"
        "```"
    )


def render_chart_if_exists(filename: str, caption: str) -> None:
    p = VISUALIZATIONS_DIR / filename
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.warning(f"Grafik `{filename}` tidak ditemukan di `figures/`. Jalankan `python -m scripts.export_charts`.")


# ---------------------------------------------------------------------------
# Page 1: Ikhtisar
# ---------------------------------------------------------------------------
def page_ikhtisar() -> None:
    st.title(PROJECT_TITLE)
    st.caption(
        "Semi-Supervised Learning (Self-Training) pada YouTube Spam Collection · "
        "Evaluasi Leave-One-Video-Out (5 Fold × 3 Seed)"
    )

    data = load_eda_and_splits()
    eda = data["eda"]
    manifest = data["manifest"]
    reconcil = data["reconcil"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Komentar Sumber", f"{eda['total_records']:,}", "5 video YouTube")
    c2.metric("Komposisi Spam / Non-Spam", f"{eda['spam_total']:,} / {eda['nonspam_total']:,}", f"{eda['spam_total']/eda['total_records']*100:.1f}% spam")
    c3.metric("Grup Duplikat Terdeteksi", f"{eda['multi_row_dup_groups']}", f"{eda['cross_video_dup_groups']} lintas video (0 konflik label)")
    c4.metric("Komentar Mengandung URL", f"{eda['url_total_count']}", f"{eda['url_in_spam']} spam vs {eda['url_in_nonspam']} non-spam")

    st.markdown("### 1. Sumber Data & Verifikasi SHA-256")
    st.markdown(
        "Korpus **UCI YouTube Spam Collection** (Alberto & Lochter, 2015 · DOI `10.24432/C58885` · Lisensi CC BY 4.0). "
        "Hanya kolom `CONTENT` yang dipakai sebagai fitur teks dan `CLASS` sebagai target (`1` = Spam, `0` = Non-Spam); "
        "kolom `AUTHOR`, `COMMENT_ID`, `DATE`, dan `video_id` dikeluarkan dari fitur model."
    )
    manifest_disp = manifest[["file", "display_name", "records", "spam_count", "nonspam_count", "sha256_verified", "sha256"]].copy()
    manifest_disp.columns = ["File CSV", "Video Sumber", "Jumlah Baris", "Spam", "Non-Spam", "SHA-256 Cocok", "Digest SHA-256"]
    st.dataframe(manifest_disp, width="stretch", hide_index=True)

    st.markdown("### 2. Komposisi Kelas & Profil Korpus per Video")
    col_img, col_note = st.columns([1.45, 1.0])
    with col_img:
        render_chart_if_exists("kelas-per-video.png", "Distribusi kelas Spam vs Non-Spam per video sumber.")
    with col_note:
        st.info(
            "**Temuan Profil Korpus:**\n\n"
            "- Proporsi komentar spam seimbang secara global (51,4% spam vs 48,6% non-spam), tetapi distribusi tautan berbeda tajam antar video.\n"
            "- Spam pada *Katy Perry - Roar* (56,0%) dan *Psy - Gangnam Style* (44,0%) banyak memakai URL, sedangkan spam pada *LMFAO* (5,9%) dan *Eminem* (17,6%) didominasi ajakan teks tanpa tautan.\n"
            "- Panjang karakter rata-rata adalah **91,9** karakter (median **46**, P95 **388,3**), dengan 0 teks kosong setelah pembersihan."
        )
    pv = pd.DataFrame(eda["per_video"])[
        ["video_id", "total", "spam", "nonspam", "spam_pct", "url_spam_pct", "url_nonspam_pct", "char_len_median", "char_len_mean"]
    ].copy()
    pv.columns = ["Video ID", "Total", "Spam", "Non-Spam", "Spam (%)", "URL Spam (%)", "URL Non-Spam (%)", "Median Kar.", "Rata2 Kar."]
    st.dataframe(pv, width="stretch", hide_index=True)

    st.markdown("### 3. Pembagian Leave-One-Video-Out & Rekonsiliasi Audit Duplikat")
    st.markdown(
        "Pada setiap fold, 1 video menjadi **Test** (utuh, prioritas tertinggi), 1 video rotasi tetap menjadi **Validation**, "
        "dan 3 video sisanya menjadi **Train Pool**. Duplikat lintas partisi dibuang dari partisi berprioritas lebih rendah (`test > val > train`), "
        "dan pada `train_pool` dipilih 1 wakil per grup duplikat setara."
    )
    rec_disp = reconcil[
        [
            "fold", "test_video", "val_video",
            "test_final", "val_raw", "val_dropped_leak", "val_final",
            "train_raw", "train_dropped_leak", "train_dropped_intra_dup", "train_final",
        ]
    ].copy()
    rec_disp.columns = [
        "Fold", "Video Test", "Video Val",
        "Test Final", "Val Awal", "Val Drop (Leak)", "Val Final",
        "Train Awal", "Train Drop (Leak)", "Train Drop (Dup Intra)", "Train Pool Final",
    ]
    st.dataframe(rec_disp, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 2: Evaluasi
# ---------------------------------------------------------------------------
def page_evaluasi() -> None:
    st.title("Evaluasi Model & Perbandingan SSL")
    st.caption(
        "Perbandingan Majority, Supervised (TF-IDF + Logistic Regression), Self-Training (maks. 3 putaran), "
        "dan Supervised 100% Pool pada 5 fold LOVO × 3 seed (42, 123, 2026)."
    )

    ev = load_evaluation_data()
    cv_df = ev["cv"]
    summary_df = ev["summary"]
    paired_df = ev["paired"]
    audit_df = ev["audit"]

    # Sidebar / Top filters
    f1, f2, f3 = st.columns(3)
    approach_opts = ["Semua Pendekatan", "self_training", "supervised", "supervised_all", "majority"]
    budget_opts = ["Semua Anggaran", "10%", "20%", "100%"]
    video_opts = ["Semua Video (5 Fold)"] + sorted(cv_df["test_video"].unique().tolist())

    sel_approach = f1.selectbox("Filter Pendekatan", approach_opts, index=0)
    sel_budget = f2.selectbox("Filter Anggaran Label", budget_opts, index=0)
    sel_video = f3.selectbox("Filter Video Uji (Held-out)", video_opts, index=0)

    filtered = cv_df.copy()
    if sel_approach != "Semua Pendekatan":
        filtered = filtered[filtered["approach"] == sel_approach]
    if sel_budget != "Semua Anggaran":
        b_val = float(sel_budget.replace("%", "")) / 100.0
        filtered = filtered[np.isclose(filtered["budget"], b_val)]
    if sel_video != "Semua Video (5 Fold)":
        filtered = filtered[filtered["test_video"] == sel_video]

    if filtered.empty:
        st.warning("Kombinasi filter tidak memiliki baris evaluasi (mis. `supervised_all` hanya tersedia pada anggaran 100%).")
    else:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Spam F1 (Mean)", f"{filtered['spam_f1'].mean():.4f}", f"std ±{filtered['spam_f1'].std():.4f}")
        k2.metric("Macro F1 (Mean)", f"{filtered['macro_f1'].mean():.4f}", f"std ±{filtered['macro_f1'].std():.4f}")
        k3.metric("Average Precision", f"{filtered['average_precision'].mean():.4f}", f"std ±{filtered['average_precision'].std():.4f}")
        k4.metric("Precision (Mean)", f"{filtered['precision'].mean():.4f}", f"Recall {filtered['recall'].mean():.4f}")
        k5.metric("Jumlah Run", f"{len(filtered)}", f"support={int(filtered['support_total'].sum()):,}")

    st.markdown("### Ringkasan Metrik per Pendekatan & Anggaran")
    sum_disp = summary_df.copy()
    sum_disp["budget"] = (sum_disp["budget"] * 100).astype(int).astype(str) + "%"
    sum_disp = sum_disp[
        [
            "approach", "budget", "n_runs", "val_spam_f1_mean",
            "spam_f1_mean", "spam_f1_std", "precision_mean", "recall_mean",
            "macro_f1_mean", "ap_mean", "n_pseudo_mean",
        ]
    ].copy()
    sum_disp.columns = [
        "Pendekatan", "Anggaran", "Run", "Val Spam F1",
        "Test Spam F1", "Std Spam F1", "Precision", "Recall",
        "Macro F1", "AP", "Rata2 Pseudo-Label",
    ]
    for c in ["Val Spam F1", "Test Spam F1", "Std Spam F1", "Precision", "Recall", "Macro F1", "AP"]:
        sum_disp[c] = sum_disp[c].round(4)
    sum_disp["Rata2 Pseudo-Label"] = sum_disp["Rata2 Pseudo-Label"].round(1)
    st.dataframe(sum_disp, width="stretch", hide_index=True)

    st.markdown("### Selisih Berpasangan (`Self-Training − Supervised`) per Video & Anggaran")
    p_disp = paired_df.copy()
    if sel_video != "Semua Video (5 Fold)":
        p_disp = p_disp[p_disp["test_video"] == sel_video]
    if sel_budget in ("10%", "20%"):
        b_val = float(sel_budget.replace("%", "")) / 100.0
        p_disp = p_disp[np.isclose(p_disp["budget"], b_val)]
    p_disp["budget"] = (p_disp["budget"] * 100).astype(int).astype(str) + "%"
    p_disp.columns = [
        "Fold", "Video Uji", "Anggaran", "Ambang Conf Terpilih",
        "Sup. Spam F1", "Self-Tr. Spam F1", "Delta Spam F1", "Std Delta",
        "Delta Macro F1", "Delta AP",
    ]
    for c in ["Sup. Spam F1", "Self-Tr. Spam F1", "Delta Spam F1", "Std Delta", "Delta Macro F1", "Delta AP"]:
        p_disp[c] = p_disp[c].round(4)
    st.dataframe(p_disp, width="stretch", hide_index=True)

    st.markdown("### Detail Evaluasi Terfilter (Per Fold & Seed)")
    det_disp = filtered[
        [
            "fold", "test_video", "approach", "budget", "seed",
            "conf_threshold", "decision_threshold", "n_gold", "n_pseudo",
            "spam_f1", "precision", "recall", "macro_f1", "average_precision", "support_total",
        ]
    ].copy()
    det_disp["budget"] = (det_disp["budget"] * 100).astype(int).astype(str) + "%"
    det_disp["test_video"] = det_disp["test_video"].str.replace("Youtube", "YT")
    det_disp.columns = [
        "Fold", "Video", "Model", "Angg.", "Seed",
        "Conf", "Thresh", "Gold", "Pseudo",
        "Spam F1", "Prec", "Rec", "Macro F1", "AP", "N",
    ]
    for c in ["Spam F1", "Prec", "Rec", "Macro F1", "AP"]:
        det_disp[c] = det_disp[c].round(4)
    st.dataframe(det_disp, width="stretch", hide_index=True)

    st.markdown("### Grafik Analitis & Audit Pseudo-Label")
    g1, g2 = st.columns(2)
    with g1:
        render_chart_if_exists("f1-anggaran-label.png", "Perbandingan Spam F1 per pendekatan, anggaran label, dan fold.")
    with g2:
        render_chart_if_exists("precision-recall.png", "Kurva Precision-Recall gabungan out-of-fold.")
    g3, g4 = st.columns(2)
    with g3:
        render_chart_if_exists("confusion-matrix.png", "Confusion Matrix gabungan out-of-fold (5 fold × 3 seed).")
    with g4:
        render_chart_if_exists("cakupan-pseudo-label.png", "Cakupan dan presisi pseudo-label per putaran (audit label karantina).")

    with st.expander("Tabel Audit Presisi Pseudo-Label (Pasca-Pembekuan pada Pool U Terkarantina)", expanded=True):
        a_disp = audit_df.copy()
        a_disp["budget"] = (a_disp["budget"] * 100).astype(int).astype(str) + "%"
        a_disp["pseudo_precision"] = (a_disp["pseudo_precision"] * 100).round(2)
        a_disp.columns = [
            "Anggaran", "Putaran", "Total Pseudo-Label", "Benar", "Presisi (%)",
            "Pseudo Spam", "Pseudo Non-Spam",
        ]
        st.dataframe(a_disp, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 3: Demo
# ---------------------------------------------------------------------------
SYNTHETIC_EXAMPLES = {
    "Spam — Promosi Channel": "Please subscribe to my channel and check out my new music videos!!",
    "Spam — Ajakan Hadiah Sintetis": "Free gift cards and bonus rewards, subscribe to my page and check my channel now!",
    "Non-Spam — Apresiasi Lagu": "I still love listening to this classic song, best chorus ever!",
    "Non-Spam — Nostalgia Penonton": "Watching this video again in 2026 brings back so many great memories.",
}


def page_demo() -> None:
    st.title("Demo Deteksi Komentar Spam")
    st.caption(
        "Uji inferensi langsung pada komentar baru menggunakan pipeline TF-IDF (Word 1-2 + Char 3-5) "
        "dan checkpoint terpilih protokol validasi fold."
    )

    art = get_demo_artifacts()
    meta = art.metadata

    st.info(
        f"**Sumber Checkpoint Demo:** `{meta['selected_approach']}` · Fold `{meta['fold']}` "
        f"(Validasi: `{meta['val_video']}`, Held-out Test: `{meta['test_video_heldout']}`) · "
        f"Anggaran Label `{int(meta['budget']*100)}%` · Seed `{meta['seed']}` · "
        f"Ambang Confidence `{meta['conf_threshold']}` · Ambang Klasifikasi `{meta['decision_threshold']:.2f}` · "
        f"Val Spam F1 `{meta['val_spam_f1']:.4f}`"
    )

    if "demo_input_text" not in st.session_state:
        st.session_state["demo_input_text"] = SYNTHETIC_EXAMPLES["Spam — Promosi Channel"]

    st.markdown("**Contoh Sintetis Aman (Tanpa Tautan Aktif):**")
    btn_cols = st.columns(len(SYNTHETIC_EXAMPLES))
    for col, (label, txt) in zip(btn_cols, SYNTHETIC_EXAMPLES.items()):
        if col.button(label, width="stretch"):
            st.session_state["demo_input_text"] = txt
            st.rerun()

    with st.form("demo_form", clear_on_submit=False):
        comment_text = st.text_area(
            "Masukkan teks komentar YouTube (maks. 2.000 karakter):",
            key="demo_input_text",
            height=120,
            max_chars=MAX_INFERENCE_CHARS,
            help="Teks kosong atau melebihi 2.000 karakter akan ditolak sebelum inferensi.",
        )
        submitted = st.form_submit_button("Analisis Komentar", type="primary")

    # Auto-run prediction for initial / submitted state when input is valid
    ok, err_msg, _ = validate_comment_input(comment_text)
    if submitted and not ok:
        st.error(err_msg)
        return
    if not ok:
        st.warning(err_msg)
        return

    res = predict_comment(comment_text, artifacts=art)
    st.markdown("### Hasil Prediksi")
    r1, r2, r3, r4 = st.columns(4)
    with r1:
        badge_cls = "badge-spam" if res["predicted_class"] == 1 else "badge-nonspam"
        st.markdown(
            f"<div class='kpi-card'><div class='kpi-label'>Kelas Prediksi</div>"
            f"<div class='{badge_cls}'>{res['predicted_label']}</div></div>",
            unsafe_allow_html=True,
        )
    with r2:
        st.metric("Skor Probabilitas Spam", f"{res['spam_probability']*100:.2f}%", "kelas positif = 1")
    with r3:
        st.metric("Confidence Prediksi", f"{res['confidence']*100:.2f}%", res["predicted_label"])
    with r4:
        st.metric("Ambang Keputusan Aktif", f"{res['decision_threshold']:.2f}", "dipilih via Val Spam F1")

    st.progress(min(max(res["spam_probability"], 0.0), 1.0), text=f"Probabilitas Spam: {res['spam_probability']:.4f} (ambang >= {res['decision_threshold']:.2f})")

    with st.expander("Detail Preprocessing & Penyamaran Teks", expanded=True):
        st.markdown(f"**Teks Tersamarkan (Aman):** `{res['masked_text']}`")
        st.markdown(f"**Teks Terproses ke TF-IDF:** `{res['preprocessed_text']}`")
        st.caption(f"Checkpoint aktif: `{res['checkpoint_source']}`")


# ---------------------------------------------------------------------------
# Page 4: Galeri Kesalahan
# ---------------------------------------------------------------------------
def page_galeri_kesalahan() -> None:
    st.title("Galeri Kesalahan & Audit Prediksi")
    st.caption(
        "Inspeksi False Positive (termasuk komentar dengan tautan sah) dan False Negative "
        "(termasuk spam tanpa tautan) dengan komentar tersamarkan."
    )

    oof = load_oof_predictions()
    oof = oof[oof["approach"].isin(["self_training", "supervised"])].copy()
    oof["error_type"] = np.where(
        (oof["true_class"] == 0) & (oof["pred_class"] == 1),
        "False Positive (Non-Spam -> Spam)",
        np.where(
            (oof["true_class"] == 1) & (oof["pred_class"] == 0),
            "False Negative (Spam -> Non-Spam)",
            "Prediksi Benar",
        ),
    )

    c1, c2, c3, c4 = st.columns(4)
    sel_app = c1.selectbox("Pendekatan", ["self_training", "supervised"], index=0)
    sel_bud = c2.selectbox("Anggaran Label", ["20%", "10%"], index=0)
    sel_vid = c3.selectbox("Video Uji", ["Semua Video"] + sorted(oof["test_video"].unique().tolist()), index=0)
    sel_err = c4.selectbox(
        "Jenis Kasus",
        ["Semua Kesalahan (FP + FN)", "False Positive (Non-Spam -> Spam)", "False Negative (Spam -> Non-Spam)", "Semua Prediksi"],
        index=0,
    )

    c5, c6 = st.columns([1.2, 1.8])
    sel_url = c5.selectbox("Filter Tautan (URL)", ["Semua", "Mengandung Tautan ([URL])", "Tanpa Tautan"], index=0)
    prob_range = c6.slider("Rentang Skor Probabilitas Spam", 0.0, 1.0, (0.0, 1.0), step=0.05)

    b_val = float(sel_bud.replace("%", "")) / 100.0
    sub = oof[(oof["approach"] == sel_app) & (np.isclose(oof["budget"], b_val))].copy()
    if sel_vid != "Semua Video":
        sub = sub[sub["test_video"] == sel_vid]

    # Summary before error-type filter
    fp_all = sub[(sub["true_class"] == 0) & (sub["pred_class"] == 1)]
    fn_all = sub[(sub["true_class"] == 1) & (sub["pred_class"] == 0)]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Prediksi OOF", f"{len(sub):,}", f"3 seed × video terpilih")
    m2.metric("False Positive (FP)", f"{len(fp_all):,}", f"{int(fp_all['has_url'].sum())} mengandung tautan sah")
    m3.metric("False Negative (FN)", f"{len(fn_all):,}", f"{int((~fn_all['has_url']).sum())} spam tanpa tautan")
    m4.metric("Akurasi Slice Aktif", f"{(sub['true_class']==sub['pred_class']).mean()*100:.2f}%", f"{sel_app} @ {sel_bud}")

    if sel_err == "Semua Kesalahan (FP + FN)":
        sub = sub[sub["error_type"] != "Prediksi Benar"]
    elif sel_err != "Semua Prediksi":
        sub = sub[sub["error_type"] == sel_err]

    if sel_url == "Mengandung Tautan ([URL])":
        sub = sub[sub["has_url"] == True]
    elif sel_url == "Tanpa Tautan":
        sub = sub[sub["has_url"] == False]

    sub = sub[(sub["spam_prob"] >= prob_range[0]) & (sub["spam_prob"] <= prob_range[1])]
    sub = sub.sort_values(["spam_prob"], ascending=False)

    # Deduplicate across seeds when showing representative gallery table (or keep unique record_id + seed info)
    dl_cols = [
        "fold", "test_video", "approach", "budget", "seed", "record_id",
        "true_class", "pred_class", "error_type", "spam_prob", "decision_threshold",
        "has_url", "char_len", "content_masked",
    ]
    st.download_button(
        label=f"Unduh Prediksi Tersamarkan ({len(sub):,} baris CSV)",
        data=sub[dl_cols].to_csv(index=False).encode("utf-8"),
        file_name=f"predictions_masked_{sel_app}_{sel_bud.replace('%','pct')}.csv",
        mime="text/csv",
    )

    if sub.empty:
        st.info("Tidak ada baris yang cocok dengan filter saat ini.")
        return

    # Paginated HTML-escaped wrapped table for clear reading without truncation
    per_page = 15
    total_rows = len(sub)
    total_pages = max(1, (total_rows + per_page - 1) // per_page)
    page_num = st.number_input("Halaman Tabel", min_value=1, max_value=total_pages, value=1, step=1)
    start_idx = (page_num - 1) * per_page
    end_idx = min(start_idx + per_page, total_rows)
    st.caption(f"Menampilkan baris {start_idx + 1}–{end_idx} dari {total_rows:,} baris terfilter (komentar telah disamarkan).")

    page_slice = sub.iloc[start_idx:end_idx]
    import html as _html
    rows_html = []
    for _, r in page_slice.iterrows():
        t_lbl = "Spam (1)" if r["true_class"] == 1 else "Non-Spam (0)"
        p_lbl = "Spam (1)" if r["pred_class"] == 1 else "Non-Spam (0)"
        url_flag = "Ya" if r["has_url"] else "Tidak"
        txt_safe = _html.escape(str(r["content_masked"]))
        rows_html.append(
            f"<tr>"
            f"<td class='nowrap'>{_html.escape(str(r['test_video']))}</td>"
            f"<td class='nowrap'>{int(r['seed'])}</td>"
            f"<td class='nowrap'>{t_lbl}</td>"
            f"<td class='nowrap'>{p_lbl}</td>"
            f"<td class='nowrap'>{r['spam_prob']:.3f}</td>"
            f"<td class='nowrap'>{url_flag}</td>"
            f"<td>{txt_safe}</td>"
            f"</tr>"
        )
    table_html = (
        "<table class='wrap-table'>"
        "<thead><tr><th>Video</th><th>Seed</th><th>Asli</th><th>Prediksi</th><th>Prob Spam</th><th>URL</th><th>Komentar Tersamarkan</th></tr></thead>"
        "<tbody>" + "".join(rows_html) + "</tbody></table>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
missing_files = check_required_artifacts()
if missing_files:
    show_missing_artifacts_error(missing_files)
else:
    pages = [
        st.Page(page_ikhtisar, title="Ikhtisar", url_path="ikhtisar", default=True, icon="📊"),
        st.Page(page_evaluasi, title="Evaluasi", url_path="evaluasi", icon="📈"),
        st.Page(page_demo, title="Demo", url_path="demo", icon="🧪"),
        st.Page(page_galeri_kesalahan, title="Galeri Kesalahan", url_path="galeri-kesalahan", icon="🔍"),
    ]
    nav = st.navigation(pages)
    nav.run()
