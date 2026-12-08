# Self-Training for YouTube Comment Spam Detection

**Kategori proyek:** Semi-Supervised Learning  
**Tujuan:** Mengukur apakah *self-training* iteratif berbasis *pseudo-labeling* meningkatkan deteksi spam komentar YouTube ketika hanya sebagian kecil komentar berlabel tersedia (anggaran label 10% dan 20%), menggunakan protokol uji *leave-one-video-out* (LOVO) 5 fold pada video yang belum pernah dilihat saat pelatihan.

---

## 1. Ringkasan Hasil & Model Terpilih

Berdasarkan seluruh eksperimen terukur pada 5 fold LOVO × 3 seed (`42, 123, 2026`), pendekatan **`self_training`** (TF-IDF Word 1–2 + Char-WB 3–5 + Logistic Regression `C=2.0`, bobot pseudo-label `0,5` < bobot gold `1,0`, maksimal 3 putaran) mengungguli baseline `supervised` dan `majority` pada kedua anggaran label:

| Pendekatan | Anggaran Label | Jumlah Run | Val Spam F1 (Mean ± Std) | Test Spam F1 (Mean ± Std) | Precision | Recall | Macro F1 | Average Precision (AP) | Rata-rata Pseudo-Label |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `majority` | 10% | 15 | 0,1407 ± 0,2913 | 0,1333 ± 0,2760 | 0,1000 | 0,2000 | 0,3281 | 0,5112 | 0,0 |
| `supervised` | 10% | 15 | 0,9061 ± 0,0321 | 0,8838 ± 0,0749 | 0,9185 | 0,8685 | 0,8855 | 0,9676 | 0,0 |
| **`self_training`** | **10%** | **15** | **0,9107 ± 0,0272** | **0,9069 ± 0,0200** | **0,9280** | **0,8930** | **0,9054** | **0,9713** | **154,7** |
| `majority` | 20% | 15 | 0,1407 ± 0,2913 | 0,1333 ± 0,2760 | 0,1000 | 0,2000 | 0,3281 | 0,5112 | 0,0 |
| `supervised` | 20% | 15 | 0,9204 ± 0,0176 | 0,9136 ± 0,0252 | 0,9271 | 0,9048 | 0,9118 | 0,9757 | 0,0 |
| **`self_training`** | **20%** | **15** | **0,9221 ± 0,0174** | **0,9143 ± 0,0253** | **0,9327** | **0,9015** | **0,9128** | **0,9762** | **119,8** |
| `supervised_all` (Pembanding) | 100% | 5 | 0,9449 ± 0,0176 | 0,9122 ± 0,0315 | 0,9083 | 0,9247 | 0,9079 | 0,9841 | 0,0 |

**Temuan utama:**
- **Dampak terbesar muncul pada kondisi minim label (10%):** `self_training` meningkatkan rata-rata Test Spam F1 sebesar **+0,0231** (+2,31 poin persentase, dari `0,8838` menjadi `0,9069`) sekaligus menurunkan simpangan baku lintas fold dan seed secara drastis dari `0,0749` menjadi `0,0200`. Pada Fold 2 (`Youtube03-LMFAO`), `self_training` memperbaiki kegagalan `supervised` 10% dari `0,8188` menjadi `0,9085` (**+0,0897**).
- **Pada anggaran 20%:** `self_training` tetap unggul tipis atas `supervised` (`0,9143` vs `0,9136` Spam F1; `0,9762` vs `0,9757` AP) dan menyamai capaian Test Spam F1 model pembanding berlabel penuh `supervised_all` (`0,9122`), meskipun `supervised_all` memiliki AP (`0,9841`) dan Val Spam F1 (`0,9449`) yang lebih tinggi.
- **Model & checkpoint demo terpilih:** Berdasarkan rata-rata Spam F1 validasi protokol fold pada anggaran 20% (`self_training` `0,9221` vs `supervised` `0,9204`), checkpoint demo yang dipilih adalah **`self_training` Fold 1** (validasi: `Youtube03-LMFAO`, held-out test: `Youtube02-KatyPerry`, `seed=123`, `conf_threshold=0.80`, `decision_threshold=0.45`, Val Spam F1 = `0,9464`, Val AP = `0,9880`). Jalur checkpoint: [demo_model.joblib](artifacts/models/demo_model.joblib), [demo_vectorizer.joblib](artifacts/models/demo_vectorizer.joblib), dan [model_metadata.json](artifacts/models/model_metadata.json).

---

## 2. Dataset, Audit Duplikat, dan Protokol Pencegahan Kebocoran

### 2.1 Sumber, Lisensi, dan Verifikasi SHA-256
Korpus berasal dari **UCI YouTube Spam Collection** (Alberto dan Lochter, 2015 · DOI `10.24432/C58885` · Lisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Seluruh 5 file CSV di `dataset/` diverifikasi menggunakan digest SHA-256 sebelum diproses:

| File di `dataset/` | Video Sumber | Record | Spam (`1`) | Non-Spam (`0`) | SHA-256 Terverifikasi |
|---|---|---:|---:|---:|---|
| [Youtube01-Psy.csv](dataset/Youtube01-Psy.csv) | Psy - Gangnam Style | 350 | 175 | 175 | `19797e6c77690e3c8809cfd2853ae7341390636367ba66cf5d4f4083f0b88535` |
| [Youtube02-KatyPerry.csv](dataset/Youtube02-KatyPerry.csv) | Katy Perry - Roar | 350 | 175 | 175 | `902c614f8ef24f987d6f614d7e6111aa5160b89a0646b68e007bd6044a3d123b` |
| [Youtube03-LMFAO.csv](dataset/Youtube03-LMFAO.csv) | LMFAO - Party Rock Anthem | 438 | 236 | 202 | `702ef589860a1831956f527760a3d9737ef8a07ab36c7de35b92b8898b8c3928` |
| [Youtube04-Eminem.csv](dataset/Youtube04-Eminem.csv) | Eminem - Love The Way You Lie | 448 | 245 | 203 | `92f54eb6b22fdf3b7ae85e1f500e5aa7442edd025e504b988a97078756187e76` |
| [Youtube05-Shakira.csv](dataset/Youtube05-Shakira.csv) | Shakira - Waka Waka | 370 | 174 | 196 | `1d8ab47b71e8037c51183b2fc62f0591a48a4b54f3a4f5d9d3043113b274e98e` |
| **Total Korpus** | **5 Video** | **1.956** | **1.005** | **951** | Semua cocok (`sha256_verified = true`) |

### 2.2 Skema, Unit Observasi, dan Hasil EDA
- **Unit observasi:** Satu baris komentar YouTube (`record_id` unik per baris).
- **Target & Fitur:** Hanya `CONTENT` digunakan sebagai input teks model dan `CLASS` (`1` = Spam, `0` = Non-Spam) sebagai target. Kolom `AUTHOR`, `COMMENT_ID`, `DATE` (memiliki 245 nilai kosong), dan `video_id` dikeluarkan dari fitur; `video_id` hanya digunakan untuk pengelompokan dan pemisahan fold LOVO.
- **Aturan Pembersihan & Penyamaran:**
  - Pembersihan untuk model (`preprocess_for_model` di [src/features.py](src/features.py)): dekode entitas HTML (`&amp;`, `&quot;`, dll.), hapus artefak BOM/zero-width (`\ufeff`, `\u200b`, `\xa0`), hapus tag HTML pembungkus, pertahankan tanda baca dan emoji, serta ganti URL/domain dengan token `__URL__` agar model memanfaatkan sinyal keberadaan tautan tanpa menghafal alamat tertentu.
  - Penyamaran tampilan (`mask_for_display`): URL diganti `[URL]`, email diganti `[EMAIL]`, dan handle `@username` diganti `@[USER]` sebelum ditampilkan di UI/laporan atau diekspor.
- **Profil Distribusi EDA** ([eda_summary.json](artifacts/processed/eda_summary.json)):
  - Teks kosong setelah pembersihan: `0`. Panjang karakter: min `2`, median `46,0`, rata-rata `91,90`, P95 `388,25`, maks `1.112`.
  - Teks unik mentah: `1.760`; unik ter-normalisasi eksak: `1.721`; grup duplikat/near-duplikat (cosine char 3–5 ≥ `0,93`): `1.618` grup unik (`96` grup multi-baris mencakup `434` record, `44` grup muncul lintas video, **`0` konflik label**).
  - Keberadaan URL: `281` komentar (`270` spam, `11` non-spam), dengan variasi tajam antar video (spam ber-URL di Katy Perry `56,0%` vs LMFAO hanya `5,93%`).

### 2.3 Protokol Split LOVO, Rekonsiliasi Audit Duplikat, dan Karantina Label
Setiap fold menahan 1 video sebagai **Test** (utuh, prioritas 1), 1 video rotasi tetap sebagai **Validation** (prioritas 2, grup duplikat yang bocor dari Test dibuang), dan 3 video sebagai **Train Pool** (prioritas 3, grup duplikat dari Test/Val dibuang, lalu dipilih 1 wakil per grup duplikat setara pada data kerja agar duplikat berulang tidak mendistorsi anggaran label maupun pseudo-labeling):

| Fold | Video Test | Video Val | Test Final (Spam/Non) | Val Awal → Final (Drop Leak) | Train Awal → Tanpa Leak → Pool Final (Drop Intra-Dup) |
|---:|---|---|---:|---:|---:|
| 0 | `Youtube01-Psy` | `Youtube02-KatyPerry` | 350 (175/175) | 350 → **343** (-7) | 1.256 → 1.212 (-44) → **936** (-276) |
| 1 | `Youtube02-KatyPerry` | `Youtube03-LMFAO` | 350 (175/175) | 438 → **422** (-16) | 1.168 → 1.078 (-90) → **970** (-108) |
| 2 | `Youtube03-LMFAO` | `Youtube04-Eminem` | 438 (236/202) | 448 → **410** (-38) | 1.070 → 997 (-73) → **930** (-67) |
| 3 | `Youtube04-Eminem` | `Youtube05-Shakira` | 448 (245/203) | 370 → **330** (-40) | 1.138 → 989 (-149) → **959** (-30) |
| 4 | `Youtube05-Shakira` | `Youtube01-Psy` | 370 (174/196) | 350 → **344** (-6) | 1.236 → 1.045 (-191) → **986** (-59) |

- **Anggaran & Karantina Label Pool U:** Untuk tiap fold dan seed (`42, 123, 2026`), `train_pool` dipecah secara terstratifikasi menjadi anggaran **10%** dan **20%** berlabel (`L`) di [label_budgets.csv](artifacts/processed/label_budgets.csv). Pipeline pelatihan hanya menerima ID dan teks pool `U` dari [unlabeled_pool_texts.csv](artifacts/processed/unlabeled_pool_texts.csv), sedangkan label asli pool `U` dikarantina di [quarantined_u_labels.csv](artifacts/processed/quarantined_u_labels.csv) dan baru dibaca setelah konfigurasi eksperimen dibekukan untuk audit presisi pseudo-label.

---

## 3. Arsitektur, Parameter, dan Protokol Self-Training

- **Representasi Fitur ([src/features.py](src/features.py)):** `FeatureUnion` gabungan **Word TF-IDF** (`ngram_range=(1, 2)`, `min_df=2`, `max_features=12000`, `sublinear_tf=True`, mempertahankan token `__URL__` dan tanda baca `!?`) dan **Character-WB TF-IDF** (`ngram_range=(3, 5)`, `min_df=3`, `max_features=20000`, `sublinear_tf=True`). Vectorizer di-fit **hanya pada teks `train_pool` yang diizinkan** (tanpa label, tanpa teks validation/test) dan dipakai bersama oleh `supervised`, `self_training`, dan `supervised_all` agar efek penambahan pseudo-label terisolasi secara adil.
- **Model Dasar ([src/models.py](src/models.py)):** `LogisticRegression(C=2.0, max_iter=1000, solver="lbfgs")` dan baseline `MajorityClassifier` dari frekuensi kelas `L`.
- **Aturan Self-Training:**
  1. Maksimal **3 putaran** pseudo-labeling (`max_rounds = 3`).
  2. Setiap putaran memilih prediksi dari sisa `U` dengan probabilitas ≥ ambang confidence (`0,80` / `0,90` / `0,95`) dengan batas per kelas per putaran (`max(20, floor(0,25 × |U_awal|))`).
  3. Sampel yang sudah dipilih dihapus dari daftar kandidat agar tidak pernah dipilih ulang.
  4. Sampel pseudo-label diberi bobot `0,5` (< bobot gold `1,0`).
  5. Berhenti lebih awal jika tidak ada sampel terpilih atau Spam F1 validasi memburuk (`< best_val_f1 - 1e-6`).
- **Seleksi & Perangkat:** Pada tiap `(fold, budget)`, ambang confidence (`0,80/0,90/0,95`) dan ambang keputusan klasifikasi (`0,30..0,70` langkah `0,05`) dipilih berdasarkan rata-rata Spam F1 pada partisi validation di fold tersebut. Seluruh eksperimen dijalankan pada **CPU** (`AMD64 Family 25 Model 80`, Windows 11, Python `3.12.10`, `scikit-learn 1.9.1`, `pandas 3.1.2`, `numpy 2.5.5`) dengan total durasi **26,91 detik** ([run_manifest.json](artifacts/metrics/run_manifest.json)).

### Ablasi Ambang Confidence & Audit Presisi Pseudo-Label (Pasca-Pembekuan)
Rata-rata skor validation lintas 5 fold dari [val_threshold_sweep.csv](artifacts/metrics/val_threshold_sweep.csv):

| Anggaran | Pendekatan | Ambang Confidence | Mean Val F1 (@0,50) | Mean Val F1 (Ambang Terpilih) | Mean Val AP |
|---|---|---:|---:|---:|---:|
| 10% | `supervised` | — | 0,8947 | 0,9061 | 0,9684 |
| 10% | **`self_training`** | **`0,80`** | **0,9027** | **0,9107** | **0,9697** |
| 10% | `self_training` | `0,90` | 0,8972 | 0,9061 | 0,9682 |
| 10% | `self_training` | `0,95` | 0,8957 | 0,9067 | 0,9685 |
| 20% | `supervised` | — | 0,9142 | 0,9204 | 0,9772 |
| 20% | **`self_training`** | **`0,80`** | 0,9156 | **0,9221** | **0,9776** |
| 20% | `self_training` | `0,90` | **0,9162** | 0,9207 | 0,9774 |
| 20% | `self_training` | `0,95` | 0,9149 | 0,9203 | 0,9771 |

Ambang `0,80` terpilih di 9 dari 10 kombinasi `(fold, budget)` (hanya Fold 4 pada 10% yang memilih `0,95`). Pada `0,90` dan `0,95`, probabilitas regresi logistik dengan data berlabel kecil masih konservatif sehingga hampir hanya memilih komentar spam dan gagal memperluas cakupan kelas non-spam. Sebaliknya, pada konfigurasi terpilih, audit terhadap label terkarantina di [pseudo_label_audit_selected.csv](artifacts/metrics/pseudo_label_audit_selected.csv) menunjukkan **presisi pseudo-label >96,8% di setiap putaran**:

| Anggaran | Putaran | Total Pseudo-Label (15 Run) | Benar (vs Karantina U) | Presisi Pseudo-Label | Pseudo Spam | Pseudo Non-Spam |
|---|---:|---:|---:|---:|---:|---:|
| 10% | 1 | 1.303 | 1.298 | **99,62%** | 887 | 416 |
| 10% | 2 | 653 | 645 | **98,77%** | 377 | 276 |
| 10% | 3 | 365 | 359 | **98,36%** | 192 | 173 |
| 20% | 1 | 1.671 | 1.658 | **99,22%** | 945 | 726 |
| 20% | 2 | 126 | 122 | **96,83%** | 48 | 78 |

---

## 4. Evaluasi Per Video, Confusion Matrix OOF, dan Analisis Kesalahan

### 4.1 Perbedaan Berpasangan (`Self-Training − Supervised`) per Video Uji
Dari [paired_differences_by_video.csv](artifacts/metrics/paired_differences_by_video.csv) (rata-rata lintas 3 seed per fold):

| Fold | Video Uji (Support) | Anggaran | Ambang Conf | Supervised F1 | Self-Training F1 | Δ Spam F1 (Mean ± Std) | Δ Macro F1 | Δ AP |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | `Youtube01-Psy` (350) | 10% | 0,80 | 0,8704 | **0,8786** | +0,0082 ± 0,0209 | +0,0065 | +0,0131 |
| 0 | `Youtube01-Psy` (350) | 20% | 0,80 | 0,8726 | **0,8738** | +0,0012 ± 0,0021 | +0,0009 | +0,0032 |
| 1 | `Youtube02-KatyPerry` (350) | 10% | 0,80 | 0,9059 | **0,9146** | +0,0087 ± 0,0106 | +0,0125 | +0,0017 |
| 1 | `Youtube02-KatyPerry` (350) | 20% | 0,80 | 0,9103 | 0,9103 | 0,0000 ± 0,0000 | 0,0000 | 0,0000 |
| 2 | `Youtube03-LMFAO` (438) | 10% | 0,80 | 0,8188 | **0,9085** | **+0,0897 ± 0,1608** | +0,0684 | +0,0020 |
| 2 | `Youtube03-LMFAO` (438) | 20% | 0,80 | **0,9242** | 0,9219 | -0,0023 ± 0,0021 | -0,0007 | -0,0006 |
| 3 | `Youtube04-Eminem` (448) | 10% | 0,80 | 0,9150 | **0,9237** | +0,0088 ± 0,0152 | +0,0119 | +0,0018 |
| 3 | `Youtube04-Eminem` (448) | 20% | 0,80 | 0,9415 | **0,9439** | +0,0023 ± 0,0040 | +0,0031 | +0,0002 |
| 4 | `Youtube05-Shakira` (370) | 10% | 0,95 | 0,9090 | 0,9090 | 0,0000 ± 0,0000 | 0,0000 | 0,0000 |
| 4 | `Youtube05-Shakira` (370) | 20% | 0,80 | 0,9193 | **0,9216** | +0,0022 ± 0,0039 | +0,0019 | -0,0005 |

### 4.2 Matriks Kebingungan Out-of-Fold & Pola Kesalahan
Agregasi prediksi *out-of-fold* dari [oof_predictions.csv](artifacts/metrics/oof_predictions.csv) (untuk anggaran 10% & 20%, total denominator `N = 5.868` = 1.956 komentar × 3 seed; untuk `supervised_all`, `N = 1.956`):

| Model & Anggaran | N | TN | FP (Mengandung URL) | FN (Tanpa URL) | TP |
|---|---:|---:|---:|---:|---:|
| `supervised` (10%) | 5.868 | 2.597 | 256 (22) | 410 (364) | 2.605 |
| `self_training` (10%) | 5.868 | 2.629 | 224 (23) | 323 (279) | 2.692 |
| `supervised` (20%) | 5.868 | 2.633 | 220 (24) | 284 (246) | 2.731 |
| `self_training` (20%) | 5.868 | 2.652 | 201 (23) | 297 (259) | 2.718 |
| `supervised_all` (100%) | 1.956 | 853 | 98 (9) | 75 (67) | 930 |

**Analisis kasus sukses & gagal (`self_training` 20%):**
- **False Positive berisi tautan sah (`23` dari `201` FP):** Komentar penggemar yang menyertakan judul resmi beserta tautan YouTube video itu sendiri — misalnya `"Katy Perry - Roar (Official): [URL]"` (`spam_prob = 0,833–0,865`) dan `"PSY - GANGNAM STYLE (강남스타일) M/V: [URL]"` (`spam_prob = 0,744–0,789`) — terpicu positif palsu karena token `__URL__` sangat berkorelasi dengan spam (`270` spam vs hanya `11` non-spam di korpus).
- **False Negative berupa spam tanpa tautan (`259` dari `297` FN):** Spam promosi terselubung atau ajakan singkat tanpa URL, seperti `"Check me out! I'm kyle. I rap so yeah"` (`spam_prob = 0,440`), `"sub me if you dont like the song"` (`0,471`), dan `"Follow me on twitter & IG : __killuminati94"` (`0,405`), jatuh tipis di bawah ambang keputusan atau menggunakan frasa yang jarang muncul di pool berlabel.

### 4.3 Keterbatasan & Asumsi
1. **Generalisasi terbatas pada 5 video musik:** Seluruh korpus hanya mencakup 5 video musik populer tahun 2013–2015 dalam bahasa Inggris dominan; performa pada domain video lain (tutorial, berita, gaming, bahasa non-Inggris) belum teruji.
2. **Asumsi fitur teks-only:** Mengeluarkan `AUTHOR`, `DATE`, dan metadata akun meniru skenario moderasi murni berbasis isi komentar, tetapi menghilangkan sinyal perilaku akun spam berulang.
3. **Shift antar-video:** Video yang kaya tautan spam (`KatyPerry`, `Psy`) vs minim tautan (`LMFAO`) menyebabkan ambang keputusan optimal sedikit bervariasi antar fold (`0,40–0,55`).

---

## 5. Grafik Analitis, Tangkapan Layar Aplikasi, dan QA

### 5.1 Tautan Grafik Wajib (`figures/`)
- [kelas-per-video.png](figures/kelas-per-video.png) (`1850×1226 px`, 200 dpi) — Jumlah Spam vs Non-Spam per sumber video.
- [f1-anggaran-label.png](figures/f1-anggaran-label.png) (`2149×1278 px`, 200 dpi) — Perbandingan Spam F1 lintas pendekatan, anggaran label, dan fold LOVO.
- [precision-recall.png](figures/precision-recall.png) (`1847×1253 px`, 200 dpi) — Kurva Precision-Recall gabungan *out-of-fold* (agregasi prediksi OOF 5 fold × 3 seed) beserta titik operasi aktual.
- [confusion-matrix.png](figures/confusion-matrix.png) (`2451×1064 px`, 200 dpi) — Matriks kebingungan *out-of-fold* (`Supervised 10%`, `Self-Training 10%`, `Self-Training 20%`, masing-masing `N=5.868`).
- [cakupan-pseudo-label.png](figures/cakupan-pseudo-label.png) (`2135×1204 px`, 200 dpi) — Jumlah, komposisi Spam/Non-Spam, dan presisi audit pseudo-label per putaran.

### 5.2 Tangkapan Layar Aplikasi Streamlit & Tabel QA (`streamlit/screenshots/`)
Seluruh halaman ditangkap dengan Playwright Chromium dalam dua format: `streamlit/screenshots/full page/` (lebar **1.440 CSS px**, skala **2×** dengan ekspansi tinggi konten penuh) dan `streamlit/screenshots/16 9/` (**1920×1080 CSS px**, skala **2×** = `3840×2160` px) ([screenshots_qa.json](streamlit/screenshots/screenshots_qa.json)).

| Full Page | 16:9 | Rute | Dimensi Full Page | Keadaan Saat Ditangkap | Verifikasi QA | Status |
|---|---|---|---:|---|---|---|
| [01-ikhtisar-full-page.png](<streamlit/screenshots/full page/01-ikhtisar-full-page.png>) | [01-ikhtisar-16-9.png](<streamlit/screenshots/16 9/01-ikhtisar-16-9.png>) | `/` (`Ikhtisar`) | `2880×3828` | Ringkasan sumber, SHA-256, grafik kelas per video, profil korpus, dan rekonsiliasi 5 fold | `overflow=False`, `page_err=0`, `console_err=0` | **PASS** |
| [02-evaluasi-full-page.png](<streamlit/screenshots/full page/02-evaluasi-full-page.png>) | [02-evaluasi-16-9.png](<streamlit/screenshots/16 9/02-evaluasi-16-9.png>) | `/evaluasi` | `2880×5646` | Filter `Semua Pendekatan/Anggaran/Video`, tabel ringkas & berpasangan, 4 grafik, tabel audit | `overflow=False`, `page_err=0`, semua kolom & grafik utuh | **PASS** |
| [03-demo-full-page.png](<streamlit/screenshots/full page/03-demo-full-page.png>) | [03-demo-16-9.png](<streamlit/screenshots/16 9/03-demo-16-9.png>) | `/demo` | `2880×2208` | Contoh sintetis tanpa tautan aktif (`Spam — Ajakan Hadiah Sintetis`) dikirim & hasil muncul (`Spam 94,50%`) | `overflow=False`, `page_err=0`, hasil cocok dengan `src.inference` (`0,9450`, thresh `0,45`) | **PASS** |
| [04-galeri-kesalahan-full-page.png](<streamlit/screenshots/full page/04-galeri-kesalahan-full-page.png>) | [04-galeri-kesalahan-16-9.png](<streamlit/screenshots/16 9/04-galeri-kesalahan-16-9.png>) | `/galeri-kesalahan` | `2880×3006` | Slice `self_training` 20%, seluruh error (498 baris: 201 FP, 297 FN), komentar tersamarkan | `overflow=False`, `page_err=0`, unduhan CSV aktif (`124.360` byte) | **PASS** |

*Catatan teknis console browser:* Pada akses langsung sub-rute `/evaluasi`, `/demo`, dan `/galeri-kesalahan` dari tab baru, Streamlit frontend mencatat 2 request 404 internal (`<subroute>/_stcore/health` dan `host-config`), namun seluruh halaman merender utuh tanpa error JS (`page_errors = []`) maupun gangguan fungsi, dan navigasi antarhalaman lewat sidebar berjalan mulus tanpa error.

---

## 6. Reproduksi End-to-End & Verifikasi Bersih

### 6.1 Lingkungan & Perintah Eksekusi
Seluruh paket yang terpasang dibekukan pada [requirements.txt](requirements.txt) (Python `3.12.10` di `.venv`). Jalankan seluruh perintah berikut dari root proyek:

```powershell
# 1. Buat virtual environment & pasang dependensi
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Jalankan smoke test terisolasi (input sintetis kecil di direktori sementara)
.\.venv\Scripts\python.exe -m src.smoke_test

# 3. Persiapan data, verifikasi SHA-256, EDA, audit duplikat, split LOVO & karantina U
.\.venv\Scripts\python.exe -m src.data_prep

# 4. Training, validasi, evaluasi test, audit pseudo-label & ekspor checkpoint demo
.\.venv\Scripts\python.exe -m src.train_eval

# 5. Ekspor 5 grafik PNG analitis
.\.venv\Scripts\python.exe -m scripts.export_charts

# 6. Jalankan aplikasi Streamlit interaktif
.\.venv\Scripts\python.exe -m streamlit run streamlit/app.py

# 7. (Opsional) Reproduksi tangkapan layar QA full-page Playwright
.\.venv\Scripts\python.exe -m scripts.capture_screenshots
```

### 6.2 Ringkasan Verifikasi Akhir
- **Smoke test & determinisme split (`python -m src.smoke_test`):** Lolos (`SMOKE TEST PASSED`); menguji parsing CSV kutipan/multibaris, determinisme `fold_splits.csv` & `label_budgets.csv` saat dijalankan ulang, isolasi label pool `U`, validasi input kosong/terlalu panjang/non-string, dan penanganan error skema CSV tidak valid.
- **Kesesuaian Demo vs Pipeline Inferensi:** Untuk contoh sintetis `"Free gift cards and bonus rewards, subscribe to my page and check my channel now!"`, `src.inference.predict_comment()` menghasilkan `Spam` (`spam_probability = 0.9450`, `decision_threshold = 0.45`), identik dengan tampilan `94.50%` pada [03-demo-full-page.png](<streamlit/screenshots/full page/03-demo-full-page.png>).
- **Verifikasi Rute, Unduhan, & Tautan:** Keempat rute Streamlit diverifikasi baik melalui navigasi sidebar maupun akses URL langsung; unduhan CSV pada `Galeri Kesalahan` menghasilkan [predictions_masked_self_training_20pct.csv](artifacts/metrics/oof_predictions.csv) versi tersamarkan berukuran `124.360` byte; seluruh tautan relatif artefak, grafik, dan screenshot dalam laporan ini telah diperiksa keberadaannya.
