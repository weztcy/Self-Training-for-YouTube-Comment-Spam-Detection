# Self-Training for YouTube Comment Spam Detection

**Kategori proyek** · Semi-Supervised Learning

Ukur apakah self-training membantu mendeteksi spam komentar ketika hanya sebagian komentar berlabel. Lima sumber video memungkinkan pengujian pada video yang tidak pernah digunakan dalam pelatihan.

## 1. Ruang lingkup dan persiapan

Jalankan proyek ini sampai model terlatih, evaluasi terukur, aplikasi Streamlit berfungsi, seluruh PNG diverifikasi, dan `final_report.md` berisi hasil aktual. Kerjakan dari folder tempat `TASK.md` berada. Gunakan judul bahasa Inggris di atas untuk aplikasi dan laporan, serta Bahasa Indonesia untuk penjelasan pengguna.

- Periksa ruang disk, Python yang kompatibel dengan pustaka, RAM dan ketersediaan GPU. Buat virtual environment dan bekukan versi dependensi yang berhasil dipakai dalam `requirements.txt`. Simpan seed, parameter, perangkat dan versi paket. Pakai profil CPU ringan bila perlu dan laporkan kapasitas pelatihan yang benar-benar digunakan.
- Sediakan jalur Python yang bisa dijalankan ulang dari root untuk persiapan, training/evaluasi, ekspor grafik dan tangkapan layar. Buat smoke run dengan input kecil yang sengaja dipisahkan dari eksperimen penuh. Tangani encoding UTF-8, path Windows dan Linux, seed, kegagalan baca dan format yang tidak valid.
- Perlakukan file dalam `dataset/` sebagai sumber. Verifikasi SHA-256 dalam tabel lalu simpan data olahan, ID/split, catatan duplikat dan mapping label di `artifacts/`. Simpan jumlah data sebelum dan setelah setiap perubahan. Definisikan unit observasi, target atau sasaran generasi, batasan penggunaan serta metrik utama.
- Jalankan EDA sebelum training. Simpan ringkasan ukuran, isi kosong, duplikat, distribusi panjang dan label atau atribut, serta potensi kebocoran dan mismatch lintas split. Gunakan diagnosis test untuk pelaporan setelah protokol dibekukan. Fit preprocessing yang dipelajari hanya pada partisi train yang diizinkan.
- Setelah pelatihan, simpan checkpoint/model, tokenizer atau vectorizer, skema output, log training, tabel metrik dan prediksi evaluasi. Catat konfigurasi final serta cara pemilihan model. Masukkan model terpilih dan preprocessing yang sama ke aplikasi. Jika kandidat utama kalah dari baseline, laporkan hasil keduanya dan jelaskan model yang didemokan.

## 2. Dataset lokal dan sumber

**YouTube Spam Collection** · Bahasa Inggris dominan · 1.956 komentar dari 5 video, terdiri dari 1.005 spam dan 951 non-spam

| File di `dataset/` | Isi terverifikasi | SHA-256 |
|---|---|---|
| [Youtube01-Psy.csv](dataset/Youtube01-Psy.csv) | 350 record | `19797e6c77690e3c8809cfd2853ae7341390636367ba66cf5d4f4083f0b88535` |
| [Youtube02-KatyPerry.csv](dataset/Youtube02-KatyPerry.csv) | 350 record | `902c614f8ef24f987d6f614d7e6111aa5160b89a0646b68e007bd6044a3d123b` |
| [Youtube03-LMFAO.csv](dataset/Youtube03-LMFAO.csv) | 438 record | `702ef589860a1831956f527760a3d9737ef8a07ab36c7de35b92b8898b8c3928` |
| [Youtube04-Eminem.csv](dataset/Youtube04-Eminem.csv) | 448 record | `92f54eb6b22fdf3b7ae85e1f500e5aa7442edd025e504b988a97078756187e76` |
| [Youtube05-Shakira.csv](dataset/Youtube05-Shakira.csv) | 370 record | `1d8ab47b71e8037c51183b2fc62f0591a48a4b54f3a4f5d9d3043113b274e98e` |

- [UCI YouTube Spam Collection](https://archive.ics.uci.edu/dataset/380/youtube%2Bspam%2Bcollection) dan [arsip sumber](https://archive.ics.uci.edu/static/public/380/youtube+spam+collection.zip). Data berlisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Kreditkan Alberto dan Lochter (2015), DOI 10.24432/C58885.

## 3. Protokol proyek dan halaman aplikasi

### Data, fitur, dan eksperimen

1. Gabungkan lima CSV dengan parser CSV yang mendukung kutipan dan baris majemuk. Ambil `CONTENT` sebagai teks dan `CLASS` sebagai target (`1` spam, `0` non-spam). Ambil `video_id` dari nama file untuk pemisahan dan pengelompokan. Keluarkan `AUTHOR`, `COMMENT_ID`, `DATE`, dan `video_id` dari fitur. Samarkan akun dan tautan saat menampilkan contoh.
2. Profilkan kelas per video, panjang karakter, frekuensi tautan, duplikat normalisasi, label konflik dan teks kosong. Pertahankan petunjuk seperti pola URL dan tanda baca dalam fitur. Pertimbangkan token pengganti untuk URL agar model tidak menghafal alamat tertentu.
3. Jalankan leave-one-video-out dengan lima fold. Di setiap fold, gunakan satu video sebagai test, satu dari empat video tersisa sebagai validation menurut rotasi tetap, dan tiga sebagai pool train. Audit grup berisi teks yang sama atau hampir sama. Prioritaskan test, lalu validation, dan keluarkan duplikat lintas partisi dari sisi train atau validation yang lebih rendah prioritasnya. Pilih satu wakil untuk duplikat setara di data kerja apabila diperlukan. Laporkan rekonsiliasi per fold.
4. Untuk setiap fold dan seed 42, 123, 2026, buat dua anggaran label bertingkat, 10% dan 20% dari pool latih setelah audit, dengan stratifikasi kelas. Simpan ID anggaran. Sembunyikan label pool U pada file terpisah untuk audit setelah eksperimen. Ekspor hanya ID dan teks ke pipeline pseudo-labeling.
5. Bandingkan majority, logistic regression dengan TF-IDF word/character n-gram pada data berlabel, dan self-training dengan keluarga model yang sama. Fit TF-IDF pada teks latih yang sama untuk kedua model utama agar efek label dapat dibandingkan. Lakukan maksimal tiga putaran pseudo-labeling: pilih prediksi confidence tinggi dengan batas per kelas, cegah pemilihan ulang, gunakan bobot pseudo-label di bawah gold, dan hentikan jika tidak ada data terpilih atau skor validation memburuk. Bandingkan ambang confidence 0,80/0,90/0,95 pada validation. Tambahkan model dengan semua label train sebagai pembanding.
6. Pilih konfigurasi dan ambang klasifikasi dengan F1 spam validation di tiap fold. Laporkan F1 spam, precision, recall, macro-F1, average precision (AP), confusion matrix, dan perbedaan berpasangan self-training terhadap supervised per video dan anggaran. Ringkas variasi seed dan fold. Setelah konfigurasi dibekukan, audit presisi pseudo-label memakai label tersembunyi. Periksa false positive yang berisi tautan sah dan false negative berupa spam tanpa tautan. Bahas generalisasi yang terbatas karena korpus hanya mencakup lima video.

### Grafik PNG wajib

- `kelas-per-video.png` untuk jumlah spam dan non-spam per sumber.
- `f1-anggaran-label.png` untuk perbandingan pendekatan dan variasi antar fold.
- `precision-recall.png` untuk skor dan ambang pada fold uji, atau gabungan prediksi out-of-fold dengan metode agregasi dijelaskan.
- `confusion-matrix.png` untuk prediksi out-of-fold dengan fold dan anggaran aktif tercatat.
- `cakupan-pseudo-label.png` untuk jumlah dan komposisi pseudo-label per putaran.

### Konten tiap halaman Streamlit

- **Ikhtisar** menampilkan sumber, komposisi komentar, pembagian video, dan jumlah data yang dipakai setelah audit.
- **Evaluasi** menyediakan filter pendekatan, anggaran label dan video uji, serta grafik performa dan tabel metrik.
- **Demo** menerima komentar baru dan menampilkan kelas, skor spam, serta ambang. Gunakan checkpoint demo yang dipilih menggunakan validasi protokol fold dan tulis sumber checkpoint. Sediakan contoh sintetis tanpa tautan aktif.
- **Galeri Kesalahan** menyediakan filter video, false positive/negative dan confidence, dengan tabel komentar tersamarkan serta unduhan prediksi evaluasi yang aman.

## 4. Struktur hasil dan cara menjalankan

Gunakan struktur berikut dari root proyek. Tambahkan modul seperlunya dan dokumentasikan perintah yang benar-benar telah diuji di `final_report.md`.

```text
TASK.md
dataset/                           file sumber yang sudah tersedia
src/                               persiapan, training, evaluasi dan inferensi bersama
scripts/                           utilitas ekspor grafik dan tangkapan layar
artifacts/
  processed/                       data kerja dan manifest split
  models/                          checkpoint serta tokenizer atau pipeline
  metrics/                         tabel hasil, log eksperimen dan prediksi
visualizations/                    grafik analitis PNG
.streamlit/config.toml             konfigurasi tema
app.py                             entry point aplikasi multipage
screenshots/                       tangkapan layar aplikasi PNG
requirements.txt                   versi dependensi yang dapat dipasang ulang
final_report.md                    laporan hasil akhir proyek
```

- Sediakan urutan perintah instalasi, persiapan data, training, evaluasi, ekspor chart, jalankan aplikasi, dan tangkap layar. Jalankan aplikasi dari root dengan `python -m streamlit run app.py`. Beri pesan yang dapat ditindaklanjuti saat model atau tabel metrik hilang.
- Gunakan metrik yang sudah disimpan untuk halaman evaluasi dan muat checkpoint lokal untuk demo interaktif. Gunakan caching untuk model atau data besar. Validasi input kosong, terlalu panjang dan format salah. Tetapkan batas yang eksplisit, pertahankan status form secara wajar, dan tampilkan label serta satuan metrik. Uji bahwa filter dan unduhan menghasilkan data yang sesuai.
- Tetapkan `[theme]` dengan `base = "dark"` pada `.streamlit/config.toml`. Terapkan tema gelap pula pada chart, legenda, tabel dan input. Gunakan navigasi jelas, kontras teks yang terbaca, layout tanpa overflow horizontal, dan halaman demonstrasi yang langsung dapat digunakan. Uji seluruh rute dari sesi baru serta navigasi antarhalaman. Gunakan empat halaman yang ditetapkan pada bagian 3.

## 5. Ekspor PNG dan tangkapan layar full page

1. Ekspor **semua grafik wajib** ke `visualizations/` sebagai PNG asli dari skrip grafik, misalnya dengan Matplotlib atau Plotly + Kaleido. Simpan ukuran dan metode ekspor. Gunakan resolusi minimal 1.600 px lebar atau sekitar 200 dpi untuk grafik berukuran wajar. Periksa judul, label sumbu, tick, legenda, anotasi, margin dan kontras pada file akhir.
2. Jalankan Streamlit lokal, buka navigasi, dan inventarisasi semua rute yang bisa diakses. Gunakan Playwright Chromium atau alat browser yang mendukung full-page dengan viewport desktop awal **1.440 × 1.000 CSS px** dan scale **2×**. Gunakan keadaan visual yang bisa direproduksi. Buka panel yang mengandung konten utama. Untuk Demo, isi contoh aman, jalankan inferensi dan tunggu hasil muncul.
3. Untuk setiap rute, catat URL, judul, konten akhir halaman dan widget yang harus terlihat. Tunggu heading/rute, font, grafik dan data siap, lalu periksa spinner, error dan console. Scroll kontainer halaman sampai bawah bila diperlukan untuk memicu konten lazy-load, kemudian kembalikan posisi scroll ke atas sebelum menangkap.
4. Simpan satu full-page PNG per halaman, misalnya `screenshots/01-ikhtisar-full-page.png`, `02-evaluasi-full-page.png`, `03-demo-full-page.png`, dan `04-galeri-kesalahan-full-page.png`. Tangkap juga tiap rute tambahan bila dibuat. Gunakan `full_page=True` jika seluruh dokumen benar-benar bisa ditangkap. Periksa scroll container Streamlit dengan membandingkan `scrollHeight` dan `clientHeight`; bila konten berada pada scroller internal, sesuaikan tinggi viewport ke tinggi konten pada lebar tetap atau perluas scroller saat capture tanpa mengubah susunan UI. Untuk halaman yang melebihi batas browser, gunakan penjahitan tile yang tervalidasi sebagai PNG utuh, dengan top/bottom dan sidebar konsisten.
5. Verifikasi setiap gambar baik dalam tampilan keseluruhan maupun zoom 100%. Pastikan judul, navigasi, konten pertama dan terakhir, chart, legenda, serta bagian bawah halaman terlihat. Periksa tidak ada label, kartu, tabel atau panel yang terpotong, tile berulang, scroll horizontal, area kosong akibat salah ukuran, atau overlap. Gunakan wrapping/paginasi yang jelas untuk tabel dalam UI dan pastikan area preview utuh. Betulkan layout atau capture lalu tangkap ulang bila perlu. Catat dimensi piksel, rute, state, metode, dan status QA setiap PNG dalam laporan.

[Rujukan tema Streamlit](https://docs.streamlit.io/develop/concepts/configuration/theming) · [Rujukan screenshot Playwright](https://playwright.dev/docs/screenshots).

## 6. Laporan dan verifikasi akhir

Isi `final_report.md` dengan hasil yang dapat diperiksa:

1. Judul, tujuan, ringkasan hasil dan model terpilih berdasarkan metrik aktual.
2. Sumber dan lisensi, ukuran data asli dan hasil audit, skema, distribusi, aturan cleaning, protokol split dan pencegahan leakage.
3. Baseline, arsitektur, fitur/tokenizer, parameter, seed, perangkat, durasi, dan metode pemilihan. Untuk SSL, tambahkan anggaran label, aturan karantina label, penerimaan pseudo-label dan ablasinya.
4. Tabel metrik dengan split, support atau denominator, variasi yang relevan, serta interpretasi perbandingan. Tautkan prediksi tersimpan, contoh sukses dan gagal, keterbatasan dan anggapan. Gunakan angka yang bersumber dari file metrik.
5. Tautan relatif ke masing-masing grafik PNG dan semua screenshot halaman. Sertakan tabel QA tangkapan layar, langkah menjalankan demo, setup environment, perintah reproduksi end-to-end, dan jalur checkpoint.
6. Uji eksekusi dari environment bersih sejauh layak. Jalankan smoke test loader dan inferensi, pastikan pemisahan data bertahan saat diulang, cocokkan output demo dengan pipeline inferensi untuk contoh yang sama, lalu buka tiap rute dan PNG. Periksa tautan relatif dan isi laporan sebelum menandai selesai. Jika ada kegagalan, perbaiki dan ulangi pemeriksaannya. Catat batasan teknis yang masih tersisa dengan langkah yang sudah dicoba.
