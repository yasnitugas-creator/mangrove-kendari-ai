# Klasifikasi Degradasi Mangrove Teluk Kendari

Proyek final (UAS) mata kuliah Kecerdasan Buatan (EEA63032), Universitas Halu Oleo.
Pengembang: **[Nama] ([NIM])**

Sistem klasifikasi tingkat degradasi mangrove di Teluk Kendari, Sulawesi Tenggara, dari citra Sentinel-2,
dengan rekomendasi rehabilitasi berbasis Forward Chaining dan Certainty Factor (CF).

## Komponen sistem (sesuai panduan UAS)

| No | Komponen | Isi |
|---|---|---|
| 1 | Analisis masalah | Degradasi mangrove di Teluk Kendari. Pengguna: pengelola kawasan, dinas terkait, dan peneliti. Kebutuhan data: citra satelit multispektral dan titik validasi lapangan/citra resolusi tinggi. |
| 2 | Machine learning | Extra Trees vs Logistic Regression. Pembagian data latih dan uji (hold-out spasial 80:20), validasi silang per blok spasial (5 lipatan), confusion matrix, presisi, recall, dan F1. |
| 3 | AI klasik | Forward Chaining + Certainty Factor: 13 aturan IF-THEN berantai (kelas, status, kendala/tekanan, rekomendasi). CF bukti memakai probabilitas model, dan CF beberapa aturan digabung dengan CF1 + CF2 × (1 − CF1). |
| 4 | Etika dan keberlanjutan | Lihat bagian Etika dan SDGs di bawah. |
| 5 | Aplikasi | Antarmuka Gradio (`app.py`), bisa dijalankan di Google Colab. |

## Data

- **Sentinel-2 Level-2A (surface reflectance) harmonized**, koleksi `COPERNICUS/S2_SR_HARMONIZED`,
  diambil lewat Google Earth Engine. Sumber: Copernicus / ESA (data terbuka). Komposit median satu tahun, resolusi 10 m.
- `sentinel2_mangrove_kendari.csv`: 5.050 piksel, terdiri atas 2.826 piksel vegetasi dan 2.224 piksel air.
  Piksel air dibuang sebelum klasifikasi karena air bukan tingkat degradasi.
- `data_validasi.kml`: 10 titik validasi manual dari Google Earth
  (Mangrove Sehat/Lebat: 5, Degradasi Sedang: 2, Degradasi Berat/Terbuka: 0, Air/Non-vegetasi: 3).
  Titik Air tidak ikut dievaluasi. Jumlah titik masih terbatas dan kelas Berat belum memiliki titik validasi.
- Label degradasi adalah **proxy dari NDVI** (Sehat ≥ 0,50; Sedang 0,25 sampai < 0,50; Berat < 0,25).
- Tidak ada data pribadi dalam dataset ini.

## Cara menjalankan

**Di Google Colab:** unggah `app_gradio_mangrove.ipynb` dan `sentinel2_mangrove_kendari.csv`, jalankan semua sel
dari atas ke bawah, lalu buka tautan `gradio.live` yang muncul di keluaran sel terakhir.

**Di komputer sendiri:**

```bash
pip install -r requirements.txt
python app.py
```

Taruh `sentinel2_mangrove_kendari.csv` di folder yang sama, atau set variabel lingkungan `CSV_PATH`.

## Isi repositori

| Berkas | Fungsi |
|---|---|
| `dataset_ai_perbaikan.ipynb` | Pipeline analisis: data, model, evaluasi, validasi, Forward Chaining + CF, dan gambar |
| `app.py` | Aplikasi Gradio |
| `app_gradio_mangrove.ipynb` | Aplikasi Gradio versi notebook Colab |
| `sentinel2_mangrove_kendari.csv` | Data Sentinel-2 |
| `data_validasi.kml` | Titik validasi |
| `requirements.txt` | Dependensi |

## Hasil utama

Evaluasi pada data uji hold-out spasial (741 piksel dari 8 blok; data latih 2.085 piksel dari 28 blok).
Fitur: pita B2, B3, B4, B8, B11, B12, dan MVI (tanpa NDVI/NDWI).

<!-- Ganti angka tabel ini dengan keluaran notebook di Colab Anda bila berbeda. -->

| Model | F1 validasi silang (latih) | Akurasi uji | Presisi | Recall | Macro F1 uji |
|---|---|---|---|---|---|
| Extra Trees | 0,929 | 0,965 | 0,932 | 0,926 | 0,928 |
| Logistic Regression | 0,958 | 0,977 | 0,957 | 0,964 | 0,959 |

Perbandingan skenario fitur (spatial block cross-validation, 5 lipatan):

| Skenario | Model | Akurasi | Macro F1 |
|---|---|---|---|
| A (tanpa NDVI/NDWI) | Extra Trees | 0,956 | 0,941 |
| A (tanpa NDVI/NDWI) | Logistic Regression | 0,974 | 0,967 |
| B (dengan NDVI/NDWI) | Extra Trees | 0,989 | 0,985 |
| B (dengan NDVI/NDWI) | Logistic Regression | 0,979 | 0,974 |

Akurasi naik pada Skenario B karena NDVI dan NDWI juga dipakai untuk membuat label, sehingga ini menunjukkan
**kebocoran label** dan bukan peningkatan kemampuan model. Karena itu Skenario A dipakai sebagai hasil utama.
Pada pengecekan dengan titik validasi KML, Extra Trees cocok pada 7 dari 7 titik non-air. Jumlah ini terlalu kecil
untuk disimpulkan lebih jauh.

## Keterbatasan

- Label degradasi adalah proxy NDVI, bukan pengukuran lapangan. Pita B4 dan B8 tetap ada sebagai fitur,
  sehingga NDVI masih dapat direkonstruksi model secara tidak langsung.
- Data hanya satu komposit waktu, sehingga tidak ada analisis perubahan antar tahun.
- Titik validasi masih terbatas (7 titik non-air) dan belum mencakup kelas Berat.
- Area studi dapat memuat tambak, permukiman, atau lahan terbuka non-mangrove, sehingga sebagian piksel
  berkelas Berat mungkin bukan mangrove yang rusak.
- Nilai CF pada 13 aturan **masih berupa nilai contoh** dan belum divalidasi pakar.
  Rencana: menggantinya dengan hasil wawancara pakar atau rujukan literatur.
- Nilai MVI memiliki rentang ekstrem (penyebut mendekati nol) dan diredam dengan clipping persentil 1 sampai 99.

## Etika dan SDGs

- **Privasi:** data berupa citra satelit publik tanpa data pribadi, sehingga risiko privasi rendah.
- **Bias:** label proxy NDVI dapat bias pada piksel di tepi permukiman, tambak, atau yang tertutup awan.
- **Risiko salah prediksi:** dapat menyebabkan tindakan rehabilitasi yang tidak tepat atau penundaan perlindungan.
- **Mitigasi:** hasil dipakai sebagai penyaringan awal dan wajib diverifikasi di lapangan, probabilitas dan CF
  ditampilkan ke pengguna, evaluasi diulang dengan titik validasi independen, dan aturan ditinjau pakar.
- **SDGs:** SDG 13 (penanganan perubahan iklim), SDG 14 (ekosistem laut), dan SDG 15 (ekosistem daratan).

## Pernyataan penggunaan AI

**Alat:** Claude (Anthropic).

**Bagian yang dibantu:**
- Penyusunan kode notebook analisis (pembersihan data, pelatihan Extra Trees dan Logistic Regression,
  evaluasi, Forward Chaining + Certainty Factor, visualisasi).
- Penyusunan kode aplikasi Gradio.
- Saran struktur repositori, penjelasan konsep, dan draf teks.

**Bagian yang saya kerjakan sendiri:**
- Memilih topik dan lokasi penelitian.
- Mengambil data Sentinel-2 lewat Google Earth Engine dan membuat titik validasi di Google Earth.
- Menjalankan seluruh kode di Google Colab dan memeriksa keluarannya.

**Cara saya memeriksa hasil:**
- Seluruh kode saya jalankan sendiri di Colab, dan angka yang dilaporkan diambil dari keluaran notebook.
- Titik validasi saya tentukan sendiri dari citra satelit.
- Rujukan saya periksa satu per satu sebelum dimasukkan ke daftar pustaka.

## Sumber data dan lisensi

Sentinel-2: Copernicus / ESA, data terbuka. Citra latar titik validasi: Google Earth (hanya untuk pengamatan visual,
tidak didistribusikan ulang).
