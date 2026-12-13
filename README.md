# Klasifikasi Degradasi Mangrove Teluk Kendari

Mata kuliah Kecerdasan Buatan (EEA63032), proyek final UAS.
Pengembang: **[Nama] ([NIM])**, Universitas Halu Oleo.

Sistem klasifikasi tingkat degradasi mangrove di Teluk Kendari, Sulawesi Tenggara, dari citra Sentinel-2,
dengan rekomendasi rehabilitasi berbasis Forward Chaining dan Certainty Factor.

## Komponen sistem (sesuai panduan UAS)

| No | Komponen | Isi |
|---|---|---|
| 1 | Analisis masalah | Degradasi mangrove di Teluk Kendari; pengguna: pengelola kawasan, dinas terkait, peneliti |
| 2 | Machine learning | Extra Trees vs Logistic Regression; hold-out spasial 80:20 (data latih dan uji) dan spatial block cross-validation (5 lipatan); confusion matrix, presisi, recall, F1 |
| 3 | AI klasik | Forward Chaining + Certainty Factor, 13 aturan IF-THEN berantai, CF memakai probabilitas model |
| 4 | Etika dan keberlanjutan | Lihat bagian Etika; SDG 13, 14, 15 |
| 5 | Aplikasi | Antarmuka Gradio (`app.py`) |

## Data

- **Sentinel-2 Level-2A (SR) harmonized**, koleksi `COPERNICUS/S2_SR_HARMONIZED`, diambil lewat Google Earth Engine.
  Sumber: Copernicus / ESA (data terbuka). Komposit median satu tahun, resolusi 10 m.
- `sentinel2_mangrove_kendari.csv`: 5.050 piksel (2.826 vegetasi setelah piksel air dibuang).
- `data_validasi.kml`: titik validasi manual dari Google Earth. **[Isi jumlah titik final per kelas]**
- Tidak ada data pribadi.

## Cara menjalankan

Di Colab: unggah `app_gradio_mangrove.ipynb` dan `sentinel2_mangrove_kendari.csv`, jalankan semua sel, buka tautan `gradio.live`.

Di komputer sendiri:

```bash
pip install -r requirements.txt
python app.py
```

Taruh `sentinel2_mangrove_kendari.csv` di folder yang sama, atau set variabel `CSV_PATH`.

## Isi repositori

| Berkas | Fungsi |
|---|---|
| `dataset_ai_perbaikan.ipynb` | Pipeline analisis: data, model, evaluasi, validasi, Forward Chaining + CF, gambar |
| `app.py` / `app_gradio_mangrove.ipynb` | Aplikasi Gradio |
| `sentinel2_mangrove_kendari.csv` | Data Sentinel-2 |
| `data_validasi.kml` | Titik validasi |
| `requirements.txt` | Dependensi |

## Hasil utama

Isi dengan angka dari notebook-mu sendiri setelah titik validasi dan CF pakar final.

## Keterbatasan

- Label degradasi adalah **proxy dari NDVI** (ambang 0,25 dan 0,50), bukan pengukuran lapangan.
- Data hanya satu komposit waktu, sehingga tidak ada analisis perubahan.
- Titik validasi masih terbatas.
- Nilai CF pakar **[masih contoh / dari wawancara / dari literatur: pilih satu]**.

## Etika

Data citra publik tanpa data pribadi. Hasil sistem bersifat penyaringan awal dan harus diverifikasi
di lapangan sebelum dipakai untuk keputusan rehabilitasi.

## Pernyataan penggunaan AI

**alat yang dipakai Claude, bagian yang dibantu (kode notebook, aplikasi, penyusunan teks),
dan cara kamu memeriksa hasilnya (menjalankan ulang kode, mencocokkan angka paper dengan keluaran notebook,
memeriksa rujukan satu per satu).**
