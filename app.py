"""Aplikasi Gradio: klasifikasi degradasi mangrove Teluk Kendari
Extra Trees + Logistic Regression + Forward Chaining Certainty Factor.

Jalankan:  python app.py
Butuh file CSV Sentinel-2 di folder yang sama (atau set variabel lingkungan CSV_PATH).
"""
import os

CSV_PATH = os.environ.get('CSV_PATH', 'sentinel2_mangrove_kendari.csv')
SHARE = False

# ===================== BAGIAN A: DATA DAN MODEL =====================
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
BANDS = ['B2', 'B3', 'B4', 'B8', 'B11', 'B12']
FITUR_A = BANDS + ['MVI_clean']
FITUR_B = FITUR_A + ['NDVI', 'NDWI']
KELAS = ['Sehat', 'Sedang', 'Berat']
NAMA_KELAS = {'Sehat': 'Mangrove Sehat / Lebat', 'Sedang': 'Degradasi Sedang', 'Berat': 'Degradasi Berat / Terbuka'}


def label_degradasi(ndvi):
    # Label proxy dari NDVI (ambang 0,25 dan 0,50 = asumsi; cantumkan rujukannya di paper)
    if ndvi >= 0.50:
        return 'Sehat'
    if ndvi >= 0.25:
        return 'Sedang'
    return 'Berat'


def siapkan(csv_path):
    """Muat CSV Sentinel-2, buang piksel air, latih Extra Trees + Logistic Regression."""
    df = pd.read_csv(csv_path)
    xy = df['.geo'].apply(lambda s: json.loads(s)['coordinates'])
    df['lon'], df['lat'] = xy.str[0], xy.str[1]
    df['is_air'] = (df['NDWI'] > 0) & (df['NDVI'] < 0.1)

    veg = df.loc[~df['is_air']].copy()
    lo, hi = veg['MVI'].quantile(0.01), veg['MVI'].quantile(0.99)
    veg['MVI_clean'] = veg['MVI'].clip(lo, hi)
    veg['kelas'] = veg['NDVI'].apply(label_degradasi)
    df['MVI_clean'] = df['MVI'].clip(lo, hi)

    et = ExtraTreesClassifier(n_estimators=300, random_state=SEED, n_jobs=-1).fit(veg[FITUR_A], veg['kelas'])
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)).fit(veg[FITUR_A], veg['kelas'])

    q = {
        'mvi_lo': veg['MVI_clean'].quantile(1 / 3), 'mvi_hi': veg['MVI_clean'].quantile(2 / 3),
        'ndwi_basah': veg['NDWI'].quantile(2 / 3), 'swir_tinggi': veg['B11'].quantile(0.75),
    }

    # Evaluasi spatial block cross-validation (Skenario A dan B)
    blok = 0.004
    veg['blok'] = (((veg['lon'] - veg['lon'].min()) // blok).astype(int) * 1000
                   + ((veg['lat'] - veg['lat'].min()) // blok).astype(int))
    baris = []
    for nama_s, fitur in [('A (tanpa NDVI/NDWI)', FITUR_A), ('B (dengan NDVI/NDWI)', FITUR_B)]:
        modelle = {
            'Extra Trees': ExtraTreesClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
            'Logistic Regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)),
        }
        for nama_m, m in modelle.items():
            pred = cross_val_predict(m, veg[fitur], veg['kelas'], cv=GroupKFold(n_splits=5), groups=veg['blok'])
            baris.append({'Skenario': nama_s, 'Model': nama_m,
                          'Akurasi': round(accuracy_score(veg['kelas'], pred), 4),
                          'Macro F1': round(f1_score(veg['kelas'], pred, average='macro'), 4)})
    tabel_cv = pd.DataFrame(baris)

    # Contoh masukan: median pita tiap kelas + satu piksel air
    contoh = [veg.loc[veg['kelas'] == k, BANDS].median().round(4).tolist() for k in KELAS]
    contoh.append(df.loc[df['is_air'], BANDS].median().round(4).tolist())

    return dict(df=df, veg=veg, lo=lo, hi=hi, et=et, lr=lr, q=q, tabel_cv=tabel_cv, contoh=contoh)


# ===================== BAGIAN B: FORWARD CHAINING + CERTAINTY FACTOR =====================
# Format aturan: if_ = daftar premis (fakta, nilai); then = kesimpulan (fakta, nilai); cf = CF pakar.
# NILAI CF DI BAWAH ADALAH CONTOH. Ganti dengan hasil wawancara pakar atau rujukan literatur.
RULES = [
    # Level 1: status
    dict(id='D1', if_=[('kelas', 'Sedang')], then=('status', 'terdegradasi'), cf=1.00),
    dict(id='D2', if_=[('kelas', 'Berat')],  then=('status', 'terdegradasi'), cf=1.00),
    # Level 2: kendala / tekanan
    dict(id='K1', if_=[('status', 'terdegradasi'), ('substrat', 'basah')],  then=('kendala', 'hidrologi'),       cf=0.80),
    dict(id='K2', if_=[('status', 'terdegradasi'), ('substrat', 'kering')], then=('kendala', 'substrat_kering'), cf=0.70),
    dict(id='K3', if_=[('status', 'terdegradasi'), ('swir', 'tinggi')],     then=('tekanan', 'lahan_terbuka'),   cf=0.70),
    # Level 3: rekomendasi
    dict(id='R1', if_=[('kelas', 'Sehat'), ('mvi', 'tinggi')], then=('rekomendasi', 'Proteksi & pemantauan rutin'), cf=0.90),
    dict(id='R2', if_=[('kelas', 'Sehat'), ('mvi', 'sedang')], then=('rekomendasi', 'Proteksi & pemantauan rutin'), cf=0.80),
    dict(id='R3', if_=[('kelas', 'Sehat'), ('mvi', 'rendah')], then=('rekomendasi', 'Pemantauan intensif (indikasi awal penurunan)'), cf=0.70),
    dict(id='R4', if_=[('kelas', 'Sedang')], then=('rekomendasi', 'Penyulaman / pengayaan jenis'), cf=0.80),
    dict(id='R5', if_=[('kelas', 'Berat')],  then=('rekomendasi', 'Restorasi intensif / penanaman kembali'), cf=0.85),
    dict(id='R6', if_=[('kendala', 'hidrologi')],       then=('rekomendasi', 'Perbaikan tata air sebelum penanaman'), cf=0.85),
    dict(id='R7', if_=[('kendala', 'substrat_kering')], then=('rekomendasi', 'Evaluasi substrat & pasang surut sebelum penanaman'), cf=0.75),
    dict(id='R8', if_=[('tekanan', 'lahan_terbuka')],   then=('rekomendasi', 'Pengendalian gangguan & penegakan perlindungan kawasan'), cf=0.65),
]


def cf_gabung(a, b):
    return a + b * (1 - a)


def forward_chaining(fakta_awal):
    mem = dict(fakta_awal)          # {(fakta, nilai): CF}
    sudah, jejak = set(), []
    berubah = True
    while berubah:
        berubah = False
        for r in RULES:
            if r['id'] in sudah or not all(p in mem for p in r['if_']):
                continue
            cf_aturan = r['cf'] * min(mem[p] for p in r['if_'])
            k = r['then']
            mem[k] = cf_gabung(mem[k], cf_aturan) if k in mem else cf_aturan
            sudah.add(r['id'])
            jejak.append((r['id'], k, round(cf_aturan, 3)))
            berubah = True
    rek = sorted(((v, k[1]) for k, v in mem.items() if k[0] == 'rekomendasi'), reverse=True)
    return rek, jejak


def fakta_dari_piksel(mvi_clean, ndwi, b11, kelas, prob, q):
    mvi = 'rendah' if mvi_clean < q['mvi_lo'] else ('tinggi' if mvi_clean >= q['mvi_hi'] else 'sedang')
    return {
        ('kelas', kelas): float(prob),
        ('mvi', mvi): 1.0,
        ('substrat', 'basah' if ndwi >= q['ndwi_basah'] else 'kering'): 1.0,
        ('swir', 'tinggi' if b11 >= q['swir_tinggi'] else 'normal'): 1.0,
    }


def indeks_dari_band(b, S):
    ndvi = (b['B8'] - b['B4']) / (b['B8'] + b['B4'] + 1e-9)
    ndwi = (b['B3'] - b['B8']) / (b['B3'] + b['B8'] + 1e-9)
    den = b['B11'] - b['B3']
    if abs(den) < 1e-6:
        den = 1e-6 if den >= 0 else -1e-6
    mvi = (b['B8'] - b['B3']) / den
    return float(ndvi), float(ndwi), float(np.clip(mvi, S['lo'], S['hi']))


def analisis_piksel(b, S, nama_model='Extra Trees'):
    """b = dict pita {B2,B3,B4,B8,B11,B12} dalam reflektansi 0-1 (skala Sentinel-2 SR / 10000)."""
    catatan = []
    nilai = [b[k] for k in BANDS]
    if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in nilai):
        return dict(error='Semua pita (B2, B3, B4, B8, B11, B12) harus diisi.')
    if max(nilai) > 1.5:              # kemungkinan nilai DN mentah 0-10000
        b = {k: v / 10000.0 for k, v in b.items()}
        catatan.append('Nilai > 1,5 terdeteksi sebagai DN mentah dan dibagi 10.000.')
    if min(b.values()) < 0 or max(b.values()) > 1.5:
        return dict(error='Nilai reflektansi harus di antara 0 dan 1.')

    ndvi, ndwi, mvi_clean = indeks_dari_band(b, S)
    if ndwi > 0 and ndvi < 0.1:
        return dict(air=True, ndvi=ndvi, ndwi=ndwi, catatan=catatan)

    X = pd.DataFrame([[b[k] for k in BANDS] + [mvi_clean]], columns=FITUR_A)
    proba = {}
    for nama, m in [('Extra Trees', S['et']), ('Logistic Regression', S['lr'])]:
        p = m.predict_proba(X)[0]
        proba[nama] = {c: float(v) for c, v in zip(m.classes_, p)}
    pm = proba[nama_model]
    kelas = max(pm, key=pm.get)
    fakta = fakta_dari_piksel(mvi_clean, ndwi, b['B11'], kelas, pm[kelas], S['q'])
    rek, jejak = forward_chaining(fakta)
    label_proxy = label_degradasi(ndvi)
    return dict(air=False, kelas=kelas, prob=pm[kelas], proba=proba, ndvi=ndvi, ndwi=ndwi,
                mvi_clean=mvi_clean, fakta=fakta, rek=rek, jejak=jejak,
                label_proxy=label_proxy, catatan=catatan)


def analisis_batch(tabel, S, nama_model='Extra Trees'):
    """tabel = DataFrame dengan kolom B2,B3,B4,B8,B11,B12 (reflektansi 0-1 atau DN 0-10000)."""
    t = tabel.copy()
    for k in BANDS:
        t[k] = pd.to_numeric(t[k], errors='coerce')
    t = t.dropna(subset=BANDS).reset_index(drop=True)
    if t[BANDS].max().max() > 1.5:
        t[BANDS] = t[BANDS] / 10000.0
    t['NDVI'] = (t['B8'] - t['B4']) / (t['B8'] + t['B4'] + 1e-9)
    t['NDWI'] = (t['B3'] - t['B8']) / (t['B3'] + t['B8'] + 1e-9)
    den = (t['B11'] - t['B3']).replace(0, 1e-6)
    t['MVI_clean'] = ((t['B8'] - t['B3']) / den).clip(S['lo'], S['hi'])
    air = (t['NDWI'] > 0) & (t['NDVI'] < 0.1)
    model = S['et'] if nama_model == 'Extra Trees' else S['lr']
    t['kelas_prediksi'] = 'Air (diabaikan)'
    t['prob_model'] = np.nan
    t['rekomendasi_utama'] = '-'
    t['cf_utama'] = np.nan
    t['aturan_aktif'] = ''
    idx = t.index[~air]
    if len(idx):
        P = model.predict_proba(t.loc[idx, FITUR_A])
        for i, row_p in zip(idx, P):
            k = model.classes_[int(np.argmax(row_p))]
            p = float(row_p.max())
            fakta = fakta_dari_piksel(t.at[i, 'MVI_clean'], t.at[i, 'NDWI'], t.at[i, 'B11'], k, p, S['q'])
            rek, jejak = forward_chaining(fakta)
            t.at[i, 'kelas_prediksi'] = k
            t.at[i, 'prob_model'] = round(p, 3)
            t.at[i, 'rekomendasi_utama'] = rek[0][1]
            t.at[i, 'cf_utama'] = round(rek[0][0], 3)
            t.at[i, 'aturan_aktif'] = ','.join(j[0] for j in jejak)
    return t


# ===================== BAGIAN C: ANTARMUKA GRADIO =====================
import gradio as gr

S = siapkan(CSV_PATH)
KOLOM_REK = ['Rekomendasi', 'CF']


def teks_ringkas(res, nama_model, tambahan=''):
    if 'error' in res:
        return f"**Masukan tidak valid:** {res['error']}", None, pd.DataFrame(columns=KOLOM_REK), ''
    cat = ('\n\n_' + ' '.join(res['catatan']) + '_') if res.get('catatan') else ''
    if res['air']:
        md = (f"### Piksel air / non-vegetasi\nNDVI = {res['ndvi']:.3f}, NDWI = {res['ndwi']:.3f}. "
              "Piksel ini bukan tingkat degradasi mangrove, sehingga tidak dianalisis lebih lanjut." + cat + tambahan)
        return md, None, pd.DataFrame(columns=KOLOM_REK), 'Tidak ada aturan yang dijalankan (piksel air).'
    utama = res['rek'][0]
    md = (f"### {NAMA_KELAS[res['kelas']]}\n"
          f"Model: **{nama_model}** (probabilitas {res['prob'] * 100:.1f}%)\n\n"
          f"**Rekomendasi utama:** {utama[1]} (CF = {utama[0]:.2f})\n\n"
          f"NDVI = {res['ndvi']:.3f} | NDWI = {res['ndwi']:.3f} | MVI (terbatas) = {res['mvi_clean']:.2f}\n\n"
          f"Label proxy NDVI untuk piksel ini: **{NAMA_KELAS[res['label_proxy']]}**" + cat + tambahan)
    label = {NAMA_KELAS[k]: v for k, v in res['proba'][nama_model].items()}
    tabel = pd.DataFrame([{'Rekomendasi': n, 'CF': round(c, 3)} for c, n in res['rek']])
    fakta = ', '.join(f"{k[0]}={k[1]} (CF {v:.2f})" for k, v in res['fakta'].items())
    jejak = f"Fakta awal: {fakta}\n" + '\n'.join(
        f"{rid}: menyimpulkan {k[0]}={k[1]} dengan CF aturan {cf}" for rid, k, cf in res['jejak'])
    return md, label, tabel, jejak


def ui_manual(b2, b3, b4, b8, b11, b12, nama_model):
    b = dict(zip(BANDS, [b2, b3, b4, b8, b11, b12]))
    return teks_ringkas(analisis_piksel(b, S, nama_model), nama_model)


def ui_koordinat(lon, lat, nama_model):
    if lon is None or lat is None:
        return teks_ringkas(dict(error='Isi bujur dan lintang.'), nama_model)
    df = S['df']
    d = np.hypot(df['lon'] - lon, df['lat'] - lat) * 111000
    i = d.idxmin()
    if d[i] > 50:
        return (f"**Koordinat di luar area data.** Piksel terdekat berjarak {d[i]:.0f} m (batas 50 m). "
                "Area data: bujur 122,520 sampai 122,547 dan lintang -3,998 sampai -3,969.",
                None, pd.DataFrame(columns=KOLOM_REK), '')
    b = {k: float(df.at[i, k]) for k in BANDS}
    res = analisis_piksel(b, S, nama_model)
    return teks_ringkas(res, nama_model, tambahan=f"\n\nPiksel terdekat berjarak {d[i]:.1f} m dari koordinat yang dimasukkan.")


def ui_batch(berkas, nama_model):
    if berkas is None:
        return pd.DataFrame(), None
    path = berkas if isinstance(berkas, str) else getattr(berkas, 'name', None)
    tabel = pd.read_csv(path)
    kurang = [k for k in BANDS if k not in tabel.columns]
    if kurang:
        return pd.DataFrame({'Pesan': [f"Kolom wajib belum ada: {', '.join(kurang)}"]}), None
    hasil = analisis_batch(tabel.head(5000), S, nama_model)
    keluar = 'hasil_batch.csv'
    hasil.to_csv(keluar, index=False)
    return hasil.head(200), keluar


def tabel_aturan():
    return pd.DataFrame([{
        'ID': r['id'],
        'JIKA': ' DAN '.join(f'{a}={b}' for a, b in r['if_']),
        'MAKA': f"{r['then'][0]}={r['then'][1]}",
        'CF': r['cf'],
    } for r in RULES])


def terapkan_cf(tbl):
    tbl = pd.DataFrame(tbl)
    diubah = 0
    for _, row in tbl.iterrows():
        try:
            nilai = float(row['CF'])
        except (TypeError, ValueError):
            continue
        if not 0 <= nilai <= 1:
            return f"CF aturan {row['ID']} harus di antara 0 dan 1."
        for r in RULES:
            if r['id'] == row['ID'] and abs(r['cf'] - nilai) > 1e-12:
                r['cf'] = nilai
                diubah += 1
    return f"Selesai. {diubah} nilai CF diperbarui dan langsung dipakai pada analisis berikutnya."


def buat_output():
    ringkas = gr.Markdown()
    label = gr.Label(label='Probabilitas kelas', num_top_classes=3)
    rek = gr.Dataframe(label='Rekomendasi (urut CF)', interactive=False)
    jejak = gr.Textbox(label='Jejak penalaran forward chaining', lines=8)
    return ringkas, label, rek, jejak


TEKS_ETIKA = """
### Etika, bias, dan privasi
- **Privasi:** data berupa citra satelit publik Sentinel-2 (Copernicus), tanpa data pribadi, sehingga risiko privasi rendah.
- **Bias dan keterbatasan label:** label degradasi adalah proxy dari NDVI, bukan pengukuran lapangan. Piksel di tepi permukiman, tambak, atau awan dapat salah klasifikasi.
- **Risiko salah prediksi:** salah prediksi dapat menimbulkan tindakan rehabilitasi yang tidak tepat atau penundaan perlindungan. Hasil sistem bersifat **penyaringan awal** dan wajib diverifikasi di lapangan oleh petugas.
- **Mitigasi:** tampilkan probabilitas dan CF, validasi dengan titik lapangan, ulangi evaluasi dengan titik validasi independen, dan minta tinjauan pakar atas aturan.
- **SDGs:** SDG 13 (penanganan perubahan iklim), SDG 14 (ekosistem laut), dan SDG 15 (ekosistem daratan).
"""

with gr.Blocks() as demo:
    gr.Markdown("# Klasifikasi Degradasi Mangrove Teluk Kendari\n"
                "Extra Trees dan Logistic Regression dengan rekomendasi rehabilitasi Forward Chaining + Certainty Factor. "
                "Data: Sentinel-2 SR (komposit satu waktu).")

    with gr.Tab('Masukan manual (pita)'):
        gr.Markdown("Isi reflektansi Sentinel-2 SR (0-1). Nilai DN mentah (0-10.000) juga diterima. "
                    "Contoh di bawah berurutan: Sehat, Sedang, Berat, Air.")
        with gr.Row():
            with gr.Column():
                masukan = [gr.Number(label=k, value=S['contoh'][0][i]) for i, k in enumerate(BANDS)]
                model_1 = gr.Radio(['Extra Trees', 'Logistic Regression'], value='Extra Trees', label='Model untuk CF')
                tombol_1 = gr.Button('Analisis', variant='primary')
            with gr.Column():
                keluar_1 = buat_output()
        gr.Examples(examples=S['contoh'], inputs=masukan)
        tombol_1.click(ui_manual, masukan + [model_1], list(keluar_1))

    with gr.Tab('Cari dari koordinat'):
        gr.Markdown("Masukkan koordinat di area Teluk Kendari. Sistem memakai piksel terdekat dari data.")
        with gr.Row():
            with gr.Column():
                lon = gr.Number(label='Bujur (lon)', value=122.5305)
                lat = gr.Number(label='Lintang (lat)', value=-3.9728)
                model_2 = gr.Radio(['Extra Trees', 'Logistic Regression'], value='Extra Trees', label='Model untuk CF')
                tombol_2 = gr.Button('Analisis', variant='primary')
            with gr.Column():
                keluar_2 = buat_output()
        tombol_2.click(ui_koordinat, [lon, lat, model_2], list(keluar_2))

    with gr.Tab('Unggah CSV (batch)'):
        gr.Markdown("Unggah CSV dengan kolom wajib `B2, B3, B4, B8, B11, B12` (maksimal 5.000 baris).")
        berkas = gr.File(label='File CSV', file_types=['.csv'])
        model_3 = gr.Radio(['Extra Trees', 'Logistic Regression'], value='Extra Trees', label='Model untuk CF')
        tombol_3 = gr.Button('Proses', variant='primary')
        hasil_tabel = gr.Dataframe(label='Pratinjau hasil (200 baris pertama)', interactive=False)
        hasil_berkas = gr.File(label='Unduh hasil lengkap')
        tombol_3.click(ui_batch, [berkas, model_3], [hasil_tabel, hasil_berkas])

    with gr.Tab('Aturan (bisa diubah)'):
        gr.Markdown("Ubah kolom **CF** lalu klik tombol. Perubahan langsung dipakai pada tab analisis. "
                    "Nilai awal adalah contoh dan belum divalidasi pakar.")
        tabel_a = gr.Dataframe(value=tabel_aturan(), interactive=True, label='Basis aturan')
        tombol_4 = gr.Button('Terapkan CF baru', variant='primary')
        pesan_4 = gr.Textbox(label='Status', lines=1)
        tombol_4.click(terapkan_cf, [tabel_a], [pesan_4])

    with gr.Tab('Evaluasi model'):
        gr.Markdown("Spatial block cross-validation (5 lipatan). Skenario A tidak memakai NDVI/NDWI sebagai fitur; "
                    "Skenario B memakainya dan menunjukkan kebocoran label. Label adalah proxy NDVI, bukan data lapangan.")
        gr.Dataframe(value=S['tabel_cv'], interactive=False)

    with gr.Tab('Etika dan SDGs'):
        gr.Markdown(TEKS_ETIKA)

demo.launch(share=SHARE)
