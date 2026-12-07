"""Aplikasi web prediksi gagal bayar kartu kredit.

Aplikasi ini TIDAK melatih model. Aplikasi hanya memuat Pipeline hasil
notebook (model_terpilih.joblib) dan memanggil predict().

Menjalankan di komputer sendiri:  streamlit run app.py
"""

import json
import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Prediksi Gagal Bayar Kartu Kredit', layout='centered')

APP_DIR = Path(__file__).resolve().parent


@st.cache_resource
def muat_artefak():
    """Dimuat satu kali saja selama aplikasi hidup, bukan setiap interaksi."""
    model = joblib.load(APP_DIR / 'model_terpilih.joblib')
    with (APP_DIR / 'metadata.json').open(encoding='utf-8') as f:
        meta = json.load(f)
    return model, meta


model, meta = muat_artefak()
KETERANGAN = meta.get('keterangan_kolom', {})
LABEL = meta.get('label_kelas', {})

st.title('Prediksi Gagal Bayar Kartu Kredit')
st.caption(
    f"Model: {meta['nama_model']} · dilatih {meta['tanggal_dibuat']} · "
    f"scikit-learn {meta['versi_sklearn']}"
)

with st.expander('Tentang model ini'):
    st.write(
        'Model memperkirakan apakah seorang pemegang kartu kredit akan gagal '
        'membayar tagihan bulan berikutnya, berdasarkan profil dan riwayat '
        'pembayaran enam bulan. Dilatih pada dataset Default of Credit Card '
        'Clients (Yeh & Lien, 2009, UCI Machine Learning Repository, lisensi '
        'CC BY 4.0): data nasabah kartu kredit di Taiwan tahun 2005.'
    )
    if 'metrik_uji' in meta:
        st.write('Kinerja pada data uji:', meta['metrik_uji'])
    st.warning(
        'Keluaran model adalah dugaan statistik, bukan kepastian, dan tidak '
        'boleh dipakai sebagai dasar tunggal keputusan kredit terhadap nasabah. '
        'Model hanya menemukan sebagian nasabah yang benar-benar gagal bayar '
        '(lihat recall_gagal_bayar di atas).'
    )


# ---------------------------------------------------------------- formulir
def kelompok(kolom):
    """PAY_1..PAY_6 -> 'PAY', BILL_AMT1..BILL_AMT6 -> 'BILL_AMT'."""
    return re.sub(r'_?\d+$', '', kolom)


def isian_numerik(wadah, kolom):
    bawah, atas = meta['rentang_numerik'][kolom]
    awal = meta.get('nilai_awal_numerik', {}).get(kolom, (bawah + atas) / 2)
    bantuan = KETERANGAN.get(kolom)
    if float(bawah).is_integer() and float(atas).is_integer():
        return wadah.number_input(
            kolom, min_value=int(bawah), max_value=int(atas),
            value=int(round(awal)), step=1, help=bantuan,
        )
    return wadah.number_input(
        kolom, min_value=float(bawah), max_value=float(atas),
        value=float(awal), step=0.01, format='%.3f', help=bantuan,
    )


st.sidebar.header('Masukkan data nasabah')
isian = {}

for kolom in meta['fitur_kategorik']:
    isian[kolom] = st.sidebar.selectbox(
        kolom, meta['nilai_kategorik'][kolom], help=KETERANGAN.get(kolom)
    )

kelompok_kolom = {}
for kolom in meta['fitur_numerik']:
    kelompok_kolom.setdefault(kelompok(kolom), []).append(kolom)

for nama, daftar in kelompok_kolom.items():
    if len(daftar) == 1:
        isian[daftar[0]] = isian_numerik(st.sidebar, daftar[0])
    else:
        with st.sidebar.expander(f'{nama} ({len(daftar)} isian)'):
            for kolom in daftar:
                isian[kolom] = isian_numerik(st, kolom)

# Baris paling penting di berkas ini: urutan kolom disusun ulang agar sama
# persis dengan urutan saat model dilatih.
baris = pd.DataFrame([isian])[meta['kolom_input']]

st.subheader('Data yang akan diprediksi')
st.dataframe(baris)

if st.button('Prediksi', type='primary'):
    hasil = str(model.predict(baris)[0])
    nama_hasil = LABEL.get(hasil, hasil)
    if hasil == '1':
        st.warning(f'Hasil prediksi: **{nama_hasil}**.')
    else:
        st.success(f'Hasil prediksi: **{nama_hasil}**.')

    if hasattr(model, 'predict_proba'):
        peluang = model.predict_proba(baris)[0]
        tabel = pd.DataFrame(
            {'Kelas': [LABEL.get(str(c), str(c)) for c in model.classes_],
             'Peluang': peluang.round(4)}
        ).set_index('Kelas')
        st.subheader('Peluang tiap kelas')
        st.bar_chart(tabel)
        if 'Naive Bayes' in meta['nama_model']:
            st.caption(
                'Peluang Naive Bayes sering sangat dekat ke 0 atau 1. Angka itu '
                'menunjukkan keyakinan model, bukan probabilitas sebenarnya.'
            )
        else:
            st.caption(
                'Peluang k-NN adalah proporsi suara tetangga terdekat (berbobot '
                'jarak). Angka itu menunjukkan keyakinan model, bukan '
                'probabilitas sebenarnya.'
            )

# ------------------------------------------------- prediksi banyak baris
st.divider()
st.subheader('Uji banyak baris sekaligus')
st.write(
    'Unggah `lima_baris_uji.csv` dari notebook untuk memeriksa bahwa prediksi '
    'aplikasi sama dengan prediksi Colab (Pertemuan 15).'
)

berkas = st.file_uploader('Berkas CSV', type='csv')
if berkas is not None:
    data = pd.read_csv(berkas)
    kurang = [k for k in meta['kolom_input'] if k not in data.columns]
    if kurang:
        st.error(f'Kolom berikut tidak ada di berkas: {kurang}')
    else:
        siap = data[meta['kolom_input']]
        data['y_prediksi_aplikasi'] = model.predict(siap)
        st.dataframe(data)

        if 'y_prediksi_colab' in data.columns:
            cocok = (data['y_prediksi_colab'] == data['y_prediksi_aplikasi']).all()
            if cocok:
                st.success('Seluruh prediksi aplikasi sama dengan prediksi Colab.')
            else:
                st.error(
                    'Ada prediksi yang berbeda. Periksa urutan kolom, tipe data, '
                    'dan apakah berkas model yang diunggah sudah versi terbaru.'
                )
