import streamlit as st
import pickle
import pandas as pd
import numpy as np

st.set_page_config(page_title="Prediksi Sales Iklan", layout="wide")

@st.cache_resource
def muat_model():
    with open("model_iklan.pkl", "rb") as f:
        return pickle.load(f)

try:
    b = muat_model()
    model, fitur, rentang = b["model"], b["fitur"], b["rentang"]
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

def kategori(nilai):
    if nilai < b["batas_rendah"]:
        return "Rendah"
    if nilai < b["batas_tinggi"]:
        return "Sedang"
    return "Tinggi"

SARAN = {
    "Rendah": "Tinjau ulang anggaran. Coba simulasikan tambahan biaya TV atau Radio.",
    "Sedang": "Anggaran dapat dijalankan. Bandingkan dengan komposisi lain sebelum diputuskan.",
    "Tinggi": "Komposisi layak diprioritaskan. Pantau Sales aktualnya.",
}

st.title("Sistem Pendukung Keputusan Anggaran Iklan")
st.caption("CRISP-DM Fase 6: Deployment. Model: Random Forest Regressor.")

tab1, tab2 = st.tabs(["1. Prediksi Individu", "2. Prediksi Massal (CSV)"])

with tab1:
    kolom = st.columns(3)
    nilai = {
        f: k.number_input(f"Biaya iklan {f}", min_value=0.0, value=float(b["rata2"][f]), step=1.0)
        for f, k in zip(fitur, kolom)
    }
    data = pd.DataFrame([nilai])
    pred = float(model.predict(data)[0])
    dasar = float(model.predict(pd.DataFrame([b["rata2"]])[fitur])[0])

    a, c, d = st.columns(3)
    a.metric("Prediksi Sales", f"{pred:.2f}", f"{pred - dasar:+.2f} dari rata-rata")
    c.metric("Total biaya iklan", f"{sum(nilai.values()):.2f}")
    d.metric("Kategori", kategori(pred))
    st.info(SARAN[kategori(pred)])

with tab2:
    st.write("Unggah CSV berkolom TV, Radio, Newspaper untuk memprediksi secara massal.")
    berkas = st.file_uploader("File CSV", type="csv")
    if berkas is not None:
        df = pd.read_csv(berkas)
        kurang = [f for f in fitur if f not in df.columns]
        if kurang:
            st.error(f"Kolom tidak ditemukan di CSV Anda: {', '.join(kurang)}")
        else:
            valid = df[fitur].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
            hasil = df[valid].copy()
            if hasil.empty:
                st.error("Tidak ada data valid untuk diproses.")
            else:
                hasil["Prediksi_Sales"] = model.predict(hasil[fitur]).round(2)
                hasil["Kategori"] = hasil["Prediksi_Sales"].apply(kategori)
                st.dataframe(hasil)
                st.download_button("Unduh Hasil Prediksi", hasil.to_csv(index=False), "hasil_prediksi.csv", "text/csv")
