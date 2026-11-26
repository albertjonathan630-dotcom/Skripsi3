import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from catboost import CatBoostClassifier

# Compatibility alias required by the legacy pickle (__main__.Preprocessor)
from preprocessing import Preprocessor
import __main__
__main__.Preprocessor = Preprocessor

BASE = Path(__file__).parent
META = json.loads((BASE / "meta.json").read_text(encoding="utf-8"))
PREP = joblib.load(BASE / "preprocessor.joblib")
MODEL = CatBoostClassifier()
MODEL.load_model(str(BASE / "model_hybrid_pso_catboost.cbm"))
COLS = META["selected_features"]
CATS = [c for c in META["cat_features"] if c in COLS]

st.set_page_config(page_title="Prediksi Gagal Bayar Pindar & Paylater", layout="wide")
st.title("Prediksi Gagal Bayar TWP90 — Pindar & Paylater")
st.caption("Prototipe penelitian; hasil prediksi bukan keputusan kredit dan bukan sistem produksi. Input angka tidak dibatasi rentang pada form.")

with st.expander("Tentang model", expanded=False):
    st.write("Model: ", META["model_name"])
    st.write("Threshold prediksi: ", META["threshold"])

values = {}
st.subheader("Input profil peminjam")
cols = st.columns(3)
for i, f in enumerate(META["all_features"]):
    col = cols[i % 3]
    if f in META["cat_features"]:
        values[f] = col.selectbox(
            f, META["categories"][f], index=None, placeholder="Pilih ...", key=f
        )
    else:
        # Input numeric bebas tanpa batas min/max bawaan; tetap dimulai kosong.
        values[f] = col.number_input(
            f, value=None, placeholder="Masukkan nilai ...", format="%g", key=f
        )

if st.button("Prediksi risiko", type="primary"):
    try:
        missing = [f for f, v in values.items() if v is None]
        if missing:
            st.warning("Mohon isi atau pilih semua data terlebih dahulu: " + ", ".join(missing))
            st.stop()
        row = pd.DataFrame([values])[META["all_features"]]
        row = PREP.transform(row)[COLS]
        prob = float(MODEL.predict_proba(row)[0, 1])
        pred = int(prob >= META["threshold"])
        st.subheader("Hasil")
        st.metric("Probabilitas gagal bayar", f"{prob*100:.2f}%")
        if pred:
            st.error("Prediksi: Berisiko gagal bayar TWP90")
        else:
            st.success("Prediksi: Tidak berisiko gagal bayar TWP90")
        st.caption(f"Threshold yang digunakan: {META['threshold']:.2f}")
    except Exception as e:
        st.exception(e)
