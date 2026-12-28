import json
import numpy as np
import pandas as pd
import streamlit as st
import onnxruntime as ort
from PIL import Image, ImageOps

# nama kelas dalam bahasa Indonesia
label_indo = {
    "dew": "Embun", "fogsmog": "Kabut/Asap", "frost": "Embun beku", "glaze": "Lapisan es",
    "hail": "Hujan es", "lightning": "Petir", "rain": "Hujan", "rainbow": "Pelangi",
    "rime": "Es rime", "sandstorm": "Badai pasir", "snow": "Salju",
}
# ikon dan warna kartu hasil
gaya = {
    "dew": ("💧", "#00897B"), "fogsmog": ("🌫️", "#607D8B"), "frost": ("❄️", "#0288D1"),
    "glaze": ("🧊", "#0097A7"), "hail": ("🌨️", "#3F51B5"), "lightning": ("⚡", "#6A1B9A"),
    "rain": ("🌧️", "#1565C0"), "rainbow": ("🌈", "#D81B60"), "rime": ("🌬️", "#5E35B1"),
    "sandstorm": ("🏜️", "#BF5B00"), "snow": ("☃️", "#1E88E5"),
}
file_model = {"MobileNetV2": "models/mobilenetv2.onnx", "CNN": "models/cnn.onnx"}

st.set_page_config(page_title="Klasifikasi Cuaca")

with open("models/metrics.json") as f:
    hasil = json.load(f)
kelas = hasil["classes"]


@st.cache_resource
def load_model(path):
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def preprocessing(gambar):
    # harus sama dengan preprocessing waktu training
    x = np.array(gambar.resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    x = x.transpose(2, 0, 1)
    return x[np.newaxis].astype(np.float32)


def prediksi(model, x):
    skor = model.run(None, {"x": x})[0][0]
    # softmax, ubah skor jadi peluang
    exp = np.exp(skor - skor.max())
    return exp / exp.sum()


def area_penting(model, gambar, idx, peluang_awal):
    # gambar dibagi 7x7 kotak, ditutup satu-satu
    # kalau peluang turun banyak berarti kotak itu penting
    x = preprocessing(gambar)
    peta = np.zeros((7, 7))
    for baris in range(7):
        for kolom in range(7):
            tutup = x.copy()
            tutup[:, :, baris * 32:(baris + 1) * 32, kolom * 32:(kolom + 1) * 32] = 0
            peta[baris, kolom] = max(peluang_awal - prediksi(model, tutup)[idx], 0)

    if peta.max() > 0:
        peta = peta / peta.max()
    mask = Image.fromarray((peta * 180).astype(np.uint8)).resize(gambar.size, Image.BILINEAR)
    merah = Image.new("RGB", gambar.size, (255, 0, 0))
    return Image.composite(merah, gambar, mask)


st.markdown("""
<style>
.stApp {background: linear-gradient(180deg, #CDEBFF 0%, #FFF6E5 100%); color: #132A36;}
.stTabs [data-baseweb="tab-list"] {background: #FFE3B3; border-radius: 12px; padding: 4px 12px; gap: 20px;}
[data-testid="stRadio"], [data-testid="stFileUploader"] {background: white; padding: 12px; border-radius: 12px;}
.judul {background: linear-gradient(90deg, #1565C0, #7B1FA2, #D81B60); color: white;
        padding: 24px; border-radius: 16px; margin-bottom: 20px;}
.judul h1 {color: white; margin: 0; padding: 0;}
.kartu {color: white; padding: 20px; border-radius: 16px; margin: 12px 0; font-size: 24px;}
[data-testid="stMetric"] {background: white; padding: 12px; border-radius: 12px; border-left: 6px solid #D81B60;}
</style>
<div class="judul"><h1>🌦️ Klasifikasi Fenomena Cuaca</h1>Perbandingan CNN dan MobileNetV2</div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🔍 Prediksi", "📊 Perbandingan model"])

with tab1:
    pilihan = st.radio("Pilih model", list(file_model), horizontal=True)
    upload = st.file_uploader("Upload gambar", type=["jpg", "jpeg", "png"])
    if st.checkbox("Pakai kamera"):
        upload = st.camera_input("Ambil foto")

    if upload is not None:
        gambar = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
        gambar.thumbnail((700, 700))
        st.image(gambar)

        model = load_model(file_model[pilihan])
        peluang = prediksi(model, preprocessing(gambar))
        idx = int(peluang.argmax())

        ikon, warna = gaya[kelas[idx]]
        st.markdown(f'<div class="kartu" style="background:{warna}">{ikon} <b>{label_indo[kelas[idx]]}</b>'
                    f'<br>Keyakinan {peluang[idx] * 100:.2f}%</div>', unsafe_allow_html=True)
        if peluang[idx] < 0.6:
            st.warning("Model kurang yakin dengan gambar ini")

        tabel = pd.DataFrame({"Kelas": [label_indo[k] for k in kelas], "Peluang": peluang})
        tabel = tabel.sort_values("Peluang", ascending=False).head(5)
        st.bar_chart(tabel, x="Kelas", y="Peluang", color="#D81B60")

        if st.checkbox("Lihat area yang berpengaruh"):
            st.image(area_penting(model, gambar, idx, peluang[idx]))
with tab2:
    st.subheader("Perbandingan pada data uji")
    for nama in file_model:
        m = hasil["models"][nama]
        kol1, kol2 = st.columns(2)
        kol1.metric(f"Akurasi {nama}", f"{m['accuracy'] * 100:.2f}%")
        kol2.metric(f"F1-score {nama}", f"{m['f1_macro'] * 100:.2f}%")

    st.subheader("F1-score tiap kelas")
    f1 = pd.DataFrame({nama: hasil["models"][nama]["per_class_f1"] for nama in file_model})
    st.bar_chart(f1, stack=False, color=["#1565C0", "#FF8F00"])

    st.subheader("Grafik training")
    for col, nama in zip(st.columns(2), file_model):
        col.write(nama)
        col.line_chart(pd.DataFrame(hasil["history"][nama])[["train_loss", "val_loss"]], color=["#1565C0", "#D81B60"])

    st.subheader("Confusion matrix")
    for col, nama in zip(st.columns(2), file_model):
        col.image(f"models/cm_{nama}.png", caption=nama)