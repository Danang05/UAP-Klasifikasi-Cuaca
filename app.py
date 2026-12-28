import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

MODELS = Path(__file__).parent / "models"
FILES = {"MobileNetV2": "mobilenetv2.onnx", "CNN": "cnn.onnx"}
NAMA = {"dew": "Embun", "fogsmog": "Kabut / asap", "frost": "Embun beku", "glaze": "Lapisan es (glaze)",
        "hail": "Hujan es", "lightning": "Petir", "rain": "Hujan", "rainbow": "Pelangi",
        "rime": "Es rime", "sandstorm": "Badai pasir", "snow": "Salju"}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

st.set_page_config(page_title="Stasiun Amat Cuaca", page_icon="🌦️", layout="wide")
if not (MODELS / "metrics.json").exists():
    st.error("Model belum ada. Jalankan notebook di Colab, lalu ekstrak models.zip ke folder models/.")
    st.stop()
metrics = json.loads((MODELS / "metrics.json").read_text())
classes = metrics["classes"]

@st.cache_resource
def load(name):
    return ort.InferenceSession(str(MODELS / FILES[name]), providers=["CPUExecutionProvider"])

def to_array(img):
    a = np.asarray(img.resize((224, 224), Image.BILINEAR), np.float32) / 255
    return ((a - MEAN) / STD).transpose(2, 0, 1)

def predict(name, arr):
    z = load(name).run(None, {"x": arr[None].astype(np.float32)})[0][0]
    e = np.exp(z - z.max())
    return e / e.sum()

def run(choice, arr):
    names = FILES if choice == "Ensemble" else [choice]
    return np.mean([predict(n, arr) for n in names], axis=0)

def occlusion(choice, img, target, base, grid=7):
    """XAI: tutup tiap kotak gambar, lihat seberapa turun keyakinan model."""
    arr, size = to_array(img), 224 // grid
    heat = np.zeros((grid, grid))
    for i in range(grid):
        for j in range(grid):
            x = arr.copy()
            x[:, i*size:(i+1)*size, j*size:(j+1)*size] = 0
            heat[i, j] = max(base - run(choice, x)[target], 0)
    heat = heat / (heat.max() or 1)
    mask = np.asarray(Image.fromarray(np.uint8(heat * 255)).resize(img.size, Image.BILINEAR), np.float32)[..., None] / 255
    pic = np.asarray(img, np.float32)
    red = np.array([255, 60, 0], np.float32)
    return Image.fromarray(np.uint8(pic * (1 - 0.65 * mask) + red * 0.65 * mask))

st.title("Stasiun Amat Cuaca")
st.write("Unggah atau potret langit dan permukaan, model menebak satu dari 11 fenomena cuaca.")
tab1, tab2 = st.tabs(["Amati foto", "Perbandingan model"])

with tab1:
    choice = st.radio("Model", ["MobileNetV2", "CNN", "Ensemble"], horizontal=True)
    source = st.radio("Sumber gambar", ["Unggah berkas", "Kamera"], horizontal=True)
    files = ([st.camera_input("Ambil foto")] if source == "Kamera" else
             st.file_uploader("Pilih gambar (boleh lebih dari satu)", ["jpg", "jpeg", "png", "webp"],
                              accept_multiple_files=True))
    rows = []
    for n, f in enumerate(f for f in (files or []) if f):
        try:
            img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        except Exception:
            st.error(f"{f.name} tidak bisa dibaca. Coba berkas JPG atau PNG lain.")
            continue
        img.thumbnail((900, 900))
        p = run(choice, to_array(img))
        top = int(p.argmax())
        left, right = st.columns(2)
        left.image(img, use_container_width=True)
        right.subheader(NAMA.get(classes[top], classes[top]))
        right.write(f"Keyakinan {p[top]:.1%}")
        if p[top] < 0.6:
            right.warning("Model ragu. Gambar ini mungkin di luar 11 kelas atau kurang jelas.")
        best = p.argsort()[::-1][:5]
        right.bar_chart(pd.DataFrame({"Peluang": p[best]}, index=[NAMA.get(classes[i], classes[i]) for i in best]),
                        horizontal=True)
        if right.toggle("Tampilkan area yang memengaruhi tebakan", key=f"xai{n}"):
            right.image(occlusion(choice, img, top, p[top]), caption="Makin merah, makin berpengaruh")
        rows.append({"berkas": f.name, "prediksi": classes[top], "keyakinan": round(float(p[top]), 4)})
    if rows:
        st.download_button("Unduh hasil (CSV)", pd.DataFrame(rows).to_csv(index=False), "hasil.csv")

with tab2:
    m = metrics["models"]
    st.dataframe(pd.DataFrame({n: {"Akurasi": v["accuracy"], "F1 macro": v["f1_macro"],
                                   "Ukuran (MB)": v.get("size_mb")} for n, v in m.items()}).T.style.format(precision=4))
    st.subheader("F1 per kelas")
    st.bar_chart(pd.DataFrame({n: v["per_class_f1"] for n, v in m.items()}), stack=False)
    st.subheader("Kurva validasi (F1 per epoch)")
    for col, (n, h) in zip(st.columns(2), metrics["history"].items()):
        col.write(n)
        col.line_chart(pd.DataFrame(h)[["val_f1"]])
    st.subheader("Confusion matrix data uji")
    for col, n in zip(st.columns(2), FILES):
        col.image(str(MODELS / f"cm_{n}.png"), caption=n)
