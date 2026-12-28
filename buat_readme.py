import json, sys

m = json.load(open("artifacts/info.json"))["metrics"]
demo = sys.argv[1] if len(sys.argv) > 1 else "(menyusul)"
baik, lain = sorted(m, key=lambda n: m[n]["f1_macro"], reverse=True)
selisih = (m[baik]["f1_macro"] - m[lain]["f1_macro"]) * 100
tabel = "\n".join(f"| {n} | {v['accuracy']:.2%} | {v['f1_macro']:.2%} | {v['parameter']:,} |" for n, v in m.items())
gambar = "\n".join(f"![{f}](artifacts/{f}.png)" for f in
                   ["distribusi", "cm_CNN", "cm_MobileNetV2", "kurva_CNN", "kurva_MobileNetV2"])

teks = f"""# Klasifikasi Fenomena Cuaca: CNN vs MobileNetV2

**Live demo:** {demo}

## Deskripsi Proyek
Aplikasi web untuk mengenali 11 fenomena cuaca dari citra digital, sekaligus membandingkan CNN yang dilatih dari nol dengan MobileNetV2 (transfer learning).

Dataset: https://www.kaggle.com/datasets/jehanbhathena/weather-dataset

## Instalasi
    pip install -r requirements.txt
    python app.py

## Model
- CNN: 4 blok Conv-BatchNorm-ReLU-MaxPool, lalu Global Average Pooling.
- MobileNetV2: bobot ImageNet, lalu fine-tuning 30 lapisan akhir.
- Data dibagi 70/15/15, augmentasi hanya pada data latih.

## Hasil dan Analisis
| Model | Accuracy | F1 macro | Parameter |
|---|---|---|---|
{tabel}

{baik} unggul {selisih:.2f} poin F1 macro dibanding {lain}.

{gambar}
"""
open("README.md", "w", encoding="utf-8").write(teks)
print("README.md dibuat")