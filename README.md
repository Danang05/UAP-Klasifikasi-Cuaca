# Klasifikasi Fenomena Cuaca: CNN vs MobileNetV2

**Live demo:** (menyusul)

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
| CNN | 78.84% | 78.75% | 392,683 |
| MobileNetV2 | 85.03% | 85.45% | 2,272,075 |

MobileNetV2 unggul 6.71 poin F1 macro dibanding CNN.

![distribusi](artifacts/distribusi.png)
![cm_CNN](artifacts/cm_CNN.png)
![cm_MobileNetV2](artifacts/cm_MobileNetV2.png)
![kurva_CNN](artifacts/kurva_CNN.png)
![kurva_MobileNetV2](artifacts/kurva_MobileNetV2.png)
