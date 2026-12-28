# Implementasi CNN dan MobileNetV2 untuk Klasifikasi Fenomena Cuaca Berdasarkan Citra Digital

## Deskripsi
Pengenalan fenomena cuaca dari foto dapat membantu pemantauan kondisi lapangan. Proyek ini membandingkan CNN yang dilatih dari nol dengan MobileNetV2 (transfer learning) dan menyajikannya sebagai aplikasi web.

Dataset: [Weather Image Recognition (Kaggle)](https://www.kaggle.com/datasets/jehanbhathena/weather-dataset), 11 kelas, sekitar 6.800 gambar. Pembagian 70/15/15 (stratified).

## Instalasi
1. Unggah `train_colab.ipynb` ke Google Colab, pilih T4 GPU, Run all.
2. Ekstrak `models.zip` ke folder `models/`.
3. `pdm install` lalu `pdm run streamlit run app.py`

## Model
- CNN: 4 blok konvolusi (32-256 filter), global average pooling, dropout.
- MobileNetV2: bobot ImageNet, latih lapisan akhir lalu fine-tuning.

## Hasil dan analisis
| Model | Akurasi | F1 macro |
|---|---|---|
| CNN |  0.7272 | 0.7083 |
| MobileNetV2 | 0.9068 | 0.9130 |
| Ensemble | 0.9049 | 0.9099 |

![CNN](models/cm_CNN.png)
![MobileNetV2](models/cm_MobileNetV2.png)

Analisis: (isi setelah training: model terbaik, kelas yang sering tertukar, dan alasannya)

## Live demo
(https://uap-klasifikasi-cuaca.streamlit.app/)
