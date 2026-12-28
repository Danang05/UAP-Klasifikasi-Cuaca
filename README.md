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

Analisis: 
MobileNetV2 adalah model terbaik, dengan akurasi sekitar 18 poin dan F1 macro
sekitar 20 poin di atas CNN. Hal ini karena MobileNetV2 memakai bobot ImageNet
sehingga sudah mengenali pola visual dasar, sedangkan CNN belajar dari nol.

Kelas tersulit bagi CNN adalah glaze: hanya 24 dari 96 gambar yang benar.
Sisanya banyak ditebak sebagai frost (20), hail (20), dan rime (19).
MobileNetV2 jauh lebih baik pada kelas ini, yaitu 80 dari 96 benar.

Kesalahan terbanyak MobileNetV2 adalah rime ditebak glaze (12 gambar) dan
sandstorm ditebak fogsmog (11 gambar). Kemungkinan penyebabnya kemiripan visual:
rime dan glaze sama-sama lapisan es, sedangkan badai pasir dan kabut/asap
sama-sama membuat pandangan buram.

## Live demo
(https://uap-klasifikasi-cuaca.streamlit.app/)
