# Prediksi Kelulusan Siswa dengan XGBoost

Model klasifikasi untuk memprediksi apakah seorang siswa **Lulus** atau perlu **Remedial**
berdasarkan kebiasaan belajar dan nilai akademik, lalu menandai siswa yang berisiko
agar dapat didampingi lebih awal.

## Ringkasan

- **Data:** 1.000 siswa, 9 variabel penjelas, target `status` (700 Lulus, 300 Remedial)
- **Model:** XGBoost (`binary:logistic`) dengan early stopping
- **Alat:** Python, pandas, scikit-learn, XGBoost, seaborn (Google Colab)

## Hasil Utama

| Ukuran | Nilai |
|---|---|
| Akurasi (data uji, 200 siswa) | 0,81 |
| ROC AUC (data uji) | 0,858 |
| Akurasi validasi silang 5 lipatan | 0,824 ± 0,019 |
| F1-score Remedial / Lulus | 0,67 / 0,87 |

**Faktor paling berpengaruh:** nilai UTS (0,257), nilai tugas (0,158), jam belajar mingguan (0,111).

Sebanyak 266 dari 1.000 siswa (26,6%) ditandai berisiko (peluang lulus < 50%).

![Confusion matrix dan kurva ROC](figures/3_confusion_matrix_roc.png)

![Tingkat kepentingan fitur](figures/4_kepentingan_fitur.png)

## Alur Pengerjaan

1. Eksplorasi data: data kosong, distribusi kelas, korelasi
2. Persiapan data: one-hot encoding dan pembagian 80/20 berstrata
3. Pelatihan XGBoost dengan early stopping
4. Evaluasi (confusion matrix, ROC AUC) dan validasi silang
5. Analisis fitur berpengaruh
6. Prediksi seluruh siswa dan penandaan siswa berisiko

## Keterbatasan

- Akurasi data latih (93,4%) jauh di atas data uji (81,0%), sehingga model cenderung overfit.
- Data uji dipakai untuk early stopping, jadi hasil uji sedikit optimistis.
- Akurasi 90,9% pada seluruh data tidak mewakili kinerja pada siswa baru karena sebagian besar adalah data latih.
- Belum ada model pembanding (misalnya regresi logistik).
- Cara status Lulus/Remedial ditetapkan tidak diketahui, sehingga pentingnya nilai UTS dan nilai tugas perlu ditafsirkan hati-hati.

## Cara Menjalankan

```bash
pip install -r requirements.txt
jupyter notebook prediksi_kelulusan_siswa.ipynb
```

Memuat model yang sudah dilatih:

```python
from xgboost import XGBClassifier

model = XGBClassifier()
model.load_model("model_xgboost_kelulusan.json")
```

## Isi Repositori

- `prediksi_kelulusan_siswa.ipynb`: notebook utama
- `model_xgboost_kelulusan.json`: model terlatih
- `figures/`: grafik hasil
- `docs/`: laporan lengkap

## Kontak

[Muhammad Khoirul Arifin] · [linkedin.com/in/khoirul-arifin ] · [mcoirularifin@gmail.com]
