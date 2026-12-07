# Klasifikasi Citra Pena dan Pensil Menggunakan GLCM dan K-Nearest Neighbor (KNN)

## Deskripsi Proyek

Proyek ini merupakan implementasi pengenalan pola untuk mengklasifikasikan citra objek alat tulis ke dalam dua kategori, yaitu **PENA** dan **PENSIL**.

Metode yang digunakan adalah **Gray Level Co-occurrence Matrix (GLCM)** untuk ekstraksi fitur tekstur dan **K-Nearest Neighbor (KNN)** untuk proses klasifikasi.

## Tujuan

1. Menerapkan preprocessing citra sebelum ekstraksi fitur.
2. Mengekstraksi karakteristik tekstur citra menggunakan GLCM.
3. Mengklasifikasikan objek ke dalam kategori PENA atau PENSIL menggunakan KNN.
4. Mengevaluasi kinerja model berdasarkan data pengujian.

## Metode yang Digunakan

### 1. Preprocessing
Citra diproses melalui tahapan cropping dan konversi grayscale.

### 2. Ekstraksi Fitur GLCM
Ekstraksi fitur tekstur dilakukan menggunakan empat arah, yaitu 0°, 45°, 90°, dan 135°, dengan jarak piksel 1.

Fitur yang digunakan:
- Contrast
- Homogeneity
- Energy
- Correlation

### 3. Klasifikasi KNN
Fitur hasil ekstraksi digunakan sebagai masukan algoritma K-Nearest Neighbor (KNN). Proses klasifikasi menggunakan standardisasi fitur dan pemilihan nilai K melalui GridSearchCV.

## Hasil Pengujian

Berdasarkan pengujian pada data testing, model memperoleh:

- **Akurasi: 100%**
- Jumlah data training: 216 citra
- Jumlah data testing: 54 citra
- Kelas klasifikasi: PENA dan PENSIL

Hasil tersebut merupakan performa pada pembagian dataset yang digunakan dalam penelitian ini.

## Struktur Proyek

```text
PROJECT_PENGENALAN_POLA/
├── CODES/
├── DATASET/
├── RESULTS/
│   ├── DATA_SPLIT/
│   ├── FEATURE_EXTRACTION/
│   └── KLASIFIKASI/
├── .gitignore
├── README.md
└── requirements.txt
```

## Teknologi

- Python
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Catatan

Folder dataset asli serta beberapa hasil pengolahan citra dan matriks GLCM tidak disertakan dalam repository karena ukuran file yang relatif besar. File tersebut tetap digunakan dalam proses penelitian secara lokal.

## Penulis

Mahasiswa Teknik Informatika

## Lisensi

Proyek ini dibuat untuk keperluan akademik dan pembelajaran.