
import numpy as np
import pandas as pd
from pathlib import Path

# ==================================================
# KONFIGURASI FOLDER
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

FOLDER_INPUT = ROOT / "RESULTS" / "GLCM"
FOLDER_OUTPUT = ROOT / "RESULTS" / "FEATURE_EXTRACTION"

FOLDER_OUTPUT.mkdir(parents=True, exist_ok=True)

VARIASI = {
    "PENA_1": ("PENA 1", "PENA"),
    "PENA_2": ("PENA 2", "PENA"),
    "PENSIL_1": ("PENSIL 1", "PENSIL"),
    "PENSIL_2": ("PENSIL 2", "PENSIL")
}

LEVEL = 8


# ==================================================
# FUNGSI PERHITUNGAN FITUR GLCM
# ==================================================

def hitung_fitur(matriks):
    matriks = np.asarray(matriks, dtype=np.float64)

    if matriks.shape != (LEVEL, LEVEL):
        raise ValueError("Ukuran matriks GLCM harus 8 x 8.")

    total = matriks.sum()

    if total <= 0:
        raise ValueError("Matriks GLCM kosong.")

    # Normalisasi untuk memastikan jumlah probabilitas = 1
    P = matriks / total

    i, j = np.indices(P.shape)

    # 1. Contrast
    contrast = np.sum((i - j) ** 2 * P)

    # 2. Homogeneity
    homogeneity = np.sum(P / (1 + (i - j) ** 2))

    # 3. Energy
    energy = np.sum(P ** 2)

    # 4. Correlation
    mean_i = np.sum(i * P)
    mean_j = np.sum(j * P)

    std_i = np.sqrt(np.sum(((i - mean_i) ** 2) * P))
    std_j = np.sqrt(np.sum(((j - mean_j) ** 2) * P))

    if std_i == 0 or std_j == 0:
        correlation = 1.0
    else:
        covariance = np.sum(
            (i - mean_i) * (j - mean_j) * P
        )

        correlation = covariance / (std_i * std_j)

    return {
        "Contrast": contrast,
        "Homogeneity": homogeneity,
        "Energy": energy,
        "Correlation": correlation
    }


# ==================================================
# PROSES EKSTRAKSI FITUR
# ==================================================

def main():
    seluruh_hasil = []

    total_foto = 0
    total_gagal = 0

    for nama_file, (nama_variasi, kelas) in VARIASI.items():

        path_csv = FOLDER_INPUT / f"{nama_file}.csv"

        if not path_csv.exists():
            print(f"ERROR: File tidak ditemukan: {nama_file}.csv")
            total_gagal += 1
            continue

        df = pd.read_csv(path_csv)

        kolom_glcm = [
            f"GLCM_{i}_{j}"
            for i in range(LEVEL)
            for j in range(LEVEL)
        ]

        kolom_wajib = ["Nama_Foto", "Sudut"] + kolom_glcm

        if not all(kolom in df.columns for kolom in kolom_wajib):
            print(f"ERROR: Struktur CSV tidak sesuai: {nama_file}.csv")
            total_gagal += 1
            continue

        print(f"\nMengekstraksi fitur: {nama_variasi}")

        jumlah_sebelumnya = len(seluruh_hasil)

        for nama_foto, grup in df.groupby("Nama_Foto"):

            fitur_per_arah = []

            try:
                if len(grup) != 4:
                    raise ValueError(
                        f"Jumlah matriks arah tidak lengkap: {len(grup)}"
                    )

                sudut_tersedia = set(grup["Sudut"].astype(str))

                if sudut_tersedia != {"0", "45", "90", "135"}:
                    raise ValueError("Arah GLCM tidak lengkap atau duplikat.")

                for _, baris in grup.iterrows():

                    matriks = baris[kolom_glcm].to_numpy(
                        dtype=np.float64
                    ).reshape(LEVEL, LEVEL)

                    fitur = hitung_fitur(matriks)
                    fitur_per_arah.append(fitur)

                hasil_rata_rata = {
                    nama_fitur: np.mean([
                        fitur[nama_fitur]
                        for fitur in fitur_per_arah
                    ])
                    for nama_fitur in [
                        "Contrast",
                        "Homogeneity",
                        "Energy",
                        "Correlation"
                    ]
                }

                seluruh_hasil.append({
                    "Nama_Foto": nama_foto,
                    "Variasi": nama_variasi,
                    "Kelas": kelas,
                    **hasil_rata_rata
                })

                total_foto += 1

            except Exception as e:
                print(f"GAGAL: {nama_foto} - {e}")
                total_gagal += 1

        jumlah_baru = len(seluruh_hasil) - jumlah_sebelumnya
        print(f"Foto berhasil diekstraksi: {jumlah_baru}")

    # ==================================================
    # SIMPAN HASIL
    # ==================================================

    if seluruh_hasil:
        hasil = pd.DataFrame(seluruh_hasil)

        hasil = hasil.sort_values(
            by=["Variasi", "Nama_Foto"]
        ).reset_index(drop=True)

        path_output = (
            FOLDER_OUTPUT / "hasil_ekstraksi_glcm.csv"
        )

        hasil.to_csv(
            path_output,
            index=False,
            float_format="%.10f"
        )

        print("\n================================")
        print("RINGKASAN EKSTRAKSI FITUR")
        print("================================")
        print(f"Foto berhasil : {total_foto}")
        print(f"Foto gagal    : {total_gagal}")
        print(f"Jumlah fitur  : 4")
        print(f"Jumlah data   : {len(hasil)}")
        print(f"Output        : {path_output}")

        print("\nContoh hasil:")
        print(hasil.head().to_string(index=False))

    else:
        print("\nTidak ada data yang berhasil diekstraksi.")


if __name__ == "__main__":
    main()
