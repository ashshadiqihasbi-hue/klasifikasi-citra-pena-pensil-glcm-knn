
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

# ==================================================
# KONFIGURASI FOLDER
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

FOLDER_INPUT = ROOT / "RESULTS" / "GAMBAR_HASIL_PENGOLAHAN"
FOLDER_OUTPUT = ROOT / "RESULTS" / "GLCM"

FOLDER_OUTPUT.mkdir(parents=True, exist_ok=True)

# ==================================================
# KONFIGURASI GLCM
# ==================================================

JUMLAH_LEVEL = 8

ARAH = {
    "0": (0, 1),
    "45": (-1, 1),
    "90": (-1, 0),
    "135": (-1, -1)
}


# ==================================================
# FUNGSI KUANTISASI CITRA
# ==================================================

def kuantisasi_citra(citra):
    citra = citra.astype(np.uint16)
    hasil = (citra * JUMLAH_LEVEL) // 256

    return hasil.astype(np.uint8)


# ==================================================
# FUNGSI PEMBENTUKAN MATRIKS GLCM
# ==================================================

def hitung_glcm(citra, dy, dx):
    tinggi, lebar = citra.shape

    if dy >= 0:
        y1 = slice(0, tinggi - dy)
        y2 = slice(dy, tinggi)
    else:
        y1 = slice(-dy, tinggi)
        y2 = slice(0, tinggi + dy)

    if dx >= 0:
        x1 = slice(0, lebar - dx)
        x2 = slice(dx, lebar)
    else:
        x1 = slice(-dx, lebar)
        x2 = slice(0, lebar + dx)

    bagian_1 = citra[y1, x1]
    bagian_2 = citra[y2, x2]

    matriks = np.zeros(
        (JUMLAH_LEVEL, JUMLAH_LEVEL),
        dtype=np.float64
    )

    np.add.at(
        matriks,
        (bagian_1.ravel(), bagian_2.ravel()),
        1
    )

    total = matriks.sum()

    if total > 0:
        matriks /= total

    return matriks


# ==================================================
# PROSES SELURUH DATASET
# ==================================================

def main():
    if not FOLDER_INPUT.exists():
        print("ERROR: Folder hasil preprocessing tidak ditemukan.")
        return

    variasi = [
        "PENA 1",
        "PENA 2",
        "PENSIL 1",
        "PENSIL 2"
    ]

    total_berhasil = 0
    total_gagal = 0

    kolom_matriks = [
        f"GLCM_{i}_{j}"
        for i in range(JUMLAH_LEVEL)
        for j in range(JUMLAH_LEVEL)
    ]

    for nama_variasi in variasi:
        folder_variasi = FOLDER_INPUT / nama_variasi

        if not folder_variasi.exists():
            print(f"Folder tidak ditemukan: {nama_variasi}")
            total_gagal += 1
            continue

        data = []

        daftar_foto = sorted([
            file for file in folder_variasi.iterdir()
            if file.suffix.lower() in [".png", ".jpg", ".jpeg", ".bmp"]
        ])

        print(f"\nMemproses {nama_variasi}...")

        for file in daftar_foto:
            citra = cv2.imread(
                str(file),
                cv2.IMREAD_GRAYSCALE
            )

            if citra is None:
                print(f"GAGAL membaca: {file.name}")
                total_gagal += 1
                continue

            citra_kuantisasi = kuantisasi_citra(citra)

            for nama_arah, (dy, dx) in ARAH.items():
                matriks = hitung_glcm(
                    citra_kuantisasi,
                    dy,
                    dx
                )

                baris = {
                    "Nama_Foto": file.name,
                    "Sudut": nama_arah
                }

                for i in range(JUMLAH_LEVEL):
                    for j in range(JUMLAH_LEVEL):
                        baris[f"GLCM_{i}_{j}"] = matriks[i, j]

                data.append(baris)

            total_berhasil += 1

        if data:
            df = pd.DataFrame(data)

            nama_file_output = (
                nama_variasi.replace(" ", "_") + ".csv"
            )

            path_output = FOLDER_OUTPUT / nama_file_output

            df.to_csv(
                path_output,
                index=False,
                float_format="%.10f"
            )

            print(f"Jumlah foto berhasil: {len(daftar_foto)}")
            print(f"Jumlah baris matriks: {len(df)}")
            print(f"CSV tersimpan: {path_output.name}")

    print("\n================================")
    print("RINGKASAN PEMBENTUKAN GLCM")
    print("================================")
    print(f"Foto berhasil diproses : {total_berhasil}")
    print(f"Foto gagal diproses    : {total_gagal}")
    print(f"Jumlah tingkat keabuan : {JUMLAH_LEVEL}")
    print(f"Jumlah arah GLCM       : {len(ARAH)}")
    print(f"Ukuran matriks         : {JUMLAH_LEVEL} x {JUMLAH_LEVEL}")
    print(f"Folder hasil           : {FOLDER_OUTPUT}")


if __name__ == "__main__":
    main()
