
import cv2
from pathlib import Path

# ==========================================
# 1. PENGATURAN FOLDER
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "DATASET"

OUTPUT_DIR = (
    BASE_DIR
    / "RESULTS"
    / "GAMBAR_HASIL_PENGOLAHAN"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. PENGATURAN CROPPING
# ==========================================

X_AWAL = 200
X_AKHIR = 2850

Y_AWAL = 1770
Y_AKHIR = 2360

FORMAT_GAMBAR = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp"
}

# ==========================================
# 3. PROSES PREPROCESSING
# ==========================================

total_berhasil = 0
total_gagal = 0

print("=" * 55)
print("PREPROCESSING CITRA")
print("CROPPING DAN GRAYSCALE")
print("=" * 55)

for folder in INPUT_DIR.iterdir():

    if not folder.is_dir():
        continue

    folder_output = OUTPUT_DIR / folder.name
    folder_output.mkdir(parents=True, exist_ok=True)

    print(f"\nMemproses folder: {folder.name}")

    for file in folder.iterdir():

        if file.suffix.lower() not in FORMAT_GAMBAR:
            continue

        # Membaca gambar asli
        gambar = cv2.imread(str(file))

        if gambar is None:
            print(f"GAGAL membaca: {file.name}")
            total_gagal += 1
            continue

        tinggi, lebar = gambar.shape[:2]

        # Memastikan ukuran gambar sesuai
        if (
            lebar < X_AKHIR
            or tinggi < Y_AKHIR
        ):
            print(f"GAGAL ukuran: {file.name}")
            total_gagal += 1
            continue

        # ==================================
        # 4. CROPPING
        # ==================================

        hasil_crop = gambar[
            Y_AWAL:Y_AKHIR,
            X_AWAL:X_AKHIR
        ]

        # ==================================
        # 5. GRAYSCALE
        # ==================================

        hasil_gray = cv2.cvtColor(
            hasil_crop,
            cv2.COLOR_BGR2GRAY
        )

        # ==================================
        # 6. MENYIMPAN HASIL
        # ==================================

        nama_output = file.stem + ".png"

        path_output = (
            folder_output / nama_output
        )

        berhasil = cv2.imwrite(
            str(path_output),
            hasil_gray
        )

        if berhasil:
            total_berhasil += 1
        else:
            total_gagal += 1
            print(f"GAGAL menyimpan: {file.name}")

# ==========================================
# 7. HASIL AKHIR
# ==========================================

print("\n" + "=" * 55)
print("HASIL PREPROCESSING")
print("=" * 55)

print(f"Berhasil : {total_berhasil}")
print(f"Gagal    : {total_gagal}")

print("\nLokasi hasil:")
print(OUTPUT_DIR)

print("\nPreprocessing selesai.")
