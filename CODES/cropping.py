
import cv2
from pathlib import Path

# ==========================================
# 1. PENGATURAN FOLDER
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "DATASET"
OUTPUT_DIR = BASE_DIR / "RESULTS" / "CROPPING"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. KOORDINAT CROPPING
# ==========================================

X_AWAL = 200
X_AKHIR = 2850

Y_AWAL = 1770
Y_AKHIR = 2360

# Format gambar yang didukung
FORMAT_GAMBAR = {".jpg", ".jpeg", ".png", ".bmp"}

# ==========================================
# 3. PROSES CROPPING
# ==========================================

total_berhasil = 0
total_gagal = 0

print("=" * 50)
print("PROSES CROPPING CITRA")
print("=" * 50)

for folder in INPUT_DIR.iterdir():

    if not folder.is_dir():
        continue

    folder_output = OUTPUT_DIR / folder.name
    folder_output.mkdir(parents=True, exist_ok=True)

    for file in folder.iterdir():

        if file.suffix.lower() not in FORMAT_GAMBAR:
            continue

        gambar = cv2.imread(str(file))

        if gambar is None:
            print(f"GAGAL membaca: {file.name}")
            total_gagal += 1
            continue

        tinggi, lebar = gambar.shape[:2]

        # Memastikan ukuran gambar sesuai
        if lebar < X_AKHIR or tinggi < Y_AKHIR:
            print(f"GAGAL ukuran tidak sesuai: {file.name}")
            total_gagal += 1
            continue

        # Melakukan cropping
        hasil_crop = gambar[
            Y_AWAL:Y_AKHIR,
            X_AWAL:X_AKHIR
        ]

        # Menyimpan hasil cropping
        path_output = folder_output / file.name

        berhasil = cv2.imwrite(
            str(path_output),
            hasil_crop
        )

        if berhasil:
            total_berhasil += 1
        else:
            total_gagal += 1
            print(f"GAGAL menyimpan: {file.name}")

# ==========================================
# 4. HASIL
# ==========================================

print("\n" + "=" * 50)
print("HASIL CROPPING")
print("=" * 50)

print(f"Berhasil : {total_berhasil}")
print(f"Gagal    : {total_gagal}")

print("\nLokasi hasil:")
print(OUTPUT_DIR)

print("\nProses selesai.")
