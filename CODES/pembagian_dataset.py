
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# ==================================================
# KONFIGURASI FOLDER
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

FILE_INPUT = (
    ROOT / "RESULTS" /
    "FEATURE_EXTRACTION" /
    "hasil_ekstraksi_glcm.csv"
)

FOLDER_OUTPUT = ROOT / "RESULTS" / "DATA_SPLIT"
FOLDER_OUTPUT.mkdir(parents=True, exist_ok=True)

# ==================================================
# KONFIGURASI PEMBAGIAN DATASET
# ==================================================

UKURAN_TESTING = 0.20
RANDOM_STATE = 42

# ==================================================
# PROSES PEMBAGIAN DATASET
# ==================================================

def main():

    if not FILE_INPUT.exists():
        print("ERROR: File hasil ekstraksi fitur tidak ditemukan.")
        return

    df = pd.read_csv(FILE_INPUT)

    kolom_wajib = [
        "Nama_Foto",
        "Variasi",
        "Kelas",
        "Contrast",
        "Homogeneity",
        "Energy",
        "Correlation"
    ]

    if not all(kolom in df.columns for kolom in kolom_wajib):
        print("ERROR: Kolom dataset tidak lengkap.")
        return

    if df.isnull().any().any():
        print("ERROR: Dataset memiliki nilai kosong.")
        return

    if df["Nama_Foto"].duplicated().any():
        print("ERROR: Ditemukan nama foto duplikat.")
        return

    if set(df["Kelas"].unique()) != {"PENA", "PENSIL"}:
        print("ERROR: Kelas dataset tidak sesuai.")
        return

    # Memisahkan data training dan testing
    data_training, data_testing = train_test_split(
        df,
        test_size=UKURAN_TESTING,
        random_state=RANDOM_STATE,
        stratify=df["Kelas"]
    )

    # Mengatur ulang indeks
    data_training = data_training.reset_index(drop=True)
    data_testing = data_testing.reset_index(drop=True)

    # Menyimpan CSV
    path_training = FOLDER_OUTPUT / "data_training.csv"
    path_testing = FOLDER_OUTPUT / "data_testing.csv"

    data_training.to_csv(
        path_training,
        index=False
    )

    data_testing.to_csv(
        path_testing,
        index=False
    )

    # ==================================================
    # RINGKASAN HASIL
    # ==================================================

    print("\n================================")
    print("HASIL PEMBAGIAN DATASET")
    print("================================")

    print(f"Total dataset  : {len(df)}")
    print(f"Data training : {len(data_training)}")
    print(f"Data testing  : {len(data_testing)}")

    print("\nDistribusi kelas TRAINING:")
    print(data_training["Kelas"].value_counts().to_string())

    print("\nDistribusi kelas TESTING:")
    print(data_testing["Kelas"].value_counts().to_string())

    print("\nDistribusi variasi TRAINING:")
    print(data_training["Variasi"].value_counts().to_string())

    print("\nDistribusi variasi TESTING:")
    print(data_testing["Variasi"].value_counts().to_string())

    print("\n================================")
    print("FILE BERHASIL DISIMPAN")
    print("================================")
    print(path_training)
    print(path_testing)


if __name__ == "__main__":
    main()
