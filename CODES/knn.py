
import pandas as pd
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ==================================================
# KONFIGURASI FOLDER
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

FILE_TRAINING = (
    ROOT / "RESULTS" / "DATA_SPLIT" / "data_training.csv"
)

FILE_TESTING = (
    ROOT / "RESULTS" / "DATA_SPLIT" / "data_testing.csv"
)

FOLDER_OUTPUT = ROOT / "RESULTS" / "KLASIFIKASI"
FOLDER_OUTPUT.mkdir(parents=True, exist_ok=True)

# ==================================================
# KONFIGURASI KNN
# ==================================================

FITUR = [
    "Contrast",
    "Homogeneity",
    "Energy",
    "Correlation"
]

DAFTAR_K = [1, 3, 5, 7, 9]

JUMLAH_FOLD = 5
RANDOM_STATE = 42

LABEL = ["PENA", "PENSIL"]


# ==================================================
# PROSES KLASIFIKASI
# ==================================================

def main():

    # Memeriksa file input
    if not FILE_TRAINING.exists() or not FILE_TESTING.exists():
        print("ERROR: File training atau testing tidak ditemukan.")
        return

    # Membaca dataset
    training = pd.read_csv(FILE_TRAINING)
    testing = pd.read_csv(FILE_TESTING)

    print("================================")
    print("KLASIFIKASI KNN")
    print("================================")

    print(f"Data training : {len(training)}")
    print(f"Data testing  : {len(testing)}")

    # Memeriksa fitur dan label
    if not all(fitur in training.columns for fitur in FITUR):
        print("ERROR: Fitur training tidak lengkap.")
        return

    if not all(fitur in testing.columns for fitur in FITUR):
        print("ERROR: Fitur testing tidak lengkap.")
        return

    if training[FITUR].isnull().any().any():
        print("ERROR: Terdapat nilai kosong pada training.")
        return

    if testing[FITUR].isnull().any().any():
        print("ERROR: Terdapat nilai kosong pada testing.")
        return

    X_train = training[FITUR]
    y_train = training["Kelas"]

    X_test = testing[FITUR]
    y_test = testing["Kelas"]

    # ==================================================
    # MEMBANGUN PIPELINE
    # ==================================================

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(
            metric="euclidean"
        ))
    ])

    # ==================================================
    # VALIDASI SILANG DAN PENGUJIAN NILAI K
    # ==================================================

    cross_validation = StratifiedKFold(
        n_splits=JUMLAH_FOLD,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    pencarian = GridSearchCV(
        estimator=pipeline,
        param_grid={
            "knn__n_neighbors": DAFTAR_K
        },
        scoring="accuracy",
        cv=cross_validation,
        refit=True,
        return_train_score=True
    )

    print("\nMenguji beberapa nilai K...")
    print(f"Nilai K yang diuji: {DAFTAR_K}")
    print(f"Jumlah fold: {JUMLAH_FOLD}")

    pencarian.fit(X_train, y_train)

    # ==================================================
    # HASIL PENGUJIAN NILAI K
    # ==================================================

    hasil_cv = pd.DataFrame(
        pencarian.cv_results_
    )

    hasil_k = pd.DataFrame({
        "K": hasil_cv["param_knn__n_neighbors"].astype(int),
        "Rata_Rata_Akurasi_CV": hasil_cv["mean_test_score"],
        "Standar_Deviasi_CV": hasil_cv["std_test_score"],
        "Rata_Rata_Akurasi_Training": hasil_cv["mean_train_score"],
        "Ranking": hasil_cv["rank_test_score"]
    })

    hasil_k = hasil_k.sort_values(
        by=["Ranking", "K"]
    ).reset_index(drop=True)

    hasil_k.to_csv(
        FOLDER_OUTPUT / "hasil_pengujian_nilai_k.csv",
        index=False,
        float_format="%.6f"
    )

    print("\n================================")
    print("HASIL PENGUJIAN NILAI K")
    print("================================")

    print(
        hasil_k.to_string(
            index=False,
            formatters={
                "Rata_Rata_Akurasi_CV": "{:.4f}".format,
                "Standar_Deviasi_CV": "{:.4f}".format,
                "Rata_Rata_Akurasi_Training": "{:.4f}".format
            }
        )
    )

    nilai_k_terbaik = pencarian.best_params_[
        "knn__n_neighbors"
    ]

    print("\n================================")
    print("MODEL TERBAIK")
    print("================================")

    print(f"Nilai K terbaik       : {nilai_k_terbaik}")
    print(
        "Akurasi rata-rata CV : "
        f"{pencarian.best_score_ * 100:.2f}%"
    )

    # ==================================================
    # PENGUJIAN AKHIR PADA DATA TESTING
    # ==================================================

    model_terbaik = pencarian.best_estimator_

    prediksi = model_terbaik.predict(X_test)

    akurasi = accuracy_score(
        y_test,
        prediksi
    )

    matriks_konfusi = confusion_matrix(
        y_test,
        prediksi,
        labels=LABEL
    )

    laporan = classification_report(
        y_test,
        prediksi,
        labels=LABEL,
        target_names=LABEL,
        zero_division=0,
        output_dict=True
    )

    print("\n================================")
    print("HASIL PENGUJIAN DATA TESTING")
    print("================================")

    print(f"Nilai K digunakan : {nilai_k_terbaik}")
    print(f"Data diuji        : {len(testing)}")
    print(f"Akurasi           : {akurasi * 100:.2f}%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            prediksi,
            labels=LABEL,
            target_names=LABEL,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(
        pd.DataFrame(
            matriks_konfusi,
            index=[f"Aktual_{kelas}" for kelas in LABEL],
            columns=[f"Prediksi_{kelas}" for kelas in LABEL]
        )
    )

    # ==================================================
    # MENYIMPAN HASIL PREDIKSI
    # ==================================================

    hasil_prediksi = testing[
        ["Nama_Foto", "Variasi", "Kelas"]
    ].copy()

    hasil_prediksi["Prediksi"] = prediksi

    hasil_prediksi["Status"] = (
        hasil_prediksi["Kelas"] ==
        hasil_prediksi["Prediksi"]
    ).map({
        True: "Benar",
        False: "Salah"
    })

    hasil_prediksi.to_csv(
        FOLDER_OUTPUT / "hasil_prediksi_knn.csv",
        index=False
    )

    # Menyimpan confusion matrix
    df_konfusi = pd.DataFrame(
        matriks_konfusi,
        index=LABEL,
        columns=LABEL
    )

    df_konfusi.to_csv(
        FOLDER_OUTPUT / "confusion_matrix.csv"
    )

    # Menyimpan ringkasan evaluasi
    ringkasan = pd.DataFrame([{
        "Nilai_K": nilai_k_terbaik,
        "Jumlah_Data_Testing": len(testing),
        "Akurasi": akurasi,
        "Precision_Macro": laporan["macro avg"]["precision"],
        "Recall_Macro": laporan["macro avg"]["recall"],
        "F1_Macro": laporan["macro avg"]["f1-score"]
    }])

    ringkasan.to_csv(
        FOLDER_OUTPUT / "ringkasan_evaluasi.csv",
        index=False,
        float_format="%.6f"
    )

    print("\n================================")
    print("FILE HASIL KLASIFIKASI")
    print("================================")

    print("1. hasil_pengujian_nilai_k.csv")
    print("2. hasil_prediksi_knn.csv")
    print("3. confusion_matrix.csv")
    print("4. ringkasan_evaluasi.csv")

    print(f"\nLokasi output: {FOLDER_OUTPUT}")


if __name__ == "__main__":
    main()
