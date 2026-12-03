
from pathlib import Path
import wave
import numpy as np
from openwakeword.model import Model


# ============================================================
# KONFIGURASI
# ============================================================

BASE_DIR = Path(r"D:\RAVEN\voice-lab")

MODELS = {
    "MODEL LAMA": BASE_DIR / "models" / "raven.onnx",
    "MODEL BARU": BASE_DIR / "models_raven_silence_test" / "raven.onnx",
}

DATASETS = {
    "SILENCE": BASE_DIR / "wakeword-data" / "negative_silence",
    "NEGATIVE": BASE_DIR / "wakeword-data" / "negative_2s",
    "POSITIVE": BASE_DIR / "wakeword-data" / "positive",
}

SAMPLE_RATE = 16000
CHUNK_SIZE = 1280
THRESHOLD = 0.5

# Tampilkan detail setiap file
SHOW_FILE_DETAILS = True


# ============================================================
# MEMBACA FILE WAV
# ============================================================

def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        sample_width = wav.getsampwidth()
        frame_count = wav.getnframes()
        raw_audio = wav.readframes(frame_count)

    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"Sample rate harus {SAMPLE_RATE} Hz, "
            f"tetapi ditemukan {sample_rate} Hz"
        )

    if sample_width != 2:
        raise ValueError(
            f"Format harus PCM 16-bit, "
            f"tetapi ditemukan {sample_width * 8}-bit"
        )

    audio = np.frombuffer(raw_audio, dtype=np.int16)

    if channels > 1:
        audio = audio.reshape(-1, channels)
        audio = audio.astype(np.float32).mean(axis=1)
        audio = np.clip(audio, -32768, 32767).astype(np.int16)

    return audio


# ============================================================
# MENGAMBIL NILAI PREDIKSI
# ============================================================

def get_score(prediction) -> float:
    if isinstance(prediction, dict):
        if not prediction:
            raise ValueError("Hasil prediksi kosong")

        # Cari key raven tanpa memperhatikan huruf besar/kecil
        raven_key = None

        for key in prediction:
            if str(key).lower() == "raven":
                raven_key = key
                break

        # Jika key raven tidak ditemukan, gunakan satu-satunya key
        if raven_key is None:
            if len(prediction) == 1:
                raven_key = next(iter(prediction))
            else:
                raise KeyError(
                    f"Key RAVEN tidak ditemukan. "
                    f"Key tersedia: {list(prediction.keys())}"
                )

        value = prediction[raven_key]

    else:
        value = prediction

    if isinstance(value, (list, tuple, np.ndarray)):
        value = np.asarray(value).reshape(-1)

        if value.size == 0:
            raise ValueError("Nilai prediksi kosong")

        value = value[-1]

    return float(value)


# ============================================================
# EVALUASI SATU FILE AUDIO
# ============================================================

def evaluate_file(model_path: Path, audio_path: Path) -> float:
    audio = read_wav(audio_path)

    if len(audio) == 0:
        raise ValueError("File audio kosong")

    # Instance baru untuk setiap file:
    # mencegah buffer audio file sebelumnya terbawa.
    model = Model(
        wakeword_models=[str(model_path)],
        inference_framework="onnx"
    )

    scores = []

    for start in range(0, len(audio), CHUNK_SIZE):
        chunk = audio[start:start + CHUNK_SIZE]

        if len(chunk) < CHUNK_SIZE:
            chunk = np.pad(
                chunk,
                (0, CHUNK_SIZE - len(chunk))
            )

        chunk = np.asarray(chunk, dtype=np.int16)

        prediction = model.predict(chunk)
        score = get_score(prediction)

        scores.append(score)

    if not scores:
        return 0.0

    return max(scores)


# ============================================================
# EVALUASI SATU DATASET
# ============================================================

def evaluate_dataset(
    model_name: str,
    model_path: Path,
    dataset_name: str,
    dataset_path: Path
):
    files = sorted(dataset_path.glob("*.wav"))

    if not files:
        print(f"\n[{dataset_name}] Tidak ada file WAV.")
        return None

    print(f"\n--- {dataset_name}: {len(files)} file ---")

    results = []
    errors = []

    for index, audio_path in enumerate(files, start=1):
        try:
            score = evaluate_file(model_path, audio_path)
            detected = score >= THRESHOLD

            results.append({
                "file": audio_path.name,
                "score": score,
                "detected": detected
            })

            if SHOW_FILE_DETAILS:
                status = "TERDETEKSI" if detected else "AMAN"

                print(
                    f"[{index:03d}/{len(files):03d}] "
                    f"{audio_path.name:<35} "
                    f"score={score:.6f} "
                    f"{status}"
                )

        except Exception as error:
            errors.append((audio_path.name, str(error)))

            print(
                f"[{index:03d}/{len(files):03d}] "
                f"{audio_path.name} "
                f"ERROR: {error}"
            )

    if not results:
        print("Tidak ada file yang berhasil diuji.")
        return None

    scores = np.array(
        [item["score"] for item in results],
        dtype=np.float64
    )

    detected_count = sum(
        item["detected"] for item in results
    )

    summary = {
        "model": model_name,
        "dataset": dataset_name,
        "total": len(files),
        "tested": len(results),
        "errors": len(errors),
        "average": float(np.mean(scores)),
        "maximum": float(np.max(scores)),
        "minimum": float(np.min(scores)),
        "detected": detected_count,
        "safe": len(results) - detected_count,
    }

    print(f"\nRINGKASAN {dataset_name}")
    print("--------------------------------")
    print(f"Total file       : {summary['total']}")
    print(f"Berhasil diuji   : {summary['tested']}")
    print(f"Gagal diuji      : {summary['errors']}")
    print(f"Rata-rata skor   : {summary['average']:.6f}")
    print(f"Skor maksimum    : {summary['maximum']:.6f}")
    print(f"Skor minimum     : {summary['minimum']:.6f}")
    print(
        f"Deteksi          : "
        f"{summary['detected']}/{summary['tested']}"
    )
    print(
        f"Tidak terdeteksi : "
        f"{summary['safe']}/{summary['tested']}"
    )

    return summary


# ============================================================
# PROGRAM UTAMA
# ============================================================

def main():
    print("=" * 60)
    print("       PERBANDINGAN MODEL WAKE WORD RAVEN")
    print("=" * 60)

    print(f"Threshold  : {THRESHOLD}")
    print(f"Chunk size : {CHUNK_SIZE}")
    print(f"Sample rate: {SAMPLE_RATE} Hz")

    # Periksa seluruh file dan folder terlebih dahulu
    for model_name, model_path in MODELS.items():
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model tidak ditemukan: {model_path}"
            )

    for dataset_name, dataset_path in DATASETS.items():
        if not dataset_path.is_dir():
            raise FileNotFoundError(
                f"Dataset tidak ditemukan: {dataset_path}"
            )

    all_summaries = []

    for model_name, model_path in MODELS.items():
        print("\n\n" + "=" * 60)
        print(model_name)
        print(f"File: {model_path}")
        print("=" * 60)

        for dataset_name, dataset_path in DATASETS.items():
            summary = evaluate_dataset(
                model_name,
                model_path,
                dataset_name,
                dataset_path
            )

            if summary is not None:
                all_summaries.append(summary)

    # Ringkasan akhir
    print("\n\n" + "=" * 60)
    print("             HASIL PERBANDINGAN AKHIR")
    print("=" * 60)

    print(
        f"{'MODEL':<15} "
        f"{'DATASET':<12} "
        f"{'RATA-RATA':>12} "
        f"{'MAKSIMUM':>12} "
        f"{'DETEKSI':>12}"
    )

    print("-" * 70)

    for item in all_summaries:
        print(
            f"{item['model']:<15} "
            f"{item['dataset']:<12} "
            f"{item['average']:>12.6f} "
            f"{item['maximum']:>12.6f} "
            f"{item['detected']:>5}/{item['tested']:<6}"
        )

    print("\n" + "=" * 60)
    print("PENGUJIAN SELESAI")
    print("=" * 60)

    print("\nCatatan:")
    print("- Skor >= 0.5 dihitung sebagai deteksi RAVEN.")
    print("- SILENCE dan NEGATIVE seharusnya memiliki skor rendah.")
    print("- POSITIVE seharusnya memiliki skor tinggi.")
    print("- Pengujian ini belum menggantikan tes mikrofon langsung.")


if __name__ == "__main__":
    main()
