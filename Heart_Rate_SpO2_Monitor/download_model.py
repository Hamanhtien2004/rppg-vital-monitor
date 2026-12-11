"""Download and extract Dlib's 68-point facial landmark predictor weights if missing."""

import bz2
from pathlib import Path
import shutil
import urllib.request

MODEL_URL = "https://github.com/davisking/dlib-models/raw/master/shape_predictor_68_face_landmarks.dat.bz2"


def ensure_model() -> Path:
    models_dir = Path(__file__).resolve().parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / "shape_predictor_68_face_landmarks.dat"
    if target.is_file() and target.stat().st_size > 90_000_000:
        print(f"[OK] Model already exists: {target}")
        return target

    archive = models_dir / "shape_predictor_68_face_landmarks.dat.bz2"
    print(f"[INFO] Downloading {MODEL_URL} ...")
    urllib.request.urlretrieve(MODEL_URL, str(archive))
    print("[INFO] Extracting .bz2 archive ...")
    with bz2.open(archive, "rb") as f_in, target.open("wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    archive.unlink(missing_ok=True)
    print(f"[OK] Extracted model ({target.stat().st_size} bytes) -> {target}")
    return target


if __name__ == "__main__":
    ensure_model()
