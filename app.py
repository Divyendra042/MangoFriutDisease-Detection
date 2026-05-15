from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from flask import Flask, jsonify, request
from flask_cors import CORS
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "Mango_Fruit_Detection_Model.h5"
MANGO_MODEL_PATH = APP_DIR / "mango_detector_model.h5"
DATASET_MANGO_DIR = APP_DIR / "mango_dataset" / "Mango"
DATASET_NON_MANGO_DIR = APP_DIR / "mango_dataset" / "non_mango"
UPLOAD_DIR = APP_DIR / "uploads"

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
CLASS_NAMES = sorted(["Alternaria", "Anthracnose", "Black Mould Rot", "Healthy", "Stem end Rot"])

app = Flask(__name__)
CORS(app)

_MODEL = None
_MANGO_MODEL = None
_FEATURE_MODEL = None
_DISEASE_INFO = None
_REF_CENTROIDS = None
_MANGO_NON_CENTROIDS = None


def _normalize_label(text: str) -> str:
    return "".join(ch.lower() for ch in str(text) if ch.isalnum())


def _canonical_label(raw: str) -> str:
    n = _normalize_label(raw)
    aliases = {
        _normalize_label("Alternaria"): "Alternaria",
        _normalize_label("Anthracnose"): "Anthracnose",
        _normalize_label("Black Mould Rot"): "Black Mould Rot",
        _normalize_label("Black mold root"): "Black Mould Rot",
        _normalize_label("Healthy"): "Healthy",
        _normalize_label("Stem end Rot"): "Stem end Rot",
        _normalize_label("Steam and root"): "Stem end Rot",
    }
    return aliases.get(n, str(raw).strip() or "Disease")


def _default_info() -> dict:
    return {
        "Alternaria": {
            "severity": "Moderate",
            "description": "Fungal disease causing dark spots",
            "symptoms": "Brown/black spots",
            "diagnosis": "Visual inspection",
            "precautions": "Apply fungicide",
        },
        "Anthracnose": {
            "severity": "Severe",
            "description": "Common mango fungal disease",
            "symptoms": "Dark lesions",
            "diagnosis": "Lab testing",
            "precautions": "Copper spray",
        },
        "Black Mould Rot": {
            "severity": "High",
            "description": "Fruit rot infection",
            "symptoms": "Black mold",
            "diagnosis": "Visual",
            "precautions": "Avoid moisture",
        },
        "Healthy": {
            "severity": "Healthy",
            "description": "No signs of disease.",
            "symptoms": "No significant symptoms.",
            "diagnosis": "No diagnosis necessary.",
            "precautions": "Continue regular monitoring.",
        },
        "Stem end Rot": {
            "severity": "Moderate",
            "description": "Rot at stem end",
            "symptoms": "Dark area near stem",
            "diagnosis": "Visual",
            "precautions": "Handle carefully",
        },
        "Disease": {
            "severity": "Disease",
            "description": "Disease symptoms detected.",
            "symptoms": "Visible lesions/spots detected.",
            "diagnosis": "Model indicates diseased mango.",
            "precautions": "Inspect fruit and consult agronomy guidance.",
        },
    }


def _load_disease_info() -> dict:
    global _DISEASE_INFO
    if _DISEASE_INFO is not None:
        return _DISEASE_INFO

    info = _default_info()
    csv_candidates = [
        APP_DIR / "Mango_fruit_dataset.csv",
        APP_DIR / "mango_dataset" / "Mango_fruit_dataset.csv",
    ]
    csv_path = next((p for p in csv_candidates if p.exists()), None)
    if csv_path is None:
        _DISEASE_INFO = info
        return _DISEASE_INFO

    try:
        df = pd.read_csv(csv_path)
        cols = {c.strip().lower(): c for c in df.columns}
        disease_col = cols.get("disease type")
        severity_col = cols.get("severity")
        desc_col = cols.get("description")
        sym_col = cols.get("symptoms")
        diag_col = cols.get("diagnosis")
        prec_col = cols.get("precautions")

        if disease_col:
            for _, row in df.iterrows():
                label = _canonical_label(row.get(disease_col, ""))
                if not label:
                    continue
                info[label] = {
                    "severity": str(row.get(severity_col, "")).strip() if severity_col else info.get(label, {}).get("severity", ""),
                    "description": str(row.get(desc_col, "")).strip() if desc_col else info.get(label, {}).get("description", ""),
                    "symptoms": str(row.get(sym_col, "")).strip() if sym_col else info.get(label, {}).get("symptoms", ""),
                    "diagnosis": str(row.get(diag_col, "")).strip() if diag_col else info.get(label, {}).get("diagnosis", ""),
                    "precautions": str(row.get(prec_col, "")).strip() if prec_col else info.get(label, {}).get("precautions", ""),
                }
    except Exception:
        pass

    _DISEASE_INFO = info
    return _DISEASE_INFO


def _get_model():
    global _MODEL
    if _MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Disease model missing: {MODEL_PATH}")
        _MODEL = tf.keras.models.load_model(
            str(MODEL_PATH),
            custom_objects={"preprocess_input": preprocess_input},
            compile=False,
        )
    return _MODEL


def _get_mango_model():
    global _MANGO_MODEL
    if _MANGO_MODEL is None:
        if not MANGO_MODEL_PATH.exists():
            raise FileNotFoundError(f"Mango gate model missing: {MANGO_MODEL_PATH}")
        _MANGO_MODEL = tf.keras.models.load_model(
            str(MANGO_MODEL_PATH),
            custom_objects={"preprocess_input": preprocess_input},
            compile=False,
        )
    return _MANGO_MODEL


def _get_feature_model():
    global _FEATURE_MODEL
    if _FEATURE_MODEL is None:
        _FEATURE_MODEL = MobileNetV2(
            input_shape=(224, 224, 3),
            include_top=False,
            pooling="avg",
            weights="imagenet",
        )
    return _FEATURE_MODEL


def _is_allowed_filename(filename: str) -> bool:
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def _mango_probability(mango_model, img_arr: np.ndarray) -> float:
    # Gate model sigmoid output corresponds to non_mango in your training.
    x = np.expand_dims(img_arr, axis=0)
    non_mango_prob = float(np.asarray(mango_model.predict(x, verbose=0)).reshape(-1)[0])
    mango_prob = 1.0 - non_mango_prob
    return max(0.0, min(1.0, mango_prob))


def _embed_image(img_arr: np.ndarray) -> np.ndarray:
    model = _get_feature_model()
    x = preprocess_input(np.expand_dims(img_arr.astype(np.float32), axis=0))
    emb = np.asarray(model.predict(x, verbose=0)).reshape(-1)
    norm = float(np.linalg.norm(emb))
    if norm > 0:
        emb = emb / norm
    return emb


def _build_reference_centroids() -> dict:
    global _REF_CENTROIDS
    if _REF_CENTROIDS is not None:
        return _REF_CENTROIDS

    centroids = {}
    if not DATASET_MANGO_DIR.exists():
        _REF_CENTROIDS = centroids
        return _REF_CENTROIDS

    for class_name in CLASS_NAMES:
        class_dir = DATASET_MANGO_DIR / class_name
        if not class_dir.exists():
            continue
        img_paths = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
            img_paths.extend(list(class_dir.glob(ext)))
        img_paths = img_paths[:120]  # cap for startup speed
        if not img_paths:
            continue

        vectors = []
        for p in img_paths:
            try:
                img = image.load_img(p, target_size=(224, 224))
                arr = image.img_to_array(img)
                vectors.append(_embed_image(arr))
            except Exception:
                continue

        if vectors:
            c = np.mean(np.stack(vectors, axis=0), axis=0)
            n = float(np.linalg.norm(c))
            centroids[class_name] = c / n if n > 0 else c

    _REF_CENTROIDS = centroids
    return _REF_CENTROIDS


def _classify_with_reference(img_arr: np.ndarray) -> tuple[str, float]:
    centroids = _build_reference_centroids()
    if not centroids:
        return "Disease", 0.0

    emb = _embed_image(img_arr)
    best_label = "Disease"
    best_score = -1.0
    for label, c in centroids.items():
        score = float(np.dot(emb, c))  # cosine similarity (normalized vectors)
        if score > best_score:
            best_score = score
            best_label = label
    return best_label, best_score


def _build_mango_non_mango_centroids() -> dict:
    """
    Build two centroids from dataset:
    - mango (all images under mango_dataset/Mango/*)
    - non_mango (all images under mango_dataset/non_mango/*)
    """

    global _MANGO_NON_CENTROIDS
    if _MANGO_NON_CENTROIDS is not None:
        return _MANGO_NON_CENTROIDS

    centroids = {}

    def _collect_images(base_dir: Path, per_leaf_cap: int = 40) -> list[Path]:
        if not base_dir.exists():
            return []
        all_paths = []
        # if base contains class subfolders, cap each subfolder for balance
        leaves = [d for d in base_dir.iterdir() if d.is_dir()]
        if leaves:
            for leaf in leaves:
                leaf_paths = []
                for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
                    leaf_paths.extend(list(leaf.glob(ext)))
                all_paths.extend(leaf_paths[:per_leaf_cap])
        else:
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
                all_paths.extend(list(base_dir.glob(ext)))
        return all_paths

    mango_imgs = _collect_images(DATASET_MANGO_DIR, per_leaf_cap=50)
    non_mango_imgs = _collect_images(DATASET_NON_MANGO_DIR, per_leaf_cap=50)

    def _centroid(img_paths: list[Path]) -> np.ndarray | None:
        if not img_paths:
            return None
        vecs = []
        for p in img_paths:
            try:
                img = image.load_img(p, target_size=(224, 224))
                arr = image.img_to_array(img)
                vecs.append(_embed_image(arr))
            except Exception:
                continue
        if not vecs:
            return None
        c = np.mean(np.stack(vecs, axis=0), axis=0)
        n = float(np.linalg.norm(c))
        return c / n if n > 0 else c

    c_mango = _centroid(mango_imgs)
    c_non = _centroid(non_mango_imgs)
    if c_mango is not None:
        centroids["mango"] = c_mango
    if c_non is not None:
        centroids["non_mango"] = c_non

    _MANGO_NON_CENTROIDS = centroids
    return _MANGO_NON_CENTROIDS


def _dataset_mango_gate(img_arr: np.ndarray) -> tuple[bool, float, float]:
    """
    Secondary mango gate based on dataset embeddings.
    Returns (is_mango, sim_mango, sim_non_mango)
    """
    cents = _build_mango_non_mango_centroids()
    if "mango" not in cents or "non_mango" not in cents:
        # If dataset centroids unavailable, don't block.
        return True, 0.0, 0.0

    emb = _embed_image(img_arr)
    sim_mango = float(np.dot(emb, cents["mango"]))
    sim_non = float(np.dot(emb, cents["non_mango"]))

    # Require mango similarity to be at least slightly better than non-mango.
    is_mango = sim_mango >= (sim_non + 0.01)
    return is_mango, sim_mango, sim_non


@app.route("/")
def home():
    return "✅ Mango Disease Detection API Running"


@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if not file or file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    safe_name = secure_filename(file.filename)
    if not safe_name or not _is_allowed_filename(safe_name):
        return jsonify({"error": "Invalid file type"}), 400

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    img_path = UPLOAD_DIR / safe_name
    file.save(str(img_path))

    try:
        info_map = _load_disease_info()

        img = image.load_img(img_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        x = np.expand_dims(img_array, axis=0)  # raw input; model has preprocess layer

        # Step 1: mango gate
        mango_model = _get_mango_model()
        mango_prob = _mango_probability(mango_model, img_array)
        is_mango_dataset, sim_mango, sim_non = _dataset_mango_gate(img_array)

        # Require both gates to pass:
        # - learned binary gate
        # - dataset embedding gate
        if mango_prob < 0.50 or not is_mango_dataset:
            return jsonify({"error": "❌ Not a mango fruit image"}), 400

        # Step 2: disease model
        model = _get_model()
        probs = np.asarray(model.predict(x, verbose=0)[0]).reshape(-1)
        n_out = int(probs.size)

        if n_out == 5:
            predicted_class = int(np.argmax(probs))
            predicted_disease = CLASS_NAMES[predicted_class]
        elif n_out == 2:
            # Binary disease model is not enough to separate Alternaria/Anthracnose/etc.
            # Use reference-centroid classifier built from mango_dataset/Mango subfolders.
            predicted_disease, _ = _classify_with_reference(img_array)
            predicted_class = CLASS_NAMES.index(predicted_disease) if predicted_disease in CLASS_NAMES else -1
        else:
            return jsonify({"error": f"Model output mismatch: got {n_out} outputs"}), 500

        info = info_map.get(predicted_disease, info_map.get("Disease", {}))
        return jsonify(
            {
                "predicted_class_index": predicted_class,
                "predicted_disease": predicted_disease,
                "disease_type": predicted_disease,
                "severity": info.get("severity", ""),
                "description": info.get("description", ""),
                "symptoms": info.get("symptoms", ""),
                "diagnosis": info.get("diagnosis", ""),
                "precautions": info.get("precautions", ""),
            }
        )
    except Exception as e:
        return jsonify({"error": "Detection failed", "details": str(e)}), 500
    finally:
        try:
            if img_path.exists():
                img_path.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    print("🚀 Starting Mango API...")
    app.run(debug=True, port=5000)