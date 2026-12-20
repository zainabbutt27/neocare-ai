# predict.py
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image

IMG_SIZE = (224, 224)
MODEL_PATH = Path(__file__).parent / "mobilenetv2_jaundice.keras"
THRESHOLD = 0.22        # chosen on the validation set (F1)
UNSURE_MARGIN = 0.04    # scores within +/-0.04 of the threshold count as "unsure"
PREPROCESS = "mobilenet_v2"   # or "divide_255": must match training (see check)
_model = None


def load_jaundice_model(path=MODEL_PATH):
    return tf.keras.models.load_model(path, compile=False)


def _get_model():
    global _model
    if _model is None:
        _model = load_jaundice_model()
    return _model


def _to_array(image):
    if isinstance(image, (str, Path)) or hasattr(image, "read"):
        img = Image.open(image).convert("RGB")      # path or Streamlit upload
    elif isinstance(image, Image.Image):
        img = image.convert("RGB")
    else:
        img = Image.fromarray(np.asarray(image)).convert("RGB")
    arr = np.asarray(img.resize(IMG_SIZE), dtype=np.float32)
    if PREPROCESS == "divide_255":
        arr = arr / 255.0
    else:
        arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)


def predict_proba(image, model=None):
    if model is None:
        model = _get_model()
    return float(model.predict(_to_array(image), verbose=0)[0][0])


def predict(image, model=None):
    """Returns (risk, confidence). risk is "low", "high" or "unsure"."""
    prob = predict_proba(image, model)
    if abs(prob - THRESHOLD) < UNSURE_MARGIN:
        risk = "unsure"
    elif prob >= THRESHOLD:
        risk = "high"
    else:
        risk = "low"
    return risk, float(max(prob, 1.0 - prob))
