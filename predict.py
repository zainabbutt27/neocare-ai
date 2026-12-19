from pathlib import Path
import numpy as np
from PIL import Image
import tensorflow as tf

MODEL_PATH = Path("mobilenetv2_jaundice.keras")
THRESHOLD = 0.59


def predict(image_path: str | Path, model=None, margin: float = 0.08):
    if model is None:
        model = tf.keras.models.load_model(MODEL_PATH)
    img = Image.open(image_path).convert("RGB").resize((224, 224))
    arr = np.expand_dims(np.array(img, dtype=np.float32) / 255.0, axis=0)
    prob = float(model.predict(arr, verbose=0)[0][0])

    if abs(prob - THRESHOLD) <= margin:
        label = "unsure"
    elif prob >= THRESHOLD:
        label = "high_risk"
    else:
        label = "low_risk"

    return {"probability": prob, "threshold": THRESHOLD, "label": label}
