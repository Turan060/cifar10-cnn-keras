import json
import os
import sys

import numpy as np
import keras
from PIL import Image

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL = keras.models.load_model(os.path.join(BASE, "model.keras"), compile=False)
with open(os.path.join(BASE, "labels.json")) as f:
    CLASSES = json.load(f)


def predict_image(img):
    """Return the class label of one RGB image.

    img: path to an image file, PIL image, or array (32, 32, 3) with
    values 0-255 or already scaled to 0-1.
    """
    if isinstance(img, (str, os.PathLike)):
        img = Image.open(img)
    if isinstance(img, Image.Image):
        img = img.convert("RGB")
        if img.size != (32, 32):
            img = img.resize((32, 32))
    img = np.asarray(img)
    if np.issubdtype(img.dtype, np.integer) or img.max() > 1.0:
        img = img / 255.0   # same scaling as training
    probs = MODEL.predict(img[np.newaxis].astype("float32"), verbose=0)[0]
    return CLASSES[int(probs.argmax())]


if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path, ":", predict_image(path))
