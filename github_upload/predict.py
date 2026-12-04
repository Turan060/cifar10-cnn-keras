import json
import sys

import numpy as np
from PIL import Image
from tensorflow import keras

_model = keras.models.load_model("model.keras")
with open("class_names.json") as f:
    _classes = json.load(f)


def predict(image):
    if isinstance(image, str):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB").resize((32, 32)))
    x = np.asarray(image, dtype="float32")
    if x.max() > 1.0:
        x = x / 255.0
    probs = _model.predict(x[None, ...], verbose=0)[0]
    return _classes[int(np.argmax(probs))]


if __name__ == "__main__":
    print(predict(sys.argv[1]))
