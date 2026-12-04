import json
import random

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
keras.mixed_precision.set_global_policy("mixed_float16")
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]


def load_data():
    (x_train_full, y_train_full), (x_test, y_test) = keras.datasets.cifar10.load_data()
    y_train_full, y_test = y_train_full.ravel(), y_test.ravel()

    print("Train images:", x_train_full.shape, "| Test images:", x_test.shape)
    print("Image size:", x_train_full.shape[1:], "| dtype:", x_train_full.dtype)
    counts = np.bincount(y_train_full)
    for name, c in zip(CLASS_NAMES, counts):
        print(f"  {name:<11s}: {c}")

    x_tr, x_val, y_tr, y_val = train_test_split(
        x_train_full, y_train_full, test_size=0.1,
        stratify=y_train_full, random_state=SEED)

    show_samples(x_tr, y_tr)

    x_tr = x_tr.astype("float32") / 255.0
    x_val = x_val.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    print(f"Split (seed={SEED}): train={len(x_tr)}, val={len(x_val)}, test={len(x_test)}")
    return x_tr, y_tr, x_val, y_val, x_test, y_test


def show_samples(x, y, n=12):
    fig, axes = plt.subplots(3, 4, figsize=(8, 6))
    for ax, img, lab in zip(axes.ravel(), x[:n], y[:n]):
        ax.imshow(img)
        ax.set_title(CLASS_NAMES[lab], fontsize=10)
        ax.axis("off")
    fig.suptitle("Example training images")
    fig.tight_layout()
    fig.savefig("samples.png", dpi=150)
    plt.close(fig)


def build_baseline():
    return keras.Sequential([
        layers.Input((32, 32, 3)),
        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax", dtype="float32"),
    ], name="baseline")


def conv_block(x, filters, dropout):
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D()(x)
    return layers.Dropout(dropout)(x)


def build_improved():
    inp = layers.Input((32, 32, 3))
    x = layers.RandomFlip("horizontal")(inp)
    x = layers.RandomTranslation(0.1, 0.1)(x)
    x = layers.RandomRotation(0.05)(x)
    x = conv_block(x, 64, 0.2)
    x = conv_block(x, 128, 0.3)
    x = conv_block(x, 256, 0.4)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(10, activation="softmax", dtype="float32")(x)
    return keras.Model(inp, out, name="improved")


def train(model, data, lr, epochs, batch_size, ckpt=None):
    x_tr, y_tr, x_val, y_val = data
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                         restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=3, min_lr=1e-5)]
    if ckpt:
        cbs.append(keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy",
                                                   save_best_only=True))
    return model.fit(x_tr, y_tr, validation_data=(x_val, y_val),
                     epochs=epochs, batch_size=batch_size,
                     callbacks=cbs, verbose=2)


def plot_history(hist, name):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
    a.plot(hist.history["accuracy"], label="train")
    a.plot(hist.history["val_accuracy"], label="validation")
    a.set(title=f"{name}: accuracy", xlabel="epoch")
    a.legend()
    b.plot(hist.history["loss"], label="train")
    b.plot(hist.history["val_loss"], label="validation")
    b.set(title=f"{name}: loss", xlabel="epoch")
    b.legend()
    fig.tight_layout()
    fig.savefig(f"history_{name}.png", dpi=150)
    plt.close(fig)


def evaluate(model, x_val, y_val, name):
    y_pred = np.argmax(model.predict(x_val, verbose=0), axis=1)
    acc = float(np.mean(y_pred == y_val))
    p, r, f1, _ = precision_recall_fscore_support(y_val, y_pred, average="macro")
    print(f"\n{name}: acc={acc:.4f} macro-P={p:.4f} macro-R={r:.4f} macro-F1={f1:.4f}")
    print(classification_report(y_val, y_pred, target_names=CLASS_NAMES, digits=3))

    cm = confusion_matrix(y_val, y_pred)
    fig, ax = plt.subplots(figsize=(7, 7))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
        ax=ax, xticks_rotation=45, colorbar=False)
    ax.set_title(f"Confusion matrix - {name}")
    fig.tight_layout()
    fig.savefig(f"confusion_{name}.png", dpi=150)
    plt.close(fig)
    return y_pred, {"accuracy": acc, "macro_precision": float(p),
                    "macro_recall": float(r), "macro_f1": float(f1)}


def show_predictions(x_val, y_val, y_pred, n=12):
    wrong = np.where(y_pred != y_val)[0][: n // 2]
    right = np.where(y_pred == y_val)[0][: n - len(wrong)]
    idx = np.concatenate([right, wrong])
    fig, axes = plt.subplots(3, 4, figsize=(8, 7))
    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(x_val[i])
        ok = y_pred[i] == y_val[i]
        ax.set_title(f"true: {CLASS_NAMES[y_val[i]]}\npred: {CLASS_NAMES[y_pred[i]]}",
                     fontsize=9, color="green" if ok else "red")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig("predictions.png", dpi=150)
    plt.close(fig)


def main():
    x_tr, y_tr, x_val, y_val, x_test, y_test = load_data()
    data = (x_tr, y_tr, x_val, y_val)

    base = build_baseline()
    base.summary()
    h_base = train(base, data, lr=1e-3, epochs=15, batch_size=128)
    plot_history(h_base, "baseline")
    _, m_base = evaluate(base, x_val, y_val, "baseline")

    imp = build_improved()
    imp.summary()
    h_imp = train(imp, data, lr=1e-3, epochs=40, batch_size=256,
                  ckpt="best_improved.keras")
    plot_history(h_imp, "improved")
    y_pred, m_imp = evaluate(imp, x_val, y_val, "improved")
    show_predictions(x_val, y_val, y_pred)

    best, best_name = (imp, "improved") if m_imp["accuracy"] >= m_base["accuracy"] \
        else (base, "baseline")
    best.save("model.keras")
    with open("class_names.json", "w") as f:
        json.dump(CLASS_NAMES, f)
    with open("metrics.json", "w") as f:
        json.dump({"baseline": m_base, "improved": m_imp, "selected": best_name}, f, indent=2)
    print("Selected model:", best_name)

    loss, acc = best.evaluate(x_test, y_test, verbose=0)
    print(f"Official test accuracy ({best_name}): {acc:.4f}")


if __name__ == "__main__":
    main()
