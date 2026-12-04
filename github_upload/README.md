# CIFAR-10 Image Classification with CNNs (Keras)

A convolutional neural network built from scratch in TensorFlow / Keras to classify the
[CIFAR-10](https://keras.io/api/datasets/cifar10/) dataset (60,000 RGB images, 32×32 px, 10 classes).
The project compares a small baseline CNN with a deeper, regularised model and evaluates both on a
held-out validation set.

## Results

Fill in these numbers from your own run (`metrics.json`).

| Model    | Val. accuracy | Macro precision | Macro recall | Macro F1 |
|----------|---------------|-----------------|--------------|----------|
| Baseline | XX.X %        | X.XX            | X.XX         | X.XX     |
| Improved | XX.X %        | X.XX            | X.XX         | X.XX     |

Official CIFAR-10 test accuracy of the selected model: **XX.X %**

## Approach

- **Data:** 50,000 training images split 90/10 into train and validation (stratified, `seed=42`);
  pixel values normalised to [0, 1]. The official test set is used only once, at the end.
- **Baseline:** 2 × (Conv2D + MaxPooling) → Dense(128) → softmax.
- **Improved model:** 3 blocks of 2 × Conv2D + BatchNorm + ReLU, max pooling and dropout, global average
  pooling, a dense head, and data augmentation (flip, translation, rotation).
- **Training:** Adam (lr = 1e-3), sparse categorical cross-entropy, EarlyStopping, ReduceLROnPlateau and
  checkpointing on validation accuracy.
- **Model selection:** based on validation metrics only.

## Project structure

```
.
├── lab3_cnn.py          # data loading, training, evaluation
├── predict.py           # classify a single 32x32 RGB image
├── model.keras          # trained model
├── class_names.json     # class label mapping
├── requirements.txt
└── figures/             # training curves, confusion matrices, sample predictions
```

## Getting started

```bash
pip install -r requirements.txt
python lab3_cnn.py             # trains both models and saves model.keras
python predict.py image.png    # prints the predicted class
```

Using the predict function from Python:

```python
from predict import predict
print(predict("image.png"))    # e.g. "cat"
```

## Classes

airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

## Tech stack

Python · TensorFlow / Keras · NumPy · scikit-learn · Matplotlib
