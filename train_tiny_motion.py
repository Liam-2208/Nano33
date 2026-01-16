
# Python script for ML (Machine Learning)
# Author - Liam Filer
# Github - Liam2208


import numpy as np, pandas as pd, tensorflow as tf
from sklearn.model_selection import train_test_split

WIN = 100

def load_windows( csv_path , label, win=WIN) :

    df = pd.read_csv(csv_path)
    mags = np.sqrt(df['ax']**2 + df['ay']**2 + df['az']**2).values
    X, y = [], []

    for i in range(0, len(mags) - win, win):
        w = mags[i:i+win]
        X.append([w.mean(), w.std(), w.max()])
        y.append(label)
    return np.array(X, np.float32), np.array(y, np.int32)

# load data
X0, y0 = load_windows('normal.csv', 0)
X1, y1 = load_windows('abnormal.csv', 1)
X = np.vstack([X0, X1]); y = np.hstack([y0, y1])

#  Normalise to [0,1] and save scaling
mins, maxs = X.min(axis=0), X.max(axis=0)
Xn = (X - mins) / (maxs - mins + 1e-8)
Xtr, Xte, ytr, yte = train_test_split(Xn, y, test_size=0.2, random_state=42, stratify=y)

# Tiny Neural Set
tf.keras.utils.set_random_seed(42)

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(3,)),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(8, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer="adam", loss='binary_crossentropy', metrics=['accruacy'])
model.fit(Xtr, ytr, epochs=40, batch_size=32, validation_data=(Xte, yte), verbose=2)

def rep():
    for i in range(min(200, len(Xtr))):
        yield [Xtr[i:i+1]]

conv = tf.lite.TFLiteConverter.from_keras_model (model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = rep
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type  = tf.int8
conv.inference_output_type = tf.int8

tflm = conv.convert()
open("motion_int8.tflite", "wb").write(tflm)
np.savez("feature_scaling.npz", mins=mins, maxs=maxs)
print("Saved: motion_int8.tflite and feature_scaling.npz")
print("Feature mins:", mins)
print("Feature maxs:", maxs)


# End of train_tiny_motion.py

