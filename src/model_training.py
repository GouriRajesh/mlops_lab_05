import tensorflow as tf
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ── UCI Heart Disease dataset (Cleveland) ──
# Source: https://archive.ics.uci.edu/ml/datasets/heart+Disease

COLUMN_NAMES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]

URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases"
    "/heart-disease/processed.cleveland.data"
)

if __name__ == "__main__":
    # ---------- 1. Load & clean ----------
    df = pd.read_csv(URL, names=COLUMN_NAMES, na_values="?")
    df.dropna(inplace=True)

    # Binary target: 0 = no disease, 1 = disease present
    df["target"] = (df["target"] > 0).astype(int)

    X = df.drop("target", axis=1).values
    y = df["target"].values

    # ---------- 2. Split & scale ----------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Save scaler params so the serving app can reuse them
    np.savez("scaler_params.npz", mean=scaler.mean_, scale=scaler.scale_)

    # ---------- 3. Build & train ----------
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Dense(16, input_shape=(13,), activation="relu"),
            tf.keras.layers.Dense(8, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        X_train,
        y_train,
        epochs=80,
        batch_size=16,
        validation_data=(X_test, y_test),
    )

    # ---------- 4. Save ----------
    model.save("my_model.keras")
    print("Model trained and saved to my_model.keras")
    print(f"Scaler params saved to scaler_params.npz")
