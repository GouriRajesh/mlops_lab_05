from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np

app = Flask(__name__, static_folder="statics")

# Load model & scaler params saved during training
model = tf.keras.models.load_model("my_model.keras")
params = np.load("scaler_params.npz")
scaler_mean = params["mean"]
scaler_scale = params["scale"]

FEATURE_ORDER = [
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
]


@app.route("/")
def home():
    return "Welcome to the Heart Disease Predictor API!"


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        try:
            data = request.form
            features = np.array([float(data[f]) for f in FEATURE_ORDER]).reshape(1, -1)

            # Apply same scaling used during training
            features = (features - scaler_mean) / scaler_scale

            probability = float(model.predict(features)[0][0])
            predicted_class = "Disease Present" if probability >= 0.5 else "No Disease"

            return jsonify(
                {
                    "predicted_class": predicted_class,
                    "probability": round(probability, 4),
                }
            )
        except Exception as e:
            return jsonify({"error": str(e)})

    elif request.method == "GET":
        return render_template("predict.html")

    return "Unsupported HTTP method"


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=4000)
