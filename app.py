import os
import json
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = tf.keras.models.load_model("plant_model.keras")

with open("class_names.json") as f:
    class_names = json.load(f)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(path)

    img = image.load_img(path, target_size=(224, 224))
    arr = image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)

    preds = model.predict(arr)[0]
    idx = int(np.argmax(preds))
    confidence = float(preds[idx]) * 100

    label = class_names[idx]
    plant, _, disease = label.partition("_")

    return jsonify({
        "class": label,
        "plant": plant,
        "disease": disease,
        "confidence": round(confidence, 2),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0",port=5000)