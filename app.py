from flask import Flask, request, render_template
import tensorflow as tf
import numpy as np
from PIL import Image
import os

app = Flask(__name__)

model = tf.keras.models.load_model("tree_species_best_transfer.keras")

import json
CLASS_NAMES_PATH = "class_names.json"
if not os.path.exists(CLASS_NAMES_PATH):
    raise FileNotFoundError(f"{CLASS_NAMES_PATH} not found! Run your training script first to generate it.")

with open(CLASS_NAMES_PATH, "r") as f:
    class_names = json.load(f)

def preprocess_image(image):
    image = image.resize((224, 224))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    image_path = None

    if request.method == "POST":
        file = request.files["file"]
        image = Image.open(file).convert("RGB")
        processed = preprocess_image(image)
        preds = model.predict(processed)
        class_index = np.argmax(preds)
        prediction = class_names[class_index]
        confidence = round(float(np.max(preds)) * 100, 2)

        image_path = "static/uploads/" + file.filename
        os.makedirs("static/uploads", exist_ok=True)
        image.save(image_path)

    return render_template("index.html", prediction=prediction, confidence=confidence, image_path=image_path)

if __name__ == "__main__":
    app.run(debug=True)