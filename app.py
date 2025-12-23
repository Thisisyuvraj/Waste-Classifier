from flask import Flask, render_template, request
from keras.models import load_model
from keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

model = load_model('final_model.h5')

labels = ["biodegradable", "non-biodegradable", "recyclable"]

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No image received", 400

    file = request.files['file']

    if file.filename == "":
        return "No file selected", 400

    filepath = os.path.join(UPLOAD_FOLDER, "temp.jpg")
    file.save(filepath)

    img = image.load_img(filepath, target_size=(180, 180))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0  

    prediction = model.predict(img_array)
    predicted_label = labels[np.argmax(prediction)]

    return predicted_label

if __name__ == '__main__':
    app.run(debug=True)