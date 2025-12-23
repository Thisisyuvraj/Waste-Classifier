import cv2
import numpy as np
from keras.models import load_model
from keras.preprocessing.image import img_to_array

model = load_model('final_model.h5')

class_labels = ['Organic', 'Plastic', 'Metal', 'Glass', 'Paper']

def preprocess_image(img):
    img = cv2.resize(img, (180, 180))  
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def predict_waste(img):
    processed = preprocess_image(img)
    prediction = model.predict(processed)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)
    return class_labels[class_index], confidence

def run_camera():
    cap = cv2.VideoCapture(0) 

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        label, conf = predict_waste(frame)
        text = f"{label} ({conf*100:.1f}%)"

        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)
        cv2.imshow('Waste Classification', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

run_camera()