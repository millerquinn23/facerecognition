import cv2
import numpy as np
from tensorflow.keras.models import load_model
import tkinter as tk

# Load model
model = load_model("keras_model.h5", compile=False)
class_names = open("labels.txt", "r").readlines()
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

def start_camera():
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]

            img = cv2.resize(face, (224, 224))
            img = np.asarray(img) / 255.0
            img = np.reshape(img, (1, 224, 224, 3))

            prediction = model.predict(img)
            index = np.argmax(prediction)
            class_name = class_names[index].strip()
            confidence = prediction[0][index] * 100

            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            text = f"{class_name} {confidence:.2f}%"
            cv2.putText(frame, text, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

# UI Window
root = tk.Tk()
root.title("Face Recognition App")

btn = tk.Button(root, text="Start Camera", command=start_camera, width=20, height=2)
btn.pack(pady=50)

root.mainloop()