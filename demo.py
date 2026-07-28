from tkinter import ttk
import cv2
import numpy as np
import sqlite3
import time
from datetime import datetime
import sys, os
from gtts import gTTS # type: ignore
from pydub import AudioSegment # type: ignore
from pydub.playback import play # type: ignore
import io
def resource_path(relative_path):
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)
def text_audio(result):
    language = 'en'
    myobj = gTTS(text=result, lang=language, slow=False)
    myobj.save("Demo.mp3")
    os.system("Demo.mp3")
def get_students_from_db(db_path="Students.db"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, image FROM students")
    records = cursor.fetchall()
    conn.close()
    students = []
    for student_id, name, image_data in records:
        np_img = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(np_img, cv2.IMREAD_GRAYSCALE)
        students.append((student_id, name, img))
    return students
def call_face_rec():
    cascade_path = resource_path("haarcascade_frontalface_default.xml")
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise IOError(f"Failed to load cascade from {cascade_path}")
    students = get_students_from_db()
    faces, labels, label_map = [], [], {}
    current_label = 0
    for student_id, name, img in students:
        if img is None:
            print("Error: Image not loaded")
        else:
            if len(img.shape) == 3:  # color image
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            else:  # already grayscale
                gray = img
        detected = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(50,50))
        for (x, y, w, h) in detected:
            face = img[y:y+h, x:x+w]
            faces.append(face)
            labels.append(current_label)
        label_map[current_label] = (student_id, name)
        current_label += 1
    labels = np.array(labels)
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, labels)
    print("Face recognition model trained")
    cap = cv2.VideoCapture(0)
    attendance = set()  # to avoid duplicate marking
    face_start_time = {}  # to track how long face is visible
    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detected_faces = face_cascade.detectMultiScale(gray, 1.1, 5)
        for (x, y, w, h) in detected_faces:
            roi = gray[y:y+h, x:x+w]
            label, confidence = recognizer.predict(roi)
            if confidence < 75:  # ✅ good match
                student_id, name = label_map[label]
                if name not in face_start_time:
                    face_start_time[name] = time.time()
                elapsed = time.time() - face_start_time[name]
                if elapsed >= 2 and name not in attendance:
                    print(f"{name} marked present at {datetime.now().strftime('%H:%M:%S')}")
                    attendance.add(name)
                    text_audio(f"Welcome {name}")
                    file=open("Attendance.txt",'a')
                    file.write(f"{name} marked present at {datetime.now().strftime('%H:%M:%S')}\n")
                    file.close()
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f"{name} ({int(elapsed)}s)", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                cv2.putText(frame, "Unknown", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow("Attendance System", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()