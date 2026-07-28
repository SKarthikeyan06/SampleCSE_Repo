import cv2
import sqlite3
import numpy as np
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
def add_student(student_id, name, db_path="Students.db"):
    cap = cv2.VideoCapture(0)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5)
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            face_roi = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_roi, (200, 200))
            _, buffer = cv2.imencode(".jpg", face_resized)
            face_bytes = buffer.tobytes()
            cursor.execute("INSERT INTO students (id, name, image) VALUES (?, ?, ?)", 
                           (student_id, name, face_bytes))
            conn.commit()
            print(f"✅ {name}'s face saved to DB")
            cap.release()
            conn.close()
            cv2.destroyAllWindows()
            return
        cv2.imshow("Capture Student Face", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    conn.close()
    cv2.destroyAllWindows()
add_student(5, "Ananth")