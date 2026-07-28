import cv2
import sqlite3
import numpy as np
import os, sys
sys.dont_write_bytecode=True
from demo import *
def init_db(db_path="students.db"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER,
            name TEXT NOT NULL,
            image BLOB NOT NULL
        )
    """)
    conn.commit()
    conn.close()
def insert_student(student_id, name, image, db_path="students.db"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO students (id, name, image) VALUES (?, ?, ?)",
                   (student_id, name, image))
    conn.commit()
    conn.close()
def delete_student(student_id, db_path="students.db"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM students WHERE id=?", (student_id,))
    conn.commit()
    conn.close()
def resource_path(relative_path):
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)
def register_student(student_id, name, num_samples=20):
    cap = cv2.VideoCapture(0)
    count = 0
    cascade_path = resource_path("haarcascade_frontalface_default.xml")
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise IOError(f"Failed to load cascade from {cascade_path}")
    captured_faces = []  # store captured face images for review
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if len(frame.shape) == 3:  # color image
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(50,50))
        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            count += 1
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"Capturing {count}/{num_samples}", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            # Store temporarily for admin review
            captured_faces.append(face)
            if count >= num_samples:
                cap.release()
                cv2.destroyAllWindows()
                print("Capturing complete. Now showing samples for admin review.")
                review_and_save(student_id, name, captured_faces)
                return
        cv2.imshow("Register Student", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
def review_and_save(student_id, name, captured_faces):
    index = 0
    while True:
        face = captured_faces[index]
        cv2.imshow("Review Captured Face", face)
        key = cv2.waitKey(0)
        if key == ord('n'):  # next image
            index = (index + 1) % len(captured_faces)
        elif key == ord('p'):  # previous image
            index = (index - 1) % len(captured_faces)
        elif key == ord('y'):  # accept all and save to DB
            for face in captured_faces:
                _, buffer = cv2.imencode(".jpg", face)
                image_blob = buffer.tobytes()
                insert_student(student_id, name, image_blob)
            cv2.destroyAllWindows()
            print(f"Registration confirmed for {name} (ID: {student_id})")
            return
        elif key == ord('r'):  # reject and restart
            delete_student(student_id)
            cv2.destroyAllWindows()
            print("Registration rejected. Please recapture from start.")
            register_student(student_id, name)
            return
        elif key == ord('q'):  # quit without saving
            cv2.destroyAllWindows()
            print("Registration canceled by admin.")
            return
if __name__ == "__main__":
    init_db()
    while True:
        print("\n\n\t\tWelcome\n1.Add Student\n2.Take Attendance\nEnter Choice:")
        choice=input()
        if choice=="1":
            print("\tn-Next\n\ty-Approve\n\tr-Reject and retry")
            student_id = int(input("\nEnter Student ID: "))
            name = input("Enter Student Name: ")
            register_student(student_id, name)
        elif choice=="2":
            call_face_rec()
            os.remove("Demo.mp3")
        else:
            break
    input("\nEnd Of the Program")