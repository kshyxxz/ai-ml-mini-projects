import cv2
import numpy as np
import pickle
import os
from mtcnn import MTCNN          
from keras_facenet import FaceNet
from scipy.spatial.distance import cosine

detector = MTCNN()
generator = FaceNet()

EMBEDDINGS_FILE = "known_faces.pkl"
MATCH_THRESHOLD = 0.4   


def get_largest_face(image):
    results = detector.detect_faces(image)
    if not results:
        return None
    largest = max(results, key=lambda r: r['box'][2] * r['box'][3])
    return largest['box']


def get_embedding(image, box):
    x, y, w, h = box
    x, y = max(0, x), max(0, y)   
    face = image[y:y + h, x:x + w]
    face = cv2.resize(face, (160, 160))
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)   
    embedding = generator.embeddings([face])[0]
    return embedding


def load_known_faces():
    if os.path.exists(EMBEDDINGS_FILE):
        with open(EMBEDDINGS_FILE, "rb") as f:
            return pickle.load(f)
    return {}


def save_known_faces(known_faces):
    with open(EMBEDDINGS_FILE, "wb") as f:
        pickle.dump(known_faces, f)


def register_face(image_path, name):
    image = cv2.imread(image_path)
    if image is None:
        print("Could not read image. Check the file path.")
        return

    box = get_largest_face(image)
    if box is None:
        print("No face detected in the image.")
        return

    embedding = get_embedding(image, box)

    known_faces = load_known_faces()
    known_faces[name] = embedding
    save_known_faces(known_faces)

    print(f"Registered '{name}' successfully.")


def recognize_face_from_webcam():
    known_faces = load_known_faces()
    if not known_faces:
        print("No registered faces found. Register a face first (option 1).")
        return

    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        box = get_largest_face(frame)

        if box is not None:
            x, y, w, h = box
            embedding = get_embedding(frame, box)

            best_match = None
            best_distance = float("inf")
            for name, known_embedding in known_faces.items():
                distance = cosine(embedding, known_embedding)
                if distance < best_distance:
                    best_distance = distance
                    best_match = name

            if best_distance < MATCH_THRESHOLD:
                label = f"{best_match} ({best_distance:.2f})"
                color = (0, 255, 0)
            else:
                label = "Unknown"
                color = (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow('Face Recognition', frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


print("Choose an option:")
print("1. Register a face from an image")
print("2. Recognize face from webcam")

choice = input("Enter your choice (1 or 2): ")

if choice == "1":
    path = input("Enter the path to your image: ")
    person_name = input("Enter your name: ")
    register_face(path, person_name)
elif choice == "2":
    recognize_face_from_webcam()
else:
    print("Invalid choice.")