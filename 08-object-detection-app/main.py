from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

def detect_objects(image_path):
    results = model(image_path)

    annotated = results[0].plot()

    cv2.imshow("Detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def detect_from_webcam():
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)
        annotated = results[0].plot()

        cv2.imshow("YOLOv8 Object Detection", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


print("1. Image")
print("2. Webcam")
choice = input("Choice: ")

if choice == "1":
    detect_objects(input("Image path: "))
elif choice == "2":
    detect_from_webcam()