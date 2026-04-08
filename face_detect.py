from ultralytics import YOLO
import cv2

# Load your trained model
model = YOLO("datature-yolov8n.pt")   # make sure datature-yolov8n.pt is in same folder

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Run detection (with confidence threshold)
    results = model(frame, conf=0.4)

    # Show only boxes (no labels, no numbers)
    annotated_frame = results[0].plot(labels=False, conf=False)

    # Display output
    cv2.imshow("Face Detection", annotated_frame)

    # Press ESC to exit
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()