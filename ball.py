import cv2
import time
import numpy as np
from ultralytics import YOLO
import torch

# Optimize CPU usage
torch.set_num_threads(1)

# Load YOLOv8n (nano model for speed on CPU)
model = YOLO("yolov8n.pt")

# Open webcam (0 = default camera)
cap = cv2.VideoCapture(0)

# Set resolution lower for speed
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Variables for FPS averaging
fps_list = []
frame_id = 0

# F1 Score calculation variables
true_positive = 0
false_positive = 0
false_negative = 0
total_frames = 0

# Variables for ball speed
prev_center = None
prev_time = None
real_diameter = 0.15   # meters (known ball size ~0.14–0.16 m)
focal_length = 800     # pixels (calibrate for your camera)

while True:
    start_time = time.time()
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1

    # Resize frame to stabilize FPS
    frame = cv2.resize(frame, (320, 240))

    # Run YOLO detection
    results = model.predict(frame, conf=0.5, verbose=False)

    detected_ball = False
    speed = None

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf[0].cpu().numpy()
            cls = int(box.cls[0].cpu().numpy())
            label = model.names[cls]

            # Only detect "sports ball"
            if label == "sports ball":
                detected_ball = True
                # Draw bounding box
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (int(x1), int(y1) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # Calculate center and width in pixels
                center_x = int((x1 + x2) / 2)
                center_y = int((y1 + y2) / 2)
                width_px = int(x2 - x1)

                cv2.putText(frame, f"Center: ({center_x},{center_y}) Width: {width_px}px",
                            (int(x1), int(y2) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

                # Estimate distance using pinhole camera model
                distance = (real_diameter * focal_length) / (width_px + 1e-6)

                # Speed calculation
                if prev_center is not None and prev_time is not None:
                    dx = center_x - prev_center[0]
                    dy = center_y - prev_center[1]
                    pixel_displacement = (dx**2 + dy**2)**0.5

                    # Convert pixel displacement to meters (approx)
                    meter_displacement = (real_diameter / width_px) * pixel_displacement

                    dt = time.time() - prev_time
                    speed = meter_displacement / dt  # m/s

                    cv2.putText(frame, f"Speed: {speed:.2f} m/s", (10, 90),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

                prev_center = (center_x, center_y)
                prev_time = time.time()

    # Update metrics (simplified ground truth assumption: ball is present in every frame)
    total_frames += 1
    if detected_ball:
        true_positive += 1
    else:
        false_negative += 1

    # Calculate F1 Score (simplified)
    precision = true_positive / (true_positive + false_positive + 1e-6)
    recall = true_positive / (true_positive + false_negative + 1e-6)
    f1_score = 2 * (precision * recall) / (precision + recall + 1e-6)

    # Calculate FPS and smooth with moving average
    fps = 1 / (time.time() - start_time)
    fps_list.append(fps)
    avg_fps = sum(fps_list[-30:]) / len(fps_list[-30:])  # average over last 30 frames

    # Display metrics
    cv2.putText(frame, f"FPS: {int(avg_fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, f"F1 Score: {f1_score:.2f}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("Ball Detection", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
