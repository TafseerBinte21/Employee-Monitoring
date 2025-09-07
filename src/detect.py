import cv2
import numpy as np
import pandas as pd
import os
from ultralytics import YOLO
from distance_calculator import calculate_distance

# ----------------------
# Load trained YOLO model
# ----------------------
model = YOLO(r"C:\Users\Rimpi\runs\detect\train\weights\best.pt")

# ----------------------
# Paths setup (Windows-safe)
# ----------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # src/
PROJECT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))

test_images_path = os.path.join(PROJECT_DIR, "data", "test", "images")
output_path = os.path.join(PROJECT_DIR, "outputs", "annotated_images")
os.makedirs(output_path, exist_ok=True)

# CSV output path
csv_path = os.path.join(PROJECT_DIR, "outputs", "distance_logs.csv")

# ----------------------
# Workstation reference point
# ----------------------
desk_x, desk_y = 400, 300  # adjust if needed

distance_log = []

# ----------------------
# Loop through all images
# ----------------------
for img_name in os.listdir(test_images_path):
    img_path = os.path.join(test_images_path, img_name)
    frame = cv2.imread(img_path)

    if frame is None:
        print(f"⚠️ Skipping {img_path}, cannot read.")
        continue

    results = model(frame)

    for r in results[0].boxes:
        cls = int(r.cls[0])
        if cls == 0:  # class 0 = person
            x1, y1, x2, y2 = map(int, r.xyxy[0])
            emp_x, emp_y = (x1 + x2) // 2, (y1 + y2) // 2

            score = calculate_distance(frame, (emp_x, emp_y), (desk_x, desk_y))

            # Save log
            distance_log.append({
                "image": img_name,
                "distance_score": score
            })

            # Draw annotations
            cv2.circle(frame, (emp_x, emp_y), 5, (0, 255, 0), -1)
            cv2.circle(frame, (desk_x, desk_y), 5, (0, 0, 255), -1)
            cv2.putText(frame, f"Score: {score:.3f}",
                        (emp_x, emp_y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2)

    # Save annotated image
    save_path = os.path.join(output_path, img_name)
    cv2.imwrite(save_path, frame)
    print(f"✅ Processed {img_name} → saved to {save_path}")

# ----------------------
# Save distance logs to CSV
# ----------------------
pd.DataFrame(distance_log).to_csv(csv_path, index=False)
print(f"\n📂 CSV log saved at: {csv_path}")
print(f"📸 Annotated images saved in: {output_path}")
