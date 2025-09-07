import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'  # MUST be first line!

from ultralytics import YOLO

def train_yolo():
    model = YOLO("yolov8n.pt")
    model.train(
        data="data/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        task='detect'  # This fixes the segmentation warning
    )

if __name__ == "__main__":
    train_yolo()