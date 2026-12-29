from ultralytics import YOLO

import ayarlar


# [AYAR] capraz platform egitim betigi
def main():
    model = YOLO("yolov8n.pt")
    model.train(
        data="dataset/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        device=ayarlar.CIHAZ,
    )


if __name__ == "__main__":
    main()
