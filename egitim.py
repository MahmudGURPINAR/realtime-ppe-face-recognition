from ultralytics import YOLO


def main():
    # baslangic modeli yukleme
    model = YOLO('yolov8n.pt')

    # yolo model egitimi
    model.train(
        data='dataset/data.yaml',
        epochs=50,
        imgsz=640,
        device=0
    )


if __name__ == '__main__':
    main()