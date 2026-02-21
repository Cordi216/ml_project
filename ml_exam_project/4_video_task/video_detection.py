from transformers import pipeline
from PIL import Image
import cv2

detector = pipeline("object-detection", model="hustvl/yolos-tiny")
video_path = "v3.mp4"
cap = cv2.VideoCapture(video_path)

frame_count = 0
max_frames = 5

while frame_count < max_frames:
    ret, frame = cap.read()
    if not ret:
        break
    pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    results = detector(pil_image)
    print(f"\nКадр {frame_count+1}:")
    for obj in results:
        print(f" - {obj['label']} ({obj['score']:.2f})")
    frame_count += 1

cap.release()
print("\nРезультаты первых 5 кадров выведены в консоль.")