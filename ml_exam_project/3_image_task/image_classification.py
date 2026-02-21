from transformers import pipeline

classifier = pipeline("image-classification")
img_path = "photo1.jpg"
result = classifier(img_path)
print("Результат:", result[0]['label'])