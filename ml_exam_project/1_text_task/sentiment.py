from transformers import pipeline

classifier = pipeline("sentiment-analysis",model="cointegrated/rubert-tiny-sentiment-balanced")
text = input("Введите текст: ")
result = classifier(text)

print("Результат:", result)