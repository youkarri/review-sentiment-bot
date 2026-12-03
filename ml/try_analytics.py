"""Проверка аналитики на реальной модели: python -m ml.try_analytics"""
import pandas as pd
from ml.analytics import analyze, format_report, make_pie_chart, load_reviews_with_ratings

df = pd.read_csv("data/labeled.csv")

# файлы-образцы для демо бота (то, что пользователь пришлёт в Telegram)
sample = df.sample(100, random_state=1)
sample[["text"]].to_csv("data/sample_reviews.csv", index=False)                       # без звёзд
sample[["text", "rating"]].to_csv("data/sample_reviews_with_stars.csv", index=False)  # со звёздами

for name in ("sample_reviews.csv", "sample_reviews_with_stars.csv"):
    texts, ratings = load_reviews_with_ratings(f"data/{name}")
    result = analyze(texts, ratings=ratings)
    print(f"\n################ {name} ################")
    print(format_report(result))
    make_pie_chart(result, f"data/pie_{name[:-4]}.png")
