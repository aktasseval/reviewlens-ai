import pandas as pd
import numpy as np
import re 
from collections import Counter


def get_review_count(df):
    count = len(df["review"])
    return count

def get_sentiment_distribution(df):
    distribution= df["sentiment"].value_counts().to_dict()
    return distribution

def get_average_length(df):
    if len(df) == 0:
        return 0.0
    average = float(df["review"].str.len().mean())
    return average

def get_positive_ratio(df):
    total = get_review_count(df)
    if total == 0:
        return 0.0
    
    distribution = get_sentiment_distribution(df)
    positive_count = distribution.get("positive", 0)
    return float(positive_count / total)

def get_negative_ratio(df):
    total = get_review_count(df)
    if total == 0:
        return 0.0
    
    distribution = get_sentiment_distribution(df)
    negative_count = distribution.get("negative", 0)
    return float(negative_count / total)

def get_common_words(df, top_n=10):
    word_counts = Counter()
    for text in df["review"].dropna():
        words = re.findall(r"\b[a-z]+\b", text.lower())
        word_counts.update(words)
    return word_counts.most_common(top_n)


def get_longest_reviews(df, n=5):
    temp_df = df.copy()
    temp_df["review_length"] = temp_df["review"].str.len()
    temp_df["word_count"] = temp_df["review"].str.split().str.len()
    sorted_df = temp_df.sort_values(by="review_length", ascending=False)
    return sorted_df[["review", "sentiment", "review_length", "word_count"]].head(n)

if __name__ == "__main__":
    from data_loader import load_raw_data
    from preprocessing import clean_dataset

    df = load_raw_data()
    df = clean_dataset(df)

    print("Toplam yorum:", get_review_count(df))
    print("Dağılım:", get_sentiment_distribution(df))
    print("Ortalama uzunluk:", get_average_length(df))
    print("Pozitif oranı:", get_positive_ratio(df))
    print("Negatif oranı:", get_negative_ratio(df))
    print("En sık kelimeler:", get_common_words(df, top_n=10))
    print(get_longest_reviews(df, n=5))