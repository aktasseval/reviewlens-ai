import os
import pandas as pd
import re
import numpy as np



def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

def clean_dataset(df):
    df = df.copy()
    df = df.dropna(subset=["review", "sentiment"])
    df = df[df["review"].str.strip().ne("")]
    df = df.drop_duplicates(subset=["review"])
    df["sentiment"] = df["sentiment"].str.strip().str.lower()
    df= df[df["sentiment"].isin(["positive", "negative"])]
    df["review"] = df["review"].apply(clean_text)
    df = df[df["review"].str.strip().ne("")]
    df = df.reset_index(drop=True)
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/cleaned_reviews.csv", index=False)

    return df  

def add_features(df):
  df = df.copy()
  df["review_length"] = df["review"].str.len()
  df["word_count"] = df["review"].str.split().str.len()
  df["average_word_length"] = np.where(df["word_count"] > 0, df["review_length"] / df["word_count"], 0)
  df["exclamation_count"] = df["review"].str.count("!")
  df["question_count"] = df["review"].str.count(r"\?")
  df["sentiment_label"] = df["sentiment"].map({"positive": 1, "negative": 0})

  return df


