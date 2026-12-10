import pandas as pd
import numpy as np
import re 
from collections import Counter
import os
import sys
sys.stdout.reconfigure(encoding="utf-8")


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


def calculate_satisfaction_metrics(analyzed_df):
    """
    Adım 20: NumPy ve Pandas kullanarak olumlu/olumsuz yorum sayılarını
    ve müşteri memnuniyet oranını (%) hesaplar.
    """
    tahmin_dizisi = analyzed_df["Tahmin"].to_numpy()

    toplam_yorum = len(tahmin_dizisi)
    olumlu_sayisi = int(np.sum(tahmin_dizisi == "Olumlu"))
    olumsuz_sayisi = int(np.sum(tahmin_dizisi == "Olumsuz"))

    memnuniyet_orani = (olumlu_sayisi / toplam_yorum) * 100 if toplam_yorum > 0 else 0.0

    return {
        "toplam_yorum": toplam_yorum,
        "olumlu_sayisi": olumlu_sayisi,
        "olumsuz_sayisi": olumsuz_sayisi,
        "memnuniyet_orani": round(memnuniyet_orani, 1)
    }


def get_top_words_by_sentiment(df):
    """Adım 22: Olumlu ve olumsuz yorumlarda en çok geçen 20 kelimeyi bulur."""
    gereksiz = ["the", "and", "to", "a", "is", "was", "for", "of", "in", "it", "this", "very"]

    olumlu_sayac = Counter()
    olumsuz_sayac = Counter()

    for index, satir in df.iterrows():
        kelimeler = str(satir["Yorum"]).lower().replace(",", "").replace(".", "").split()
        temiz_kelimeler = [k for k in kelimeler if k not in gereksiz]

        if satir["Tahmin"] == "Olumlu":
            olumlu_sayac.update(temiz_kelimeler)
        else:
            olumsuz_sayac.update(temiz_kelimeler)

    olumlu_df = pd.DataFrame(olumlu_sayac.most_common(20), columns=["Kelime", "Sayi"])
    olumsuz_df = pd.DataFrame(olumsuz_sayac.most_common(20), columns=["Kelime", "Sayi"])
    return olumlu_df, olumsuz_df


def analyze_by_date(df):
    """Adım 23: Tarih sütunu varsa günlük, haftalık ve aylık olumlu oranını hesaplar."""
    if "Tarih" not in df.columns:
        print("Tarih sütunu bulunamadı.")
        return

    df["Tarih"] = pd.to_datetime(df["Tarih"])
    df["Olumlu_Mu"] = (df["Tahmin"] == "Olumlu").astype(int)

    gunluk = df.groupby(df["Tarih"].dt.date)["Olumlu_Mu"].mean() * 100
    haftalik = df.groupby(df["Tarih"].dt.to_period("W"))["Olumlu_Mu"].mean() * 100
    aylik = df.groupby(df["Tarih"].dt.to_period("M"))["Olumlu_Mu"].mean() * 100

    print("\n--- GÜNLÜK OLUMLU ORANI (%) ---")
    print(gunluk.round(1))
    print("\n--- HAFTALIK OLUMLU ORANI (%) ---")
    print(haftalik.round(1))
    print("\n--- AYLIK OLUMLU ORANI (%) ---")
    print(aylik.round(1))



if __name__ == "__main__":
    from predict import load_model, analyze_reviews_csv

    os.makedirs("data/sample", exist_ok=True)
    sample_csv_path = "data/sample/musteri_yorumlari.csv"

    ornek_veri = pd.DataFrame({
        "Tarih": [
            "2026-01-10", "2026-01-25",
            "2026-02-12", "2026-02-20",
            "2026-03-05", "2026-03-18",
            "2026-04-02", "2026-04-15"
        ],
        "Yorum": [
            "Brilliant masterpiece, amazing quality and wonderful service",
            "The delivery was terrible and a complete waste of money, arrived too late",
            "Fantastic product, loved every detail and fast shipping",
            "Awful quality, completely broken and damaged, terrible experience",
            "Boring and overpriced, totally expensive and disappointing",
            "Worst customer service ever, rude support, I want a refund",
            "Great value and super fast delivery, highly recommended",
            "Amazing experience, best quality I have ever seen"
        ]
    })
    ornek_veri.to_csv(sample_csv_path, index=False, encoding="utf-8")

    # 1. CSV dosyasını oku ve Adım 19 ile toplu analiz yap
    df_input = pd.read_csv(sample_csv_path)
    trained_model = load_model()
    df_analyzed = analyze_reviews_csv(df_input, text_column="Yorum", model=trained_model)

    print("\n--- ADIM 19: TOPLU YORUM ANALİZ TABLOSU ---")
    print(df_analyzed.to_string(index=False))

    # 2. Adım 20 ile müşteri memnuniyet oranını hesapla
    metrikler = calculate_satisfaction_metrics(df_analyzed)
    print("\n--- ADIM 20: MÜŞTERİ MEMNUNİYET ORANI ---")
    print(f"Toplam Yorum     : {metrikler['toplam_yorum']}")
    print(f"Olumlu Yorum     : {metrikler['olumlu_sayisi']}")
    print(f"Olumsuz Yorum    : {metrikler['olumsuz_sayisi']}")
    print(f"Memnuniyet Oranı : %{metrikler['memnuniyet_orani']}")

    # 3. Adım 22: Olumlu ve olumsuz kelime frekansları
    olumlu_kelimeler, olumsuz_kelimeler = get_top_words_by_sentiment(df_analyzed)
    print("\n--- ADIM 22: OLUMLU YORUMLARDA EN SIK KELİMELER ---")
    print(olumlu_kelimeler.to_string(index=False))
    print("\n--- ADIM 22: OLUMSUZ YORUMLARDA EN SIK KELİMELER ---")
    print(olumsuz_kelimeler.to_string(index=False))

    # 4. Adım 23: Tarihsel analiz (Günlük, Haftalık, Aylık)
    analyze_by_date(df_analyzed)