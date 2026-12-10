import tensorflow as tf
import sys
import json
sys.stdout.reconfigure(encoding="utf-8")



def load_model(model_path="models/reviewlens_model.keras", vocab_path="models/vocab.json"):
    """Kaydedilmiş modeli ve TextVectorization sözlüğünü yükleyip uçtan uca birleştirir."""
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=20000,
        output_mode="int",
        output_sequence_length=200,
        vocabulary=vocab
    )
    base_model = tf.keras.models.load_model(model_path)

    full_model = tf.keras.Sequential([
        tf.keras.Input(shape=(1,), dtype=tf.string),
        vectorizer,
        base_model
    ])
    return full_model




def get_prediction_label(score, threshold=0.5):
    """Modelin ürettiği 0-1 arası olasılık skorunu sınıf etiketine dönüştürür."""
    if score >= threshold:
        return "Olumlu yorum"
    return "Olumsuz yorum"


def predict_sentiment(model, text):
    """Tek bir yorum metnini analiz eder; etiketi ve yüzde skorunu döndürür."""
    input_tensor = tf.constant([text], dtype=tf.string)
    score = float(model.predict(input_tensor, verbose=0)[0][0])
    label = get_prediction_label(score)
    return label, score


def predict_batch(model, texts):
    """Birden fazla yorum içeren listeyi toplu halde analiz eder."""
    input_tensor = tf.constant(texts, dtype=tf.string)
    scores = model.predict(input_tensor, verbose=0).flatten()

    results = []
    for text, score in zip(texts, scores):
        score_val = float(score)
        label = get_prediction_label(score_val)
        results.append({
            "text": text,
            "label": label,
            "score": score_val
        })
    return results


def analyze_reviews_csv(df, text_column="review", model=None):
    """
    Adım 19: Verilen DataFrame içindeki bütün yorumları analiz eder ve
    orijinal tabloya 'Tahmin' ile 'Model skoru' sütunlarını ekler.
    """
    if model is None:
        model = load_model()

    result_df = df.copy()
    texts = result_df[text_column].fillna("").astype(str).tolist()
    predictions = predict_batch(model, texts)

    labels = []
    scores = []
    for item in predictions:
        raw_score = item["score"]
        if raw_score >= 0.5:
            labels.append("Olumlu")
            scores.append(f"%{round(raw_score * 100)}")
        else:
            labels.append("Olumsuz")
            scores.append(f"%{round((1 - raw_score) * 100)}")

    result_df["Tahmin"] = labels
    result_df["Model skoru"] = scores
    return result_df


def analyze_reviews_csv(df, text_column="Yorum", model=None):
    """Adım 19: Tablodaki tüm yorumları analiz eder ve 2 yeni sütun ekler."""
    if model is None:
        model = load_model()

    yorumlar = df[text_column].fillna("").tolist()
    sonuclar = predict_batch(model, yorumlar)

    tahmin_listesi = []
    skor_listesi = []

    for sonuc in sonuclar:
        skor = sonuc["score"]
        if skor >= 0.5:
            tahmin_listesi.append("Olumlu")
            skor_listesi.append(f"%{round(skor * 100)}")
        else:
            tahmin_listesi.append("Olumsuz")
            skor_listesi.append(f"%{round((1 - skor) * 100)}")

    df["Tahmin"] = tahmin_listesi
    df["Model skoru"] = skor_listesi
    return df


if __name__ == "__main__":
    
    model = load_model()

   
    sample_text = "The product arrived quickly and the quality is amazing."
    label, score = predict_sentiment(model, sample_text)
    print(f"Yorum: {sample_text}")
    print(f"Tahmin: {label} (Model skoru: %{score * 100:.0f})\n")

    
    sample_batch = [
        "Absolutely terrible acting and a complete waste of two hours.",
        "A masterpiece with brilliant cinematography and emotional depth.",
        "It was okay, nothing special but watchable on a rainy Sunday."
    ]
    batch_results = predict_batch(model, sample_batch)
    print("--- TOPLU TAHMİN SONUÇLARI ---")
    for item in batch_results:
        print(f"- [{item['label']} | %{item['score'] * 100:.0f}] -> {item['text']}")