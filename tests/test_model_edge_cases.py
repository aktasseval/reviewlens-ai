import os
import sys
import pandas as pd

sys.path.append("src")
from predict import load_model, predict_sentiment

# Adım 33 tablosundaki test yorumları ve beklenen sonuçlar
test_verileri = [
    ("The delivery was fast and the product is amazing.", "Olumlu"),
    ("The package arrived damaged.", "Olumsuz"),
    ("I would definitely buy this again.", "Olumlu"),
    ("The customer service was terrible.", "Olumsuz"),
    ("Not bad, but not great either.", "Belirsiz"),
    ("Great product, terrible delivery.", "Karma duygu"),
    ("I expected much better quality.", "Olumsuz"),
    ("Absolutely worth the money.", "Olumlu"),
]

model = load_model()

tum_sonuclar = []
yanlis_tahminler = []

for yorum, beklenen in test_verileri:
    etiket, ham_skor = predict_sentiment(model, yorum)

    if ham_skor >= 0.5:
        tahmin = "Olumlu"
        guven = f"%{round(ham_skor * 100)}"
    else:
        tahmin = "Olumsuz"
        guven = f"%{round((1 - ham_skor) * 100)}"

    durum = "Doğru" if tahmin == beklenen else "Hatalı / Sınırlama"

    satir = {
        "Test Yorumu": yorum,
        "Beklenen": beklenen,
        "Model Tahmini": tahmin,
        "Model Skoru": guven,
        "Durum": durum
    }
    tum_sonuclar.append(satir)

    if tahmin != beklenen:
        yanlis_tahminler.append(satir)

# Sonuçları ekrana yazdır ve yanlış tahminleri CSV olarak kaydet
sonuc_df = pd.DataFrame(tum_sonuclar)
print("\n--- ADIM 33: GERÇEK VE KARMA YORUM TEST SONUÇLARI ---")
print(sonuc_df.to_string(index=False))

os.makedirs("data/sample", exist_ok=True)
yanlis_df = pd.DataFrame(yanlis_tahminler)
yanlis_df.to_csv("data/sample/yanlis_tahminler.csv", index=False, encoding="utf-8-sig")
print("\nYanlış ve karma tahminler 'data/sample/yanlis_tahminler.csv' dosyasına kaydedildi.")