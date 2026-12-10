import sys
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

# Şikayet kategorileri ve anahtar kelimeleri
KATEGORILER = {
    "Teslimat": ["late", "delivery", "shipping"],
    "Ürün kalitesi": ["broken", "damaged", "quality"],
    "Fiyat": ["expensive", "overpriced"],
    "Müşteri hizmetleri": ["support", "service", "rude"],
    "Paketleme": ["package", "packaging"],
    "İade": ["refund", "return"]
}


def analyze_complaints(df):
    """Adım 21: Sadece olumsuz yorumları alır ve kategorilere ayırır."""
    olumsuz_df = df[df["Tahmin"] == "Olumsuz"]

    sayilar = {
        "Teslimat": 0,
        "Ürün kalitesi": 0,
        "Fiyat": 0,
        "Müşteri hizmetleri": 0,
        "Paketleme": 0,
        "İade": 0,
        "Diğer": 0
    }

    for yorum in olumsuz_df["Yorum"]:
        kucuk_yorum = str(yorum).lower()
        eslesti_mi = False

        for kategori, kelimeler in KATEGORILER.items():
            for kelime in kelimeler:
                if kelime in kucuk_yorum:
                    sayilar[kategori] += 1
                    eslesti_mi = True
                    break  # Aynı kategoriyi iki kez saymamak için çık

        if not eslesti_mi:
            sayilar["Diğer"] += 1

    return sayilar


if __name__ == "__main__":
    from predict import load_model, analyze_reviews_csv

    ornek_df = pd.DataFrame({
        "Yorum": [
            "Brilliant quality, works perfectly and arrived fast",
            "The delivery was terrible and a complete waste of money, arrived too late",
            "Awful quality, the product arrived completely broken and damaged",
            "Boring and overpriced, totally expensive for what you get",
            "Worst customer service ever, support was very rude, I want a refund",
            "Terrible packaging, the package was torn and I did not like the color"
        ]
    })

    model = load_model()
    analiz_df = analyze_reviews_csv(ornek_df)
    sonuc = analyze_complaints(analiz_df)

    print("--- ŞİKAYET SAYILARI ---")
    for kategori, adet in sonuc.items():
        print(kategori, ":", adet)